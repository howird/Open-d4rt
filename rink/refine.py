"""Joint refinement of every frame's homography, plus the pair-graph connectivity check and
direct-solve seeding for frames the outlier gate rejected (`rink/residuals.py:outlier_gate`).

Parameterization -- multiplicative on SL(3), image-domain-normalized:

    H_t(delta) = H_seed_t @ N^-1 @ expm(sum_k delta_k G_k) @ N

`G_k` are the 8 standard `sl(3)` generators used for homography tracking (2 translation, 2
shear, 2 scale/aspect, 2 perspective -- e.g. Benhimane & Malis, "Real-time image-based tracking
of planes using Efficient Second-order Minimization", 2004). `delta = 0` reproduces `H_seed_t`
exactly, there is no `h33 = 1` degeneracy to fight, and `N` (a fixed native-px -> ~[-1, 1]
normalization) keeps all 8 generators' effect on comparable scales -- a plain Frobenius
penalty on raw matrix entries is dominated by the translation entries (`h13`/`h23` are ~1e2-1e3
on this data) and effectively ignores the perspective entries (`h31`/`h32` ~1e-4), which are
what actually control far-field rink error.

`H_seed_t` is `H_hat_t` (Wang et al.'s estimate) for every accepted frame, and a direct
homography solve from the nearest reachable accepted frame for a rejected-but-recoverable
frame (`seed_rejected_frames` below) -- there is deliberately no camera-pose decomposition/
SLERP here: D4RT gives point correspondences directly to an accepted anchor, so solving
frame-pixel -> template-pixel outright (`cv2.findHomography`) needs no intrinsics (which this
pipeline has no reliable source for) and no scale ambiguity.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np
import scipy.linalg
import scipy.sparse
from scipy.optimize import least_squares

from rink.correspondences import CorrespondenceSet
from rink.residuals import aggregate_frame_residuals, compute_residual_vectors

SL3_GENERATORS = np.array(
    [
        [[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # x translation
        [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]],  # y translation
        [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # shear
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],  # shear
        [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]],  # x/y scale (aspect)
        [[0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],  # y/z scale
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],  # perspective x
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],  # perspective y
    ],
    dtype=np.float64,
)
"""The standard 8-generator basis of `sl(3)` (traceless 3x3 matrices) used for homography
tracking; see the module docstring."""


def normalization_matrix(native_size: tuple[int, int]) -> np.ndarray:
    """Fixed (not data-dependent) native-px -> ~[-1, 1] map: `(0,0) -> (-1,-1)`,
    `(W,H) -> (1,1)`. Not classical Hartley normalization (which is computed from a specific
    point set's centroid/RMS distance) since there is no single point set here -- the domain
    being normalized is the whole image extent -- but serves the same purpose: putting the
    multiplicative `sl(3)` update on a scale where all 8 generators have comparable effect."""
    w, h = native_size
    return np.array([[2.0 / w, 0.0, -1.0], [0.0, 2.0 / h, -1.0], [0.0, 0.0, 1.0]])


def build_homography_from_deltas(
    deltas: np.ndarray, h_seed: np.ndarray, normalization: np.ndarray, normalization_inv: np.ndarray
) -> np.ndarray:
    """`deltas`: `[F, 8]`, `h_seed`: `[F, 3, 3]` -> `[F, 3, 3]`."""
    generators = np.einsum("fk,kij->fij", deltas, SL3_GENERATORS)
    expm_batch = np.stack([scipy.linalg.expm(g) for g in generators], axis=0)
    return h_seed @ normalization_inv @ expm_batch @ normalization


def _prior_grid_points(native_size: tuple[int, int], grid: tuple[int, int]) -> np.ndarray:
    """`[K, 2]` native-px grid spanning the *full* frame extent, corners included -- so the
    perspective terms (`h31`, `h32`), whose effect is largest far from the image center, are
    actually exercised by the prior term below."""
    w, h = native_size
    cols, rows = grid
    xs = np.linspace(0, w - 1, cols)
    ys = np.linspace(0, h - 1, rows)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1).astype(np.float64)


def _project(homography_batch: np.ndarray, points: np.ndarray) -> np.ndarray:
    """`homography_batch`: `[F, 3, 3]`, `points`: `[K, 2]` -> `[F, K, 2]`."""
    ones = np.ones((points.shape[0], 1))
    points_h = np.concatenate([points, ones], axis=1)  # [K, 3]
    projected_h = np.einsum("fij,kj->fki", homography_batch, points_h)
    return projected_h[..., :2] / projected_h[..., 2:3]


def prior_residual_flat(
    h_opt: np.ndarray,
    homography_hat_full: np.ndarray,
    optimizable_frame_idx: np.ndarray,
    lambda_per_optimizable_frame: np.ndarray,
    prior_points_native: np.ndarray,
) -> np.ndarray:
    """Flat `sqrt(lambda_t) * (H_t(delta_t) p_k - H_hat_t p_k)` over frames with `lambda_t > 0`
    and prior points `p_k`, in template px -- so `lambda` has real, interpretable units and
    every DOF is weighted by the template-space error it actually causes, mirroring the
    objection raised (in the plan this implements) against interpolating/penalizing raw matrix
    entries directly."""
    cur_tmpl = _project(h_opt, prior_points_native)  # [F, K, 2]
    hat_tmpl = _project(homography_hat_full[optimizable_frame_idx], prior_points_native)
    diff = (cur_tmpl - hat_tmpl) * np.sqrt(np.clip(lambda_per_optimizable_frame, 0.0, None))[:, None, None]
    mask = lambda_per_optimizable_frame > 0
    return diff[mask].reshape(-1)


def _huber_sqrt_transform(residual: np.ndarray, delta: float) -> np.ndarray:
    """Per-component pseudo-Huber residual transform: returns `r'` such that
    `r'^2 == huber_rho(r^2)` for the classic Huber threshold `delta`, so that feeding `r'` to
    ordinary least squares (`loss='linear'`) reproduces a Huber-robustified fit on `r` alone.

    Used instead of scipy's built-in `loss='huber'` because that applies one robust loss to
    the *entire* residual vector -- but this pipeline's residual vector mixes two
    incommensurable things: frame-px data-term residuals (which the plan wants robustified)
    and template-px prior residuals (which the plan wants as a plain, un-robustified squared
    penalty, `+ lambda * ||...||^2`). Pre-transforming only the data rows and leaving the prior
    rows untouched, then calling `least_squares` with the default linear loss, gets the mixed
    behavior scipy's single `loss=` parameter can't express directly."""
    abs_r = np.abs(residual)
    beyond = np.sqrt(np.clip(2.0 * delta * abs_r - delta**2, 0.0, None))
    return np.where(abs_r <= delta, residual, np.sign(residual) * beyond)


def build_pair_graph(
    correspondences: CorrespondenceSet, num_frames: int, min_edge_correspondences: int
) -> dict[int, dict[int, int]]:
    """`adjacency[a][b] = n_correspondences` (pooled over both query directions) for every
    pair of frames with at least `min_edge_correspondences` surviving rows between them."""
    counts: dict[tuple[int, int], int] = {}
    for s, t in zip(correspondences.src_frame_idx.tolist(), correspondences.tgt_frame_idx.tolist()):
        key = (s, t) if s < t else (t, s)
        counts[key] = counts.get(key, 0) + 1

    adjacency: dict[int, dict[int, int]] = {frame: {} for frame in range(num_frames)}
    for (a, b), count in counts.items():
        if count >= min_edge_correspondences:
            adjacency[a][b] = count
            adjacency[b][a] = count
    return adjacency


def bfs_seed_order(
    adjacency: dict[int, dict[int, int]], accepted_mask: np.ndarray
) -> tuple[list[int], dict[int, int], dict[int, int], list[int]]:
    """Multi-source BFS from every accepted frame simultaneously. Returns
    `(seed_order, parent, distance, unreachable)`:
    - `seed_order`: rejected-but-reachable frames in BFS order (nearest anchor first), so
      seeding them in this order guarantees `parent[frame]` is already resolved.
    - `parent[frame]`: the neighbor to seed `frame` from (an accepted frame, or an
      earlier-`seed_order` frame).
    - `distance[frame]`: hop count to the nearest accepted frame (0 for accepted frames).
    - `unreachable`: frames with no path at all to any accepted frame (unrecoverable)."""
    num_frames = len(adjacency)
    distance: dict[int, int] = {f: 0 for f in range(num_frames) if accepted_mask[f]}
    parent: dict[int, int] = {}
    visited = set(distance.keys())
    queue = deque(distance.keys())
    seed_order: list[int] = []

    while queue:
        u = queue.popleft()
        for v in adjacency[u]:
            if v in visited:
                continue
            visited.add(v)
            parent[v] = u
            distance[v] = distance[u] + 1
            if not accepted_mask[v]:
                seed_order.append(v)
            queue.append(v)

    unreachable = [f for f in range(num_frames) if f not in visited]
    return seed_order, parent, distance, unreachable


def direct_solve_seed(
    frame: int, anchor: int, correspondences: CorrespondenceSet, h_anchor: np.ndarray, ransac_thresh_px: float
) -> np.ndarray | None:
    """`H_frame` (native frame-px -> template-px) solved directly from D4RT correspondences
    between `frame` and the trusted `anchor` (whose own `h_anchor` -- refined-so-far if this is
    a multi-hop seed, else its Wang-et-al. estimate -- is treated as ground truth for this
    step): map every shared point to template space via `h_anchor`, then solve
    `frame`-pixel -> template-pixel outright against D4RT's tracked position of those points in
    `frame`. Pools rows from both query directions (points born in `anchor` tracked into
    `frame`, and vice versa) for more RANSAC support. Returns `None` if there are too few
    points or `cv2.findHomography` itself fails (e.g. degenerate/collinear points)."""
    mask_anchor_to_frame = (correspondences.src_frame_idx == anchor) & (correspondences.tgt_frame_idx == frame)
    mask_frame_to_anchor = (correspondences.src_frame_idx == frame) & (correspondences.tgt_frame_idx == anchor)

    frame_px_parts: list[np.ndarray] = []
    anchor_px_parts: list[np.ndarray] = []
    if np.any(mask_anchor_to_frame):
        anchor_px_parts.append(correspondences.src_uv[mask_anchor_to_frame])
        frame_px_parts.append(correspondences.tgt_uv_d4rt[mask_anchor_to_frame])
    if np.any(mask_frame_to_anchor):
        frame_px_parts.append(correspondences.src_uv[mask_frame_to_anchor])
        anchor_px_parts.append(correspondences.tgt_uv_d4rt[mask_frame_to_anchor])

    if not frame_px_parts:
        return None
    frame_px = np.concatenate(frame_px_parts, axis=0)
    anchor_px = np.concatenate(anchor_px_parts, axis=0)
    if frame_px.shape[0] < 4:
        return None

    template_xy = _project(h_anchor[None], anchor_px)[0]
    h_frame, _inliers = cv2.findHomography(frame_px, template_xy, cv2.RANSAC, ransac_thresh_px)
    return h_frame


def seed_rejected_frames(
    homography_input: np.ndarray,
    correspondences: CorrespondenceSet,
    rejected: np.ndarray,
    num_frames: int,
    min_edge_correspondences: int,
    ransac_seed_thresh_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """`(homography_seeded [T, 3, 3], unrecoverable [T] bool)`. Accepted frames pass through
    with `homography_input` unchanged. Rejected-but-reachable frames get a direct-solve seed
    propagated outward from the nearest accepted frame via BFS over the pair graph. Rejected
    frames with no path to any accepted frame are unrecoverable: also passed through unchanged
    (per the plan this implements, "carry H_t through unchanged... rather than emitting a
    confident guess") and excluded from the joint refinement's data term entirely (see
    `refine_homographies`), since their own correspondences aren't trustworthy evidence about
    their *neighbors* either."""
    adjacency = build_pair_graph(correspondences, num_frames, min_edge_correspondences)
    accepted_mask = ~rejected
    seed_order, parent, _distance, unreachable = bfs_seed_order(adjacency, accepted_mask)

    homography_seeded = homography_input.copy()
    unrecoverable = np.zeros(num_frames, dtype=bool)
    for frame in seed_order:
        anchor = parent[frame]
        h_frame = direct_solve_seed(frame, anchor, correspondences, homography_seeded[anchor], ransac_seed_thresh_px)
        if h_frame is None:
            unrecoverable[frame] = True
            continue
        homography_seeded[frame] = h_frame

    for frame in unreachable:
        if not accepted_mask[frame]:
            unrecoverable[frame] = True
    return homography_seeded, unrecoverable


def compute_per_frame_confidence(
    n_correspondences: np.ndarray, bfs_distance: np.ndarray, unrecoverable: np.ndarray
) -> np.ndarray:
    """`[T]` float64 in `[0, 1]`: a correspondence-count term (relative to the clip's own
    typical count, so it's scale-free across different point-selector settings) times a
    hop-distance-to-anchor decay term, zeroed out for unrecoverable frames. Meant for
    downstream consumers to weight these homographies, not as a rejection threshold."""
    observed = n_correspondences[n_correspondences > 0]
    scale = float(np.median(observed)) if observed.size else 1.0
    count_term = np.clip(n_correspondences / max(scale, 1.0), 0.0, 1.0)
    decay_hops = 3.0
    distance_term = np.exp(-bfs_distance / decay_hops)
    confidence = count_term * distance_term
    confidence[unrecoverable] = 0.0
    return confidence


def _build_jac_sparsity(
    *,
    data_src_col: np.ndarray,
    data_tgt_col: np.ndarray,
    prior_frame_cols: list[int],
    num_prior_points: int,
    num_params: int,
) -> scipy.sparse.csr_matrix:
    """Boolean sparsity pattern for `residual_fn`'s output w.r.t. its `[num_params]` input:
    each data row (one correspondence's `dx`, `dy`) depends only on its source and target
    frame's 8 columns each; each prior row (one grid point's `dx`, `dy` for one frame) depends
    only on that frame's own 8 columns. `data_src_col`/`data_tgt_col` are already
    `local_frame_position * 8` (the column offset, not a frame index).

    This is what lets `scipy.optimize.least_squares`'s numerical Jacobian estimation group
    columns that never share a nonzero row and perturb them together -- turning an
    `O(num_params)` cost per Jacobian evaluation (one perturbation per one of the ~800
    parameters) into roughly `O(max columns sharing a row)`, without which this pipeline's
    correspondence counts (hundreds of thousands of rows) make `least_squares` impractically
    slow. This is the sparsity structure named but not wired up in the plan this pipeline
    implements -- passing it here is required, not optional polish."""
    num_data_rows = 2 * data_src_col.shape[0]
    col_block = np.concatenate(
        [data_src_col[:, None] + np.arange(8)[None, :], data_tgt_col[:, None] + np.arange(8)[None, :]], axis=1
    )  # [R, 16]
    dx_rows = np.repeat(np.arange(0, num_data_rows, 2), 16)
    dy_rows = np.repeat(np.arange(1, num_data_rows, 2), 16)
    data_rows = np.concatenate([dx_rows, dy_rows])
    data_cols = np.concatenate([col_block.reshape(-1), col_block.reshape(-1)])

    prior_rows_list = [data_rows]
    prior_cols_list = [data_cols]
    row_offset = num_data_rows
    rows_per_frame = 2 * num_prior_points
    for frame_col in prior_frame_cols:
        rr = np.repeat(np.arange(row_offset, row_offset + rows_per_frame), 8)
        cc = np.tile(frame_col + np.arange(8), rows_per_frame)
        prior_rows_list.append(rr)
        prior_cols_list.append(cc)
        row_offset += rows_per_frame

    all_rows = np.concatenate(prior_rows_list)
    all_cols = np.concatenate(prior_cols_list)
    data = np.ones(all_rows.shape[0], dtype=bool)
    return scipy.sparse.csr_matrix((data, (all_rows, all_cols)), shape=(row_offset, num_params))


@dataclass
class RefinementResult:
    homography_refined: np.ndarray
    """[T, 3, 3]."""
    rejected: np.ndarray
    """[T] bool -- Step-4 outlier gate output, unchanged from the input."""
    unrecoverable: np.ndarray
    """[T] bool -- rejected AND unreachable from any accepted frame; `homography_refined`
    equals `homography_input` for these."""
    per_frame_confidence: np.ndarray
    """[T] float64 in [0, 1]."""
    mean_residual_px: np.ndarray
    """[T] float64, recomputed against `homography_refined` (not the pre-refinement value)."""
    n_correspondences: np.ndarray
    """[T] int64."""


def refine_homographies(
    *,
    homography_input: np.ndarray,
    correspondences: CorrespondenceSet,
    native_size: tuple[int, int],
    rejected: np.ndarray,
    huber_delta_px: float,
    lam: float,
    min_edge_correspondences: int = 10,
    ransac_seed_thresh_px: float = 8.0,
    prior_grid: tuple[int, int] = (3, 3),
    max_nfev: int = 200,
    max_points_per_pair_for_fit: int | None = 40,
    rng: np.random.Generator | None = None,
    verbose: int = 0,
) -> RefinementResult:
    """Seed rejected-but-recoverable frames (`seed_rejected_frames`), then jointly refine every
    non-unrecoverable frame's `sl(3)` delta against the pooled data + prior objective (module
    docstring), via `scipy.optimize.least_squares` (`method='trf'`, `tr_solver='lsmr'` -- the
    combination scipy recommends for large, sparse least-squares problems -- with an explicit
    `jac_sparsity`, see `_build_jac_sparsity`).

    `max_points_per_pair_for_fit` caps correspondence rows per `(src, tgt)` pair before fitting
    (`CorrespondenceSet.subsampled_per_pair`) -- real clips produce far more redundant points
    per pair than 8 parameters need, and `residual_fn` is re-evaluated many times per LM
    iteration, so this matters for wall-clock time; set to `None` to use every row. This only
    affects the optimizer's data term -- `mean_residual_px`/`n_correspondences` in the returned
    `RefinementResult` are still computed from the *full* `correspondences` set."""
    num_frames = homography_input.shape[0]
    homography_seeded, unrecoverable = seed_rejected_frames(
        homography_input, correspondences, rejected, num_frames, min_edge_correspondences, ransac_seed_thresh_px
    )

    keep_mask = ~(unrecoverable[correspondences.src_frame_idx] | unrecoverable[correspondences.tgt_frame_idx])
    correspondences_fit = CorrespondenceSet(
        src_frame_idx=correspondences.src_frame_idx[keep_mask],
        tgt_frame_idx=correspondences.tgt_frame_idx[keep_mask],
        src_uv=correspondences.src_uv[keep_mask],
        tgt_uv_d4rt=correspondences.tgt_uv_d4rt[keep_mask],
        visibility=correspondences.visibility[keep_mask],
        confidence=correspondences.confidence[keep_mask],
    )
    if max_points_per_pair_for_fit is not None:
        correspondences_fit = correspondences_fit.subsampled_per_pair(
            max_points_per_pair_for_fit, rng if rng is not None else np.random.default_rng(0)
        )

    optimizable_frame_idx = np.flatnonzero(~unrecoverable)
    num_optimizable = int(optimizable_frame_idx.shape[0])
    lambda_per_frame = np.where(rejected | unrecoverable, 0.0, lam)

    normalization = normalization_matrix(native_size)
    normalization_inv = np.linalg.inv(normalization)
    prior_points_native = _prior_grid_points(native_size, prior_grid)

    if num_optimizable == 0:
        # Whole clip unrecoverable: nothing to optimize, per the plan's degenerate-case
        # handling -- surface it as every frame unchanged and zero confidence rather than
        # erroring, so callers can decide how to report a totally-unrecoverable clip.
        homography_refined = homography_seeded.copy()
    else:

        def residual_fn(x: np.ndarray) -> np.ndarray:
            deltas = x.reshape(num_optimizable, 8)
            h_opt = build_homography_from_deltas(
                deltas, homography_seeded[optimizable_frame_idx], normalization, normalization_inv
            )
            h_full = homography_seeded.copy()
            h_full[optimizable_frame_idx] = h_opt

            data_vec = compute_residual_vectors(h_full, correspondences_fit).reshape(-1)
            data_vec = _huber_sqrt_transform(data_vec, huber_delta_px)

            prior_vec = prior_residual_flat(
                h_opt, homography_input, optimizable_frame_idx, lambda_per_frame[optimizable_frame_idx], prior_points_native
            )
            return np.concatenate([data_vec, prior_vec])

        frame_to_col = np.full(num_frames, -1, dtype=np.int64)
        frame_to_col[optimizable_frame_idx] = np.arange(num_optimizable) * 8
        prior_frame_cols = [i * 8 for i, frame in enumerate(optimizable_frame_idx) if lambda_per_frame[frame] > 0]
        jac_sparsity = _build_jac_sparsity(
            data_src_col=frame_to_col[correspondences_fit.src_frame_idx],
            data_tgt_col=frame_to_col[correspondences_fit.tgt_frame_idx],
            prior_frame_cols=prior_frame_cols,
            num_prior_points=int(prior_points_native.shape[0]),
            num_params=num_optimizable * 8,
        )

        x0 = np.zeros(num_optimizable * 8, dtype=np.float64)
        result = least_squares(
            residual_fn,
            x0,
            method="trf",
            loss="linear",
            max_nfev=max_nfev,
            jac_sparsity=jac_sparsity,
            tr_solver="lsmr",
            verbose=verbose,
        )

        deltas_final = result.x.reshape(num_optimizable, 8)
        h_opt_final = build_homography_from_deltas(
            deltas_final, homography_seeded[optimizable_frame_idx], normalization, normalization_inv
        )
        homography_refined = homography_seeded.copy()
        homography_refined[optimizable_frame_idx] = h_opt_final

    mean_residual_px, n_correspondences = aggregate_frame_residuals(homography_refined, correspondences, num_frames)

    adjacency = build_pair_graph(correspondences, num_frames, min_edge_correspondences)
    _seed_order, _parent, distance, _unreachable = bfs_seed_order(adjacency, ~rejected)
    bfs_distance = np.array([distance.get(frame, np.inf) for frame in range(num_frames)])
    per_frame_confidence = compute_per_frame_confidence(n_correspondences, bfs_distance, unrecoverable)

    return RefinementResult(
        homography_refined=homography_refined,
        rejected=rejected,
        unrecoverable=unrecoverable,
        per_frame_confidence=per_frame_confidence,
        mean_residual_px=mean_residual_px,
        n_correspondences=n_correspondences,
    )
