"""Plane-fit homography synthesis: fit one global rink-plane model from D4RT camera geometry
(`rink/cameras.py`) and RANSAC-outlier-detect Wang et al.'s per-frame homographies against it,
per the D4RT-Ground-Truth Plane Fitting method.

Unlike `rink/refine.py`'s correspondence-based joint refinement -- which only ever enforces
*mutual* consistency between frames and therefore has an unfixable 8-DOF-per-clip gauge freedom
(replacing every `H_t` by `H_t M` for one fixed `M` leaves every pairwise residual exactly
unchanged) -- this method explains the *whole clip* with 11 global parameters
(`v = s*n/d in R^3` for the rink plane, `B in SL(3)` collapsing `K_0^{-1} A`) plus D4RT's own
per-frame camera pose. A block of frames that is smoothly wrong in the same way looks
self-consistent to the correspondence refiner but not to this one, since the plane model has no
freedom to bend to match a systematic error -- that is the whole reason this pipeline exists
alongside, not instead of, `rink/refine.py`.

Notation (matches the method write-up, with the `(n,d,s)` redundancy collapsed -- (M1) only
ever uses `s*n/d`, and (M2)/(M3) only ever use `K_0^{-1} A`, so those collapse to `v` and `B`
without changing what's fit):

    H_t^synth (template px -> frame-t px) = K_t (R_t - T_t v^T) B
    H_t^synth (frame-t px -> template px) = inv(above)      -- the direction this repo stores

`K_t`, `R_t` (`cameras.r_ref_to_cam[t]`), `T_t` (`cameras.t_ref_to_cam[t]`) come from
`rink/cameras.py`; `homography_input` (native px, frame -> template) is Wang et al.'s estimate,
same convention as `rink/homography_io.py:HomographyInput.homography`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from rink.cameras import FrameCameras
from rink.refine import _huber_sqrt_transform, _prior_grid_points, _project, build_homography_from_deltas, normalization_matrix

DEFAULT_TEMPLATE_SIZE = (600, 260)
"""(width, height) template px canvas every stored homography's codomain -- see
`rink/homography_io.py`'s module docstring for the source of this constant (this repo doesn't
carry the rink template image, only its canvas size, since it never imports
`humanoid_annotations`)."""

MIN_VALID_FRAMES = 4
"""Below this many D4RT-camera-valid frames there isn't enough independent evidence to trust an
11-parameter global fit; `synthesize_homographies` returns a degenerate (fully-passthrough)
result rather than fitting garbage."""


def _x_len(fix_plane_normal: bool) -> int:
    return 8 if fix_plane_normal else 11


def _unpack(x: np.ndarray, fix_plane_normal: bool) -> tuple[np.ndarray, np.ndarray]:
    if fix_plane_normal:
        return np.zeros(3, dtype=np.float64), x
    return x[:3], x[3:]


def _synth_homography_frame_to_template(
    v: np.ndarray, b: np.ndarray, k: np.ndarray, r_ref_to_cam: np.ndarray, t_ref_to_cam: np.ndarray
) -> np.ndarray | None:
    """`H_t^synth`, frame px -> template px (M1 collapsed x M3), or `None` if the synthesized
    template->frame matrix is singular (can happen transiently mid-optimization for a bad `v`,
    or persistently for a genuinely bad camera estimate)."""
    h_tmpl_to_frame = k @ (r_ref_to_cam - np.outer(t_ref_to_cam, v)) @ b
    try:
        return np.linalg.inv(h_tmpl_to_frame)
    except np.linalg.LinAlgError:
        return None


def _residual_per_frame(
    v: np.ndarray, b: np.ndarray, frame_idx: np.ndarray, cameras: FrameCameras, homography_input: np.ndarray, grid_native: np.ndarray
) -> np.ndarray:
    """`[len(frame_idx)]` mean template-px reprojection error (M5, in the stored-homography
    direction -- see module docstring) for each frame in `frame_idx`. `inf` where the
    synthesized matrix is singular, so such frames are never selected as inliers."""
    out = np.full(frame_idx.shape[0], np.inf, dtype=np.float64)
    for i, t in enumerate(frame_idx.tolist()):
        h_synth = _synth_homography_frame_to_template(v, b, cameras.k[t], cameras.r_ref_to_cam[t], cameras.t_ref_to_cam[t])
        if h_synth is None:
            continue
        tmpl_synth = _project(h_synth[None], grid_native)[0]
        tmpl_stored = _project(homography_input[t][None], grid_native)[0]
        out[i] = float(np.linalg.norm(tmpl_synth - tmpl_stored, axis=1).mean())
    return out


def _huber_rho(residual: np.ndarray, delta: float) -> np.ndarray:
    abs_r = np.abs(residual)
    return np.where(abs_r <= delta, 0.5 * residual**2, delta * (abs_r - 0.5 * delta))


def _fit_plane(
    *,
    frame_idx: np.ndarray,
    cameras: FrameCameras,
    homography_input: np.ndarray,
    grid_native: np.ndarray,
    normalization_tmpl: np.ndarray,
    normalization_tmpl_inv: np.ndarray,
    b0: np.ndarray,
    v0: np.ndarray,
    huber_delta_px: float,
    max_nfev: int,
    fix_plane_normal: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """One `scipy.optimize.least_squares` solve of (M4)/(M6) over `frame_idx`, `delta`-seeded
    at `b0`/`v0` (i.e. `x=0` reproduces `(v0, b0)` exactly, matching `rink/refine.py`'s own
    seed-and-perturb convention) -- returns the *absolute* `(v, B)`, not the delta. `b0` should
    be the caller's current best `B` (not the original closed-form init) on every call after the
    first, so each solve starts from a small, well-conditioned perturbation."""
    k_list = cameras.k[frame_idx]
    r_list = cameras.r_ref_to_cam[frame_idx]
    t_list = cameras.t_ref_to_cam[frame_idx]
    h_stored_list = homography_input[frame_idx]
    num_grid_rows = grid_native.shape[0] * 2

    def residual_fn(x: np.ndarray) -> np.ndarray:
        v, delta_b = _unpack(x, fix_plane_normal)
        b = build_homography_from_deltas(delta_b[None], b0[None], normalization_tmpl, normalization_tmpl_inv)[0]
        rows = np.empty((frame_idx.shape[0], num_grid_rows), dtype=np.float64)
        for i in range(frame_idx.shape[0]):
            h_synth = _synth_homography_frame_to_template(v, b, k_list[i], r_list[i], t_list[i])
            if h_synth is None:
                rows[i] = 1.0e6
                continue
            tmpl_synth = _project(h_synth[None], grid_native)[0]
            tmpl_stored = _project(h_stored_list[i][None], grid_native)[0]
            rows[i] = (tmpl_synth - tmpl_stored).reshape(-1)
        return _huber_sqrt_transform(rows.reshape(-1), huber_delta_px)

    x0 = np.zeros(_x_len(fix_plane_normal), dtype=np.float64)
    if not fix_plane_normal:
        x0[:3] = v0
    result = least_squares(residual_fn, x0, method="trf", loss="linear", max_nfev=max_nfev)
    v_out, delta_b_out = _unpack(result.x, fix_plane_normal)
    b_out = build_homography_from_deltas(delta_b_out[None], b0[None], normalization_tmpl, normalization_tmpl_inv)[0]
    return v_out, b_out, bool(result.success)


def _select_bootstrap_frames(
    valid_idx: np.ndarray, baseline_norm: np.ndarray, num_frames_total: int, bootstrap_frames: int
) -> np.ndarray:
    """Greedy pick of up to `bootstrap_frames` valid frames maximizing baseline `norm(T_t)`
    (best-conditioned for `v`, which is only observable through `T_t`'s component along it)
    subject to a minimum temporal gap, so the trust set isn't a cluster of near-duplicate
    frames -- falls back to ignoring the gap once the unclustered candidates run out."""
    order = valid_idx[np.argsort(-baseline_norm[valid_idx])]
    min_gap = max(1, num_frames_total // max(1, 2 * bootstrap_frames))
    chosen: list[int] = []
    for t in order.tolist():
        if all(abs(t - c) >= min_gap for c in chosen):
            chosen.append(t)
        if len(chosen) >= bootstrap_frames:
            break
    if len(chosen) < bootstrap_frames:
        for t in order.tolist():
            if t not in chosen:
                chosen.append(t)
            if len(chosen) >= bootstrap_frames:
                break
    return np.asarray(sorted(chosen), dtype=np.int64)


@dataclass
class PlaneSynthResult:
    homography_final: np.ndarray
    """[T, 3, 3] float64, native px frame -> template px -- what downstream consumers use.
    Equals `homography_synth` for every frame with a valid camera (per your "replace all"
    decision), and `homography_input` for `camera_invalid` frames (no synthesis is possible
    there -- see the module/`rink/cameras.py` docstrings)."""
    homography_synth: np.ndarray
    """[T, 3, 3] float64, the synthesized value even where unused (`camera_invalid`, where it
    equals `homography_input` as a passthrough placeholder -- check `camera_invalid`, not this
    array, to tell the two cases apart)."""
    inlier: np.ndarray
    """[T] bool -- final RANSAC/re-bootstrap inlier label (`r_t < tau_template_px`). Does not
    gate `homography_final` (every valid-camera frame is replaced regardless); only controls
    which frames the fit trusts."""
    camera_invalid: np.ndarray
    """[T] bool -- `~cameras.valid`, plus any frame where synthesis was tried but produced a
    singular matrix."""
    residual_px: np.ndarray
    """[T] float64, template px, `r_t` from (M5) against the final `(v, B)`. NaN for
    `camera_invalid` frames."""
    plane_v: np.ndarray
    """[3] float64 -- `s*n/d`, the identifiable combination (see module docstring)."""
    transform_b: np.ndarray
    """[3, 3] float64 -- the fitted `B` (collapses `K_0^{-1} A`)."""


def synthesize_homographies(
    *,
    homography_input: np.ndarray,
    cameras: FrameCameras,
    native_size: tuple[int, int],
    template_size: tuple[int, int] = DEFAULT_TEMPLATE_SIZE,
    tau_template_px: float = 12.0,
    huber_delta_px: float = 6.0,
    n_ransac_iter: int = 200,
    minimal_subset_size: int = 3,
    bootstrap_frames: int = 8,
    max_refit_iters: int = 5,
    fix_plane_normal: bool = False,
    grid: tuple[int, int] = (9, 9),
    max_nfev: int = 200,
    rng: np.random.Generator | None = None,
) -> PlaneSynthResult:
    """Full pipeline: bootstrap (M4) -> RANSAC (5.1-5.5) -> refit (M6) -> re-bootstrap (6) ->
    replacement (7/8, "replace all" variant). See the module docstring for why this exists
    alongside `rink/refine.py:refine_homographies` rather than instead of it."""
    rng = rng if rng is not None else np.random.default_rng(0)
    num_frames = int(homography_input.shape[0])
    camera_invalid = ~cameras.valid
    valid_idx = np.flatnonzero(cameras.valid)

    grid_native = _prior_grid_points(native_size, grid)
    normalization_tmpl = normalization_matrix(template_size)
    normalization_tmpl_inv = np.linalg.inv(normalization_tmpl)

    if valid_idx.shape[0] < max(minimal_subset_size, MIN_VALID_FRAMES):
        return PlaneSynthResult(
            homography_final=homography_input.copy(),
            homography_synth=homography_input.copy(),
            inlier=np.zeros(num_frames, dtype=bool),
            camera_invalid=camera_invalid,
            residual_px=np.full(num_frames, np.nan),
            plane_v=np.zeros(3, dtype=np.float64),
            transform_b=np.eye(3, dtype=np.float64),
        )

    baseline_norm = np.linalg.norm(cameras.t_ref_to_cam, axis=1)
    t0 = int(valid_idx[np.argmax(baseline_norm[valid_idx])])
    h_hat_t0 = np.linalg.inv(homography_input[t0])  # template -> frame t0 px
    b_init = np.linalg.solve(cameras.k[t0] @ cameras.r_ref_to_cam[t0], h_hat_t0)  # v=0 closed-form init

    def fit(frame_idx: np.ndarray, b0: np.ndarray, v0: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        return _fit_plane(
            frame_idx=frame_idx, cameras=cameras, homography_input=homography_input, grid_native=grid_native,
            normalization_tmpl=normalization_tmpl, normalization_tmpl_inv=normalization_tmpl_inv, b0=b0, v0=v0,
            huber_delta_px=huber_delta_px, max_nfev=max_nfev, fix_plane_normal=fix_plane_normal,
        )

    bootstrap_idx = _select_bootstrap_frames(valid_idx, baseline_norm, num_frames, bootstrap_frames)
    v_cur, b_cur, _ = fit(bootstrap_idx, b_init, np.zeros(3, dtype=np.float64))

    best_inlier_mask: np.ndarray | None = None
    best_score = np.inf
    for _ in range(n_ransac_iter):
        sample = rng.choice(valid_idx, size=minimal_subset_size, replace=False)
        v_cand, b_cand, ok = fit(sample, b_cur, v_cur)
        if not ok:
            continue
        r_valid = _residual_per_frame(v_cand, b_cand, valid_idx, cameras, homography_input, grid_native)
        inlier_mask = np.zeros(num_frames, dtype=bool)
        inlier_mask[valid_idx] = np.isfinite(r_valid) & (r_valid < tau_template_px)
        count = int(inlier_mask.sum())
        score = float(np.sum(_huber_rho(r_valid[np.isfinite(r_valid)], huber_delta_px)))
        better = best_inlier_mask is None or count > int(best_inlier_mask.sum()) or (
            count == int(best_inlier_mask.sum()) and score < best_score
        )
        if better:
            best_inlier_mask, best_score = inlier_mask, score
            v_cur, b_cur = v_cand, b_cand

    if best_inlier_mask is None:
        r_valid = _residual_per_frame(v_cur, b_cur, valid_idx, cameras, homography_input, grid_native)
        best_inlier_mask = np.zeros(num_frames, dtype=bool)
        best_inlier_mask[valid_idx] = np.isfinite(r_valid) & (r_valid < tau_template_px)

    inlier_mask = best_inlier_mask
    for _ in range(max_refit_iters):
        inlier_idx = np.flatnonzero(inlier_mask)
        if inlier_idx.shape[0] < minimal_subset_size:
            break
        v_new, b_new, ok = fit(inlier_idx, b_cur, v_cur)
        if not ok:
            break
        v_cur, b_cur = v_new, b_new
        r_valid = _residual_per_frame(v_cur, b_cur, valid_idx, cameras, homography_input, grid_native)
        updated_mask = np.zeros(num_frames, dtype=bool)
        updated_mask[valid_idx] = np.isfinite(r_valid) & (r_valid < tau_template_px)
        stable = np.array_equal(updated_mask, inlier_mask)
        inlier_mask = updated_mask
        if stable:
            break

    homography_synth = homography_input.copy()
    residual_px = np.full(num_frames, np.nan, dtype=np.float64)
    synth_failed = np.zeros(num_frames, dtype=bool)
    r_final = _residual_per_frame(v_cur, b_cur, valid_idx, cameras, homography_input, grid_native)
    for i, t in enumerate(valid_idx.tolist()):
        h_synth = _synth_homography_frame_to_template(v_cur, b_cur, cameras.k[t], cameras.r_ref_to_cam[t], cameras.t_ref_to_cam[t])
        if h_synth is None:
            synth_failed[t] = True
            continue
        homography_synth[t] = h_synth
        residual_px[t] = r_final[i]

    camera_invalid_out = camera_invalid | synth_failed
    homography_final = np.where(camera_invalid_out[:, None, None], homography_input, homography_synth)
    inlier_mask = inlier_mask & ~synth_failed

    return PlaneSynthResult(
        homography_final=homography_final,
        homography_synth=homography_synth,
        inlier=inlier_mask,
        camera_invalid=camera_invalid_out,
        residual_px=residual_px,
        plane_v=v_cur,
        transform_b=b_cur,
    )
