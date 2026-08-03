"""Residual computation, per-frame aggregation, and the frame-level outlier gate.

For a query point (u, v) selected in source frame i, the chain is: map to the rink template
via `H_i` (frame pixel -> template pixel, per `HomographyDataset`'s convention), then map that
template point back into target frame j via `H_j^{-1}` (template -> frame pixel). If `H_i` and
`H_j` were both perfect this lands exactly on D4RT's own tracked position of that point in
frame j; the gap between them is the consistency signal.

NOTE the inversion direction: `H_j^{-1} H_i`, not `H_j H_i^{-1}` -- `dataset.py` documents `H`
as frame-pixel -> template-pixel, so going template -> frame-j needs the inverse of `H_j`, the
*target* frame, not the source.
"""

from __future__ import annotations

import numpy as np

from rink.correspondences import CorrespondenceSet


def compute_residual_vectors(homography: np.ndarray, correspondences: CorrespondenceSet) -> np.ndarray:
    """[R, 2] signed `(predicted - D4RT) native px` in the *target* frame -- that's where
    D4RT's measurement noise lives, so it's the correct space for a data term (see
    `rink/refine.py`). Kept separate from `compute_residuals` (the scalar norm) since the LM
    cost function needs signed per-component values, not the norm."""
    homography_inv = np.linalg.inv(homography)  # [T, 3, 3], one inversion per frame, not per row

    src_uv = correspondences.src_uv
    ones = np.ones((src_uv.shape[0], 1))
    src_homogeneous = np.concatenate([src_uv, ones], axis=1)  # [R, 3]

    h_src = homography[correspondences.src_frame_idx]  # [R, 3, 3]
    template_h = np.einsum("rij,rj->ri", h_src, src_homogeneous)
    template_xy = template_h[:, :2] / template_h[:, 2:3]

    h_inv_tgt = homography_inv[correspondences.tgt_frame_idx]  # [R, 3, 3]
    template_homogeneous = np.concatenate([template_xy, np.ones((template_xy.shape[0], 1))], axis=1)
    pred_tgt_h = np.einsum("rij,rj->ri", h_inv_tgt, template_homogeneous)
    pred_tgt_xy = pred_tgt_h[:, :2] / pred_tgt_h[:, 2:3]

    return pred_tgt_xy - correspondences.tgt_uv_d4rt


def compute_residuals(homography: np.ndarray, correspondences: CorrespondenceSet) -> np.ndarray:
    """[R] float64 Euclidean norm of `compute_residual_vectors` -- native px in the target
    frame."""
    return np.linalg.norm(compute_residual_vectors(homography, correspondences), axis=1)


def aggregate_frame_residuals(
    homography: np.ndarray, correspondences: CorrespondenceSet, num_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """`(mean_residual_px [T], n_correspondences [T])`.

    `mean_residual_px[i]` = median-over-neighbor-frame-j of (median-over-points residual), i.e.
    `r_bar_i = median_j median_(u,v) r_ij(u,v)`, pooling rows where frame `i` is either the
    source or the target -- both directions carry the same evidence about whether `H_i` agrees
    with its neighbors, and `rink/correspondences.py` already produces both directions as
    separate rows. NaN where a frame has no surviving correspondences at all.
    """
    residuals = compute_residuals(homography, correspondences)
    frame_residual = np.full(num_frames, np.nan, dtype=np.float64)
    n_correspondences = np.zeros(num_frames, dtype=np.int64)

    for frame in range(num_frames):
        as_src = correspondences.src_frame_idx == frame
        as_tgt = correspondences.tgt_frame_idx == frame
        involved = as_src | as_tgt
        n_correspondences[frame] = int(involved.sum())
        if not np.any(involved):
            continue
        other_frame = np.where(as_src[involved], correspondences.tgt_frame_idx[involved], correspondences.src_frame_idx[involved])
        res = residuals[involved]
        per_neighbor_medians = [np.median(res[other_frame == j]) for j in np.unique(other_frame)]
        frame_residual[frame] = float(np.median(per_neighbor_medians))

    return frame_residual, n_correspondences


def outlier_gate(
    frame_residual: np.ndarray,
    n_correspondences: np.ndarray,
    *,
    mad_scale: float = 3.0,
    min_correspondences: int = 20,
    min_residual_floor_px: float = 3.0,
) -> np.ndarray:
    """[T] bool, True = rejected (gets `lambda_t = 0` in `rink/refine.py` -- not removed, just
    stripped of its prior anchor). Threshold is `median + mad_scale * 1.4826 * MAD` (1.4826
    makes MAD a consistent estimator of sigma under normality), floored at
    `median + min_residual_floor_px` so a clip with tightly clustered residuals isn't forced to
    reject frames on noise alone. Frames with too few surviving correspondences are rejected
    outright regardless of their residual value, since `r_bar_i` is unreliable there."""
    valid = np.isfinite(frame_residual) & (n_correspondences >= min_correspondences)
    rejected = ~valid
    if np.any(valid):
        median_r = float(np.median(frame_residual[valid]))
        mad = float(np.median(np.abs(frame_residual[valid] - median_r)))
        threshold = max(median_r + mad_scale * 1.4826 * mad, median_r + min_residual_floor_px)
        rejected = rejected | (frame_residual > threshold)
    return rejected
