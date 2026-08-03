"""Validation metrics that never feed back into the optimization -- these exist so
"the refined homographies are better" is checked against something the objective in
`rink/refine.py` never saw, not just against its own residual going down.

Thin-class seg IoU is the primary one: `seg_warped` (already in the source npz -- the rink
template's one-hot mask warped into a frame's pixel space by *some* homography) is re-warped
to reflect a *different* homography without needing the raw template image, by composing with
the homography that produced the original `seg_warped` (`rewarp_seg_to_homography` below), then
compared against `seg_pred` (the estimator's own per-frame segmentation prediction, independent
of any homography). Everything here operates in the `HOMOGRAPH_ESTIMATION_WIDTH`-wide
(640px) canvas `seg_pred`/`seg_warped` are stored on, not native pixels.
"""

from __future__ import annotations

import cv2
import numpy as np

from rink.correspondences import CorrespondenceSet
from rink.query_points import THIN_CLASSES
from rink.residuals import compute_residuals


def rewarp_seg_to_homography(
    seg_warped_original: np.ndarray, homography_original_640: np.ndarray, homography_new_640: np.ndarray, canvas_size: tuple[int, int]
) -> np.ndarray:
    """`seg_warped_original` ([h, w, 12] uint8) was rendered by warping the rink template
    through `homography_original_640`. `M = inv(homography_original_640) @ homography_new_640`
    maps `homography_new_640`'s canvas pixels to `homography_original_640`'s canvas pixels --
    the space `seg_warped_original` is already indexed by -- so resampling
    `seg_warped_original` through `M` (nearest-neighbor, since the input is already
    one-hot/quantized) gives exactly the template's content under `homography_new_640`,
    without ever touching the raw template image (which this repo doesn't have -- see
    `rink/__init__.py`). `canvas_size` is `(width, height)`, matching `seg_warped`'s `(h, w)`
    shape reversed."""
    m = np.linalg.inv(homography_original_640) @ homography_new_640
    num_classes = seg_warped_original.shape[-1]
    out = np.zeros((canvas_size[1], canvas_size[0], num_classes), dtype=np.uint8)
    for c in range(num_classes):
        out[..., c] = cv2.warpPerspective(seg_warped_original[..., c], m, canvas_size, flags=cv2.INTER_NEAREST)
    return out


def thin_class_iou(seg_pred_frame: np.ndarray, seg_warped_frame: np.ndarray, classes: tuple[int, ...] = THIN_CLASSES) -> float:
    """IoU between `seg_pred_frame`'s and `seg_warped_frame`'s thin marking classes, pooled
    (any-of) across `classes`. NaN if neither has any of these classes present."""
    predicted = seg_pred_frame[..., list(classes)].any(axis=-1)
    warped = seg_warped_frame[..., list(classes)].any(axis=-1)
    union = int((predicted | warped).sum())
    if union == 0:
        return float("nan")
    return float((predicted & warped).sum()) / union


def corner_jitter(homography_native: np.ndarray, native_size: tuple[int, int]) -> np.ndarray:
    """`[T-2]` float64: 2nd-difference (discrete acceleration) of the 4 native-frame corners
    projected into template space, averaged over the 4 corners per frame -- lower is smoother.
    The same measurement used to characterize input noise in the plan this pipeline
    implements; useful as a secondary check only -- over-smoothing trivially wins this metric
    while destroying real camera motion, so it should never be optimized directly."""
    w, h = native_size
    corners = np.array([[0, 0, 1], [w - 1, 0, 1], [w - 1, h - 1, 1], [0, h - 1, 1]], dtype=np.float64).T  # [3, 4]
    projected = np.einsum("tij,jk->tik", homography_native, corners)  # [T, 3, 4]
    xy = (projected[:, :2, :] / projected[:, 2:3, :]).transpose(0, 2, 1)  # [T, 4, 2]
    acceleration = xy[2:] - 2.0 * xy[1:-1] + xy[:-2]
    return np.linalg.norm(acceleration, axis=2).mean(axis=1)


def residual_vs_temporal_distance(homography: np.ndarray, correspondences: CorrespondenceSet) -> dict[int, float]:
    """`{|i - j|: median residual px}` -- the Phase-0 degradation curve used to pick
    `--max-temporal-distance` (the plan's `k`): use the largest distance before residuals
    degrade, rather than assuming a fixed value."""
    residuals = compute_residuals(homography, correspondences)
    distances = np.abs(correspondences.tgt_frame_idx.astype(np.int64) - correspondences.src_frame_idx.astype(np.int64))
    return {int(d): float(np.median(residuals[distances == d])) for d in np.unique(distances)}


def residual_histogram(homography: np.ndarray, correspondences: CorrespondenceSet, bins: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """`(counts, bin_edges)` for the per-correspondence residual distribution -- inspect for
    bimodality (a clean outlier gate exists) vs. unimodality (Step 4's hard gate should be
    skipped in favor of the robust loss doing all the work) per Phase 0."""
    residuals = compute_residuals(homography, correspondences)
    return np.histogram(residuals, bins=bins)
