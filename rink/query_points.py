"""Per-frame query-point selection for the D4RT consistency check.

Three interchangeable selectors, all reachable through `select_query_points` with the same
signature, so `rink/correspondences.py` can swap between them via `--query-selection` without
caring which extra inputs each needs internally:

- `seg-thin` (default): use Wang et al.'s own `seg_pred` (already in the source npz) to
  restrict points to rink classes, weighted toward the thin marking classes. Plain ice is
  textureless, so points sampled there let D4RT slide along the plane and return
  confident-but-wrong matches; the thin markings are where correspondence is actually
  constrained, and they're the geometrically informative points anyway.
- `seg-uniform`: same seg-based restriction to rink classes, no preference among them.
- `plane-ransac`: no segmentation dependency -- fit the dominant 3D plane across D4RT's own
  depth predictions and keep inliers. Useful as a segmentation-free fallback / cross-check.
"""

from __future__ import annotations

import numpy as np
import torch

from rink.homography_io import HOMOGRAPH_ESTIMATION_WIDTH

BACKGROUND_CLASS = 0
THIN_CLASSES = (4, 5, 6, 8, 9, 10, 11)
"""blue_lines, face_off_circles, face_off_spots, neutral_zone_spots, goal_creases,
center_line, center_face_off_circle -- see
humanoid_annotations.homography.estimator._vendor.seg_details for the full 12-class palette
this one-hot `seg_pred` uses."""

_THIN_FRACTION = 0.75
"""Fraction of each frame's points drawn from THIN_CLASSES rather than the other non-
background (region) classes -- "preferentially", not exclusively, so some coverage of the
open ice regions survives for frames where thin markings are sparse or occluded."""


def select_query_points(
    method: str,
    *,
    native_size: tuple[int, int],
    num_points_per_frame: int,
    rng: np.random.Generator,
    seg_pred: np.ndarray | None = None,
    model: torch.nn.Module | None = None,
    video_model_rgb: np.ndarray | None = None,
    query_chunk_size: int = 1024,
) -> dict[int, np.ndarray]:
    """Return `{frame_local_idx: [N, 2] native-px (u, v) points}` for every frame in the clip.

    `seg_pred` ([T, h, w, 12] uint8 one-hot, `HOMOGRAPH_ESTIMATION_WIDTH`-scaled canvas) is
    required for `seg-thin`/`seg-uniform`. `model` + `video_model_rgb` ([T, Hm, Wm, 3] uint8,
    already resized to the model's input resolution) are required for `plane-ransac`.
    """
    if method in ("seg-thin", "seg-uniform"):
        assert seg_pred is not None, f"{method} requires seg_pred"
        thin_fraction = _THIN_FRACTION if method == "seg-thin" else 0.0
        return {
            t: _select_seg_points(
                seg_pred[t],
                native_size=native_size,
                num_points=num_points_per_frame,
                rng=rng,
                thin_fraction=thin_fraction,
            )
            for t in range(seg_pred.shape[0])
        }
    if method == "plane-ransac":
        assert model is not None and video_model_rgb is not None, "plane-ransac requires model + video_model_rgb"
        return _select_plane_ransac_points(
            model=model,
            video_model_rgb=video_model_rgb,
            native_size=native_size,
            num_points_per_frame=num_points_per_frame,
            query_chunk_size=query_chunk_size,
            rng=rng,
        )
    raise ValueError(f"Unknown query selection method: {method!r}")


def _sample_mask_pixels(mask: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """[n, 2] (row, col) pixels sampled without replacement from `mask`'s True positions;
    fewer than `n` if the mask doesn't have enough -- callers must tolerate variable counts."""
    if n <= 0:
        return np.zeros((0, 2), dtype=np.int64)
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    n = min(n, int(ys.size))
    idx = rng.choice(ys.size, size=n, replace=False)
    return np.stack([ys[idx], xs[idx]], axis=1)


def _select_seg_points(
    seg_pred_frame: np.ndarray,
    *,
    native_size: tuple[int, int],
    num_points: int,
    rng: np.random.Generator,
    thin_fraction: float,
) -> np.ndarray:
    w_native, _h_native = native_size
    seg_to_native = w_native / HOMOGRAPH_ESTIMATION_WIDTH

    thin_mask = seg_pred_frame[..., list(THIN_CLASSES)].any(axis=-1)
    nonbg_mask = seg_pred_frame[..., 1:].any(axis=-1)
    other_mask = nonbg_mask & ~thin_mask

    n_thin = int(round(num_points * thin_fraction))
    n_other = num_points - n_thin
    thin_px = _sample_mask_pixels(thin_mask, n_thin, rng)
    other_px = _sample_mask_pixels(other_mask, n_other, rng)
    seg_px_yx = np.concatenate([thin_px, other_px], axis=0)
    if seg_px_yx.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float64)

    native_xy = seg_px_yx[:, ::-1].astype(np.float64) * seg_to_native
    return native_xy


def _ransac_plane(
    points: np.ndarray, *, thresh: float, iters: int, rng: np.random.Generator
) -> tuple[np.ndarray, float, np.ndarray]:
    """Minimal 3-point-sample-and-vote RANSAC plane fit (unit normal, offset `d`, with
    `normal . x + d = 0`). Hand-rolled rather than a library call: neither scikit-image nor
    scikit-learn is a dependency of this repo, and this is the one place in the pipeline where
    classic minimal-sample RANSAC is actually appropriate -- unlike the frame-level outlier
    gate in `rink/residuals.py`, there is no independent reference model to score against
    here, only the point cloud itself."""
    n = points.shape[0]
    best_inliers = np.zeros((n,), dtype=bool)
    best_count = -1
    best_normal = np.array([0.0, 0.0, 1.0])
    best_d = 0.0
    for _ in range(iters):
        idx = rng.choice(n, size=3, replace=False)
        p0, p1, p2 = points[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-9:
            continue
        normal = normal / norm_len
        d = -float(normal @ p0)
        dist = np.abs(points @ normal + d)
        inliers = dist < thresh
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers, best_normal, best_d = count, inliers, normal, d

    if best_count >= 3:
        pts_in = points[best_inliers]
        centroid = pts_in.mean(axis=0)
        _, _, vt = np.linalg.svd(pts_in - centroid)
        normal = vt[-1]
        d = -float(normal @ centroid)
        best_inliers = np.abs(points @ normal + d) < thresh
        best_normal, best_d = normal, d
    return best_normal, best_d, best_inliers


def _select_plane_ransac_points(
    *,
    model: torch.nn.Module,
    video_model_rgb: np.ndarray,
    native_size: tuple[int, int],
    num_points_per_frame: int,
    query_chunk_size: int,
    rng: np.random.Generator,
    grid_cols: int = 64,
    grid_rows: int = 64,
    grid_max_points: int = 2048,
    min_confidence: float = 0.3,
    inlier_thresh_frac: float = 0.01,
    ransac_iters: int = 500,
) -> dict[int, np.ndarray]:
    # Imported lazily: these live in vis/build_like_demo.py, which pulls in the rest of the
    # demo-export machinery; only this selector needs it.
    from vis.build_like_demo import _build_uv_grid, _infer_point_cloud_ref0

    w_native, h_native = native_size
    query_uv_px = _build_uv_grid(width=w_native, height=h_native, cols=grid_cols, rows=grid_rows, max_points=grid_max_points)
    query_uv_norm = query_uv_px.copy()
    query_uv_norm[:, 0] /= float(max(w_native - 1, 1))
    query_uv_norm[:, 1] /= float(max(h_native - 1, 1))

    xyz_ref0, visibility, confidence, _chunk_transforms = _infer_point_cloud_ref0(
        model=model,
        video_model_rgb=video_model_rgb,
        point_query_uv_norm=query_uv_norm,
        query_chunk_size=query_chunk_size,
        umeyama_slide_window=False,
    )
    confidence_sigmoid = 1.0 / (1.0 + np.exp(-confidence))
    valid = visibility & (confidence_sigmoid > min_confidence) & np.all(np.isfinite(xyz_ref0), axis=-1)

    all_valid_pts = xyz_ref0[valid].astype(np.float64)
    if all_valid_pts.shape[0] < 50:
        raise RuntimeError(
            f"Only {all_valid_pts.shape[0]} valid 3D points across the clip -- too few to "
            "RANSAC-fit a rink plane. Try seg-thin/seg-uniform instead."
        )
    # xyz_ref0 has no fixed physical scale (arbitrary per-scene), so the inlier threshold is
    # relative to the point cloud's own extent rather than a fixed metric distance.
    extent = float(np.linalg.norm(all_valid_pts.max(axis=0) - all_valid_pts.min(axis=0)))
    thresh = inlier_thresh_frac * extent
    normal, d, _global_inliers = _ransac_plane(all_valid_pts, thresh=thresh, iters=ransac_iters, rng=rng)

    num_frames = xyz_ref0.shape[0]
    out: dict[int, np.ndarray] = {}
    for t in range(num_frames):
        frame_valid = valid[t]
        if not np.any(frame_valid):
            out[t] = np.zeros((0, 2), dtype=np.float64)
            continue
        dist = np.abs(xyz_ref0[t].astype(np.float64) @ normal + d)
        on_plane = frame_valid & (dist < thresh)
        idx = np.nonzero(on_plane)[0]
        if idx.size > num_points_per_frame:
            idx = rng.choice(idx, size=num_points_per_frame, replace=False)
        out[t] = query_uv_px[idx].astype(np.float64)
    return out
