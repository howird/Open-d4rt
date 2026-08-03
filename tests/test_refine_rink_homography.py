"""Synthetic-ground-truth tests for `rink/refine.py` and `rink/residuals.py`.

These isolate the optimization logic from the model/inference stack entirely: a smooth,
known-valid `H_t` trajectory is built directly from the pipeline's own `sl(3)` parameterization
(`build_homography_from_deltas`), and D4RT's correspondence answers are synthesized *exactly*
from that ground truth rather than queried from the model (`_perfect_correspondences`). This is
the only place in the pipeline that gets real ground truth to check against -- everything else
runs on real data with no known-correct answer.
"""

from __future__ import annotations

import numpy as np

from infer_track_3d import _make_anchor_clip_indices, _make_sliding_window_clip_ranges
from rink.correspondences import CorrespondenceSet, assign_pairs_to_windows, plan_anchor_pairs
from rink.refine import build_homography_from_deltas, normalization_matrix, refine_homographies
from rink.residuals import aggregate_frame_residuals, compute_residuals, outlier_gate

NATIVE_SIZE = (640, 360)


def _synthetic_ground_truth(num_frames: int, seed: int = 0) -> np.ndarray:
    """A smooth, guaranteed-invertible `H_t` trajectory, built via the pipeline's own `sl(3)`
    parameterization so every frame is a valid homography by construction."""
    del seed  # trajectory shape is deterministic; kept for call-site symmetry with rng-based helpers
    base = np.array([[0.8, 0.05, 20.0], [0.02, 0.75, -50.0], [1e-4, 5e-4, 1.0]])
    t = np.linspace(0.0, 2 * np.pi, num_frames)
    deltas = 0.05 * np.stack(
        [np.sin(t), np.cos(t), np.sin(2 * t), np.cos(2 * t), np.sin(3 * t), np.cos(3 * t), 0.02 * np.sin(t), 0.02 * np.cos(t)],
        axis=1,
    )
    normalization = normalization_matrix(NATIVE_SIZE)
    normalization_inv = np.linalg.inv(normalization)
    h_seed = np.tile(base[None], (num_frames, 1, 1))
    return build_homography_from_deltas(deltas, h_seed, normalization, normalization_inv)


def _query_grid(native_size: tuple[int, int], cols: int = 5, rows: int = 5) -> np.ndarray:
    w, h = native_size
    xs = np.linspace(20, w - 20, cols)
    ys = np.linspace(20, h - 20, rows)
    grid_x, grid_y = np.meshgrid(xs, ys, indexing="xy")
    return np.stack([grid_x.ravel(), grid_y.ravel()], axis=1)


def _project_points(homography: np.ndarray, points: np.ndarray) -> np.ndarray:
    ones = np.ones((points.shape[0], 1))
    points_h = np.concatenate([points, ones], axis=1)
    projected_h = (homography @ points_h.T).T
    return projected_h[:, :2] / projected_h[:, 2:3]


def _perfect_correspondences(h_true: np.ndarray, native_size: tuple[int, int], max_temporal_distance: int) -> CorrespondenceSet:
    """Every pair `(i, j)` with `0 < |i-j| <= k`, using `h_true` to synthesize D4RT's answer
    exactly (no noise, full visibility/confidence) -- a stand-in for a perfect D4RT."""
    num_frames = h_true.shape[0]
    points = _query_grid(native_size)
    rows_src, rows_tgt, rows_src_uv, rows_tgt_uv = [], [], [], []
    for i in range(num_frames):
        template_xy = _project_points(h_true[i], points)
        h_inv = np.linalg.inv(h_true)
        for j in range(max(0, i - max_temporal_distance), min(num_frames, i + max_temporal_distance + 1)):
            if j == i:
                continue
            frame_j_xy = _project_points(h_inv[j], template_xy)
            n = points.shape[0]
            rows_src.append(np.full(n, i, dtype=np.int64))
            rows_tgt.append(np.full(n, j, dtype=np.int64))
            rows_src_uv.append(points)
            rows_tgt_uv.append(frame_j_xy)

    total = sum(len(a) for a in rows_src)
    return CorrespondenceSet(
        src_frame_idx=np.concatenate(rows_src),
        tgt_frame_idx=np.concatenate(rows_tgt),
        src_uv=np.concatenate(rows_src_uv),
        tgt_uv_d4rt=np.concatenate(rows_tgt_uv),
        visibility=np.ones(total, dtype=bool),
        confidence=np.ones(total, dtype=np.float64),
    )


def test_perfect_correspondences_have_zero_residual_against_ground_truth():
    """Sanity check on the test helper itself: if `homography == h_true` exactly, the
    synthesized correspondences must be perfectly self-consistent."""
    h_true = _synthetic_ground_truth(num_frames=10)
    correspondences = _perfect_correspondences(h_true, NATIVE_SIZE, max_temporal_distance=3)
    residuals = compute_residuals(h_true, correspondences)
    assert np.max(residuals) < 1e-6


def test_outlier_gate_flags_deliberately_perturbed_frames():
    """Perturbing a couple of frames by a large `sl(3)` offset should make the aggregated
    D4RT residual flag exactly those frames and nothing else."""
    num_frames = 20
    h_true = _synthetic_ground_truth(num_frames)
    correspondences = _perfect_correspondences(h_true, NATIVE_SIZE, max_temporal_distance=5)

    normalization = normalization_matrix(NATIVE_SIZE)
    normalization_inv = np.linalg.inv(normalization)
    big_delta = np.array([[0.3, -0.2, 0.1, 0.15, 0.1, -0.1, 0.02, -0.02]])
    homography_input = h_true.copy()
    bad_frames = [5, 12]
    for frame in bad_frames:
        homography_input[frame] = build_homography_from_deltas(
            big_delta, h_true[frame : frame + 1], normalization, normalization_inv
        )[0]

    frame_residual, n_correspondences = aggregate_frame_residuals(homography_input, correspondences, num_frames)
    rejected = outlier_gate(frame_residual, n_correspondences, mad_scale=3.0, min_correspondences=1, min_residual_floor_px=1.0)

    assert rejected[bad_frames].all()
    good_frames = [f for f in range(num_frames) if f not in bad_frames]
    assert not rejected[good_frames].any()


def test_refine_recovers_perturbed_frames_toward_ground_truth():
    """The core recovery test: badly-perturbed frames, after being rejected and refined,
    should land much closer to the (otherwise unknown-to-the-optimizer) ground truth than the
    perturbed input was."""
    num_frames = 20
    h_true = _synthetic_ground_truth(num_frames)
    correspondences = _perfect_correspondences(h_true, NATIVE_SIZE, max_temporal_distance=5)

    normalization = normalization_matrix(NATIVE_SIZE)
    normalization_inv = np.linalg.inv(normalization)
    big_delta = np.array([[0.3, -0.2, 0.1, 0.15, 0.1, -0.1, 0.02, -0.02]])
    homography_input = h_true.copy()
    bad_frames = [5, 12]
    for frame in bad_frames:
        homography_input[frame] = build_homography_from_deltas(
            big_delta, h_true[frame : frame + 1], normalization, normalization_inv
        )[0]

    frame_residual, n_correspondences = aggregate_frame_residuals(homography_input, correspondences, num_frames)
    rejected = outlier_gate(frame_residual, n_correspondences, mad_scale=3.0, min_correspondences=1, min_residual_floor_px=1.0)
    assert rejected[bad_frames].all()

    result = refine_homographies(
        homography_input=homography_input,
        correspondences=correspondences,
        native_size=NATIVE_SIZE,
        rejected=rejected,
        huber_delta_px=2.0,
        lam=0.05,
        min_edge_correspondences=1,
        ransac_seed_thresh_px=5.0,
    )
    assert not result.unrecoverable.any()

    probe = _query_grid(NATIVE_SIZE, cols=7, rows=7)
    for frame in bad_frames:
        true_tmpl = _project_points(h_true[frame], probe)
        refined_tmpl = _project_points(result.homography_refined[frame], probe)
        input_tmpl = _project_points(homography_input[frame], probe)
        refined_error = float(np.linalg.norm(refined_tmpl - true_tmpl, axis=1).mean())
        input_error = float(np.linalg.norm(input_tmpl - true_tmpl, axis=1).mean())
        assert refined_error < input_error * 0.2, f"frame {frame}: refined={refined_error:.2f}px not much better than input={input_error:.2f}px"


def test_refine_is_stationary_when_input_already_consistent():
    """If every frame's homography is already perfectly mutually consistent (the ground truth
    itself), the optimizer has nothing to fix and should not move any frame."""
    num_frames = 12
    h_true = _synthetic_ground_truth(num_frames)
    correspondences = _perfect_correspondences(h_true, NATIVE_SIZE, max_temporal_distance=4)
    rejected = np.zeros(num_frames, dtype=bool)

    result = refine_homographies(
        homography_input=h_true,
        correspondences=correspondences,
        native_size=NATIVE_SIZE,
        rejected=rejected,
        huber_delta_px=2.0,
        lam=0.1,
        min_edge_correspondences=1,
        ransac_seed_thresh_px=5.0,
    )
    probe = _query_grid(NATIVE_SIZE, cols=7, rows=7)
    for frame in range(num_frames):
        true_tmpl = _project_points(h_true[frame], probe)
        refined_tmpl = _project_points(result.homography_refined[frame], probe)
        assert float(np.linalg.norm(refined_tmpl - true_tmpl, axis=1).max()) < 0.5


def test_large_lambda_keeps_output_near_input():
    """`lambda -> large` should behave like `lambda -> infinity`: even facing a data term that
    disagrees with the input everywhere (a shared, frame-independent perturbation -- the one
    error this method structurally cannot correct, see `rink/refine.py`'s module docstring),
    the refined output should barely move from the input."""
    num_frames = 10
    h_true = _synthetic_ground_truth(num_frames)
    correspondences = _perfect_correspondences(h_true, NATIVE_SIZE, max_temporal_distance=3)

    normalization = normalization_matrix(NATIVE_SIZE)
    normalization_inv = np.linalg.inv(normalization)
    shared_delta = np.tile(np.array([[0.05, -0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), (num_frames, 1))
    homography_input = build_homography_from_deltas(shared_delta, h_true, normalization, normalization_inv)
    rejected = np.zeros(num_frames, dtype=bool)

    result = refine_homographies(
        homography_input=homography_input,
        correspondences=correspondences,
        native_size=NATIVE_SIZE,
        rejected=rejected,
        huber_delta_px=2.0,
        lam=1.0e6,
        min_edge_correspondences=1,
        ransac_seed_thresh_px=5.0,
        max_nfev=50,
    )
    probe = _query_grid(NATIVE_SIZE, cols=5, rows=5)
    for frame in range(num_frames):
        input_tmpl = _project_points(homography_input[frame], probe)
        refined_tmpl = _project_points(result.homography_refined[frame], probe)
        assert float(np.linalg.norm(refined_tmpl - input_tmpl, axis=1).max()) < 1.0


def test_sliding_windows_never_exceed_clip_frames():
    """Every local `t_src`/`t_tgt` this pipeline hands to the model must be `< clip_frames` --
    out-of-range indices are *silently* clamped (`src/model/query_embedding.py`), never raise,
    so this has to be checked structurally rather than relying on an exception surfacing."""
    num_frames = 100
    clip_frames = 32
    windows = _make_sliding_window_clip_ranges(num_frames, clip_frames)
    for start, end in windows:
        assert end - start <= clip_frames

    window_pairs = assign_pairs_to_windows(num_frames, windows, max_temporal_distance=5)
    for (start, end), pairs in window_pairs.items():
        for i, j in pairs:
            assert start <= i < end
            assert start <= j < end
            assert 0 <= i - start < clip_frames
            assert 0 <= j - start < clip_frames


def test_anchor_pairs_span_the_whole_clip_and_stay_within_clip_frames():
    """Long-range anchor pairs (the loop-closure edges added after real-data drift was
    observed) must actually reach far from the anchor -- not just duplicate what short-range
    windows already cover -- and every clip `_make_anchor_clip_indices` builds for them must
    still respect the model's hard `clip_frames` limit."""
    num_frames = 100
    clip_frames = 32
    anchor_idx = num_frames // 2
    pairs = plan_anchor_pairs(num_frames, anchor_idx, stride=10)

    assert all(anchor_idx in pair for pair in pairs)
    max_span = max(abs(src - tgt) for src, tgt in pairs)
    assert max_span > clip_frames, "anchor pairs should reach farther than any single sliding window could"

    for src, tgt in pairs:
        clip_indices = _make_anchor_clip_indices(num_frames=num_frames, clip_frames=clip_frames, target_idx=tgt, source_idx=src)
        assert clip_indices.shape[0] <= clip_frames
        assert src in clip_indices.tolist()
        assert tgt in clip_indices.tolist()


def test_outlier_gate_rejects_sparse_frames():
    """A frame with too few surviving correspondences is rejected regardless of its residual
    magnitude, since `r_bar_i` is unreliable there."""
    frame_residual = np.array([1.0, 1.0, np.nan])
    n_correspondences = np.array([100, 5, 0])
    rejected = outlier_gate(frame_residual, n_correspondences, mad_scale=3.0, min_correspondences=10, min_residual_floor_px=3.0)
    assert rejected.tolist() == [False, True, True]
