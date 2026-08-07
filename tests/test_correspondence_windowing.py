"""Tests for the D4RT clip-windowing helpers `humanoid_annotations`'s
`homography.video_refiner.d4rt_query.correspondences` builds `CorrespondenceSet`s against --
these stay in Open-d4rt (rather than living alongside the rest of the correspondence-planning
tests in humanoid_annotations) because they exercise `infer_track_3d.py`'s clip-windowing
internals (`_make_sliding_window_clip_ranges`/`_make_anchor_clip_indices`), which are
Open-d4rt/D4RT internals, not part of the portable optimization math.
"""

from __future__ import annotations

from humanoid_annotations.homography.video_refiner import assign_pairs_to_windows, plan_anchor_pairs
from infer_track_3d import _make_anchor_clip_indices, _make_sliding_window_clip_ranges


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
