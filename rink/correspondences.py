"""D4RT pairwise-query construction for the rink-homography consistency check.
`CorrespondenceSet` and the pure window/pair-planning functions
(`assign_pairs_to_windows`/`plan_anchor_pairs`) are defined in
`humanoid_annotations.homography.video_refiner.correspondences` (a separate repo -- see
`rink/__init__.py`) and imported back into this module, so there is one definition of them
rather than two; this module holds only the D4RT-model-querying that builds a
`CorrespondenceSet` from a video + query points.

Two edge types, both producing rows in the same flat `CorrespondenceSet`:

- Short-range: every `(src_frame, tgt_frame)` pair with `0 < |i-j| <= k` inside a contiguous,
  overlapping clip-length window (`_make_sliding_window_clip_ranges`, reused as-is from
  `infer_track_3d.py` -- the same windowing `vis/build_like_demo.py`'s camera branches use for
  long videos). Dense, cheap (one `encode_video` per window, shared across many pairs), and
  accurate for nearby frames.
- Long-range/anchor: a sparse set of `(anchor_frame, frame)` pairs spanning the whole clip
  (`plan_anchor_pairs`), each queried via its own `_make_anchor_clip_indices`-built clip (the
  same non-contiguous-frame-selection trick the camera branches use, reused here for the
  opposite reason -- pinning two frames that are *far apart* into one window). This is a
  SLAM-style loop-closure edge: a bias that changes too slowly to disagree with any nearby
  frame can still disagree enormously with a frame far away in time, and purely short-range
  windows cannot see that at all. An earlier version of this pipeline had only short-range
  windows on the reasoning that "every H_t is an independent absolute estimate, so there's
  nothing to accumulate" -- that turned out to be wrong empirically: the joint *optimization*
  (not the input priors) can still let a slow drift accumulate across the clip if only local
  consistency is enforced, since nothing then anchors the sequence as a whole. Long-range pairs
  are the fix, more expensive (one `encode_video` per pair rather than per window), hence kept
  sparse (`--anchor-stride`).

Both query directions for a pair are produced for short-range edges automatically (the
window/pair-assignment loop treats every frame in a window as a source in turn, so frame j is
later also visited as its own source with i among its targets); `plan_anchor_pairs` includes
both directions explicitly since anchor pairs aren't grouped by a shared window. This is what
gives the residual aggregation in `rink/residuals.py` a bidirectional signal about each frame.
"""

from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from humanoid_annotations.homography.video_refiner import CorrespondenceSet, assign_pairs_to_windows, plan_anchor_pairs
from infer_track_3d import _build_query_for_targets, _make_anchor_clip_indices, _make_sliding_window_clip_ranges, _resize_video
from src.eval.tasks import _encode_model_memory, _model_clip_frames, _run_model_for_queries


def _query_pairs_in_clip(
    *,
    model: torch.nn.Module,
    video_clip: torch.Tensor,
    aspect_ratio: torch.Tensor,
    native_size: tuple[int, int],
    pairs: list[tuple[int, int]],
    global_to_local: dict[int, int],
    points_by_global_frame: dict[int, np.ndarray],
    query_chunk_size: int,
) -> CorrespondenceSet:
    """One `encode_video` for the whole clip, reused across every source frame's query batch.
    `global_to_local` maps this clip's frame indices (global, into the game's full
    `frame_nums`/`homography` arrays) to local indices (into `video_clip`'s frame axis) --
    explicit rather than a `- window_start` subtraction, since callers may build `video_clip`
    from either a contiguous window (`build_correspondences`'s short-range path) or a sparse,
    non-contiguous `_make_anchor_clip_indices` selection (the long-range path).

    Only the `t_cam = t_tgt` ("local") pass is run -- `_infer_tracks`
    (`infer_track_3d.py:432-437`) takes `uv_2d`/`visibility`/`confidence` from that pass alone,
    never from the `t_cam = 0` ("ref0") pass, so running both here (as
    `_run_clip_queries_for_target_indices` would) would be double the cost for outputs this
    pipeline never uses."""
    w_native, h_native = native_size
    device = next(model.parameters()).device
    memory = _encode_model_memory(model=model, video_b=video_clip, aspect_b=aspect_ratio)

    pairs_by_src: dict[int, list[int]] = {}
    for src, tgt in pairs:
        pairs_by_src.setdefault(src, []).append(tgt)

    segments: list[CorrespondenceSet] = []
    for src_global, tgt_globals in pairs_by_src.items():
        src_points_native = points_by_global_frame.get(src_global)
        if src_points_native is None or src_points_native.shape[0] == 0:
            continue
        num_pts = int(src_points_native.shape[0])
        num_tgts = len(tgt_globals)

        src_uv_norm = src_points_native.copy()
        src_uv_norm[:, 0] /= float(max(w_native - 1, 1))
        src_uv_norm[:, 1] /= float(max(h_native - 1, 1))

        src_local = global_to_local[src_global]
        tgt_locals = np.asarray([global_to_local[t] for t in tgt_globals], dtype=np.int64)

        # Point-major ordering (point 0's targets, then point 1's targets, ...) -- must match
        # between the query build and the row construction below.
        repeated_uv = np.repeat(src_uv_norm, num_tgts, axis=0)
        t_src = np.full((num_pts * num_tgts,), src_local, dtype=np.int64)
        t_tgt = np.tile(tgt_locals, num_pts)
        query = _build_query_for_targets(repeated_uv, t_src, t_tgt, t_cam=t_tgt.copy(), device=device)
        pred = _run_model_for_queries(
            model=model,
            video_b=video_clip,
            aspect_b=aspect_ratio,
            query=query,
            chunk_size=max(1, int(query_chunk_size)),
            memory_b=memory,
        )

        uv_norm = pred["uv_2d"].numpy().reshape(num_pts, num_tgts, 2)
        vis_logit = pred["visibility"].numpy().reshape(num_pts, num_tgts)
        conf_logit = pred["confidence"].numpy().reshape(num_pts, num_tgts)

        uv_px = uv_norm.astype(np.float64)
        uv_px[..., 0] *= float(max(w_native - 1, 1))
        uv_px[..., 1] *= float(max(h_native - 1, 1))
        vis_bool = 1.0 / (1.0 + np.exp(-vis_logit)) > 0.5
        conf_sigmoid = 1.0 / (1.0 + np.exp(-conf_logit))

        tgt_globals_arr = np.asarray(tgt_globals, dtype=np.int64)
        segments.append(
            CorrespondenceSet(
                src_frame_idx=np.full((num_pts * num_tgts,), src_global, dtype=np.int64),
                tgt_frame_idx=np.tile(tgt_globals_arr, num_pts),
                src_uv=np.repeat(src_points_native, num_tgts, axis=0),
                tgt_uv_d4rt=uv_px.reshape(num_pts * num_tgts, 2),
                visibility=vis_bool.reshape(-1),
                confidence=conf_sigmoid.reshape(-1),
            )
        )
    return CorrespondenceSet.concatenate(segments)


def _query_anchor_pairs(
    *,
    model: torch.nn.Module,
    video_tensor: torch.Tensor,
    aspect_ratio: torch.Tensor,
    native_size: tuple[int, int],
    anchor_pairs: list[tuple[int, int]],
    points_by_global_frame: dict[int, np.ndarray],
    clip_frames: int,
    query_chunk_size: int,
) -> CorrespondenceSet:
    """Each `(anchor, target)` pair gets its own `_make_anchor_clip_indices`-built clip (pinning
    both frames into one window even when they're far apart in the real sequence) and its own
    `encode_video` pass -- one forward pass per pair rather than per window, hence why these are
    kept sparse (`plan_anchor_pairs`'s `stride`)."""
    num_frames = int(video_tensor.shape[1])
    segments: list[CorrespondenceSet] = []
    for src_global, tgt_global in tqdm(anchor_pairs, desc="D4RT anchor pairs", unit="pair"):
        clip_indices = _make_anchor_clip_indices(
            num_frames=num_frames, clip_frames=clip_frames, target_idx=tgt_global, source_idx=src_global
        )
        assert clip_indices.shape[0] <= clip_frames
        global_to_local = {int(g): i for i, g in enumerate(clip_indices.tolist())}
        video_clip = video_tensor[:, clip_indices]
        segment = _query_pairs_in_clip(
            model=model,
            video_clip=video_clip,
            aspect_ratio=aspect_ratio,
            native_size=native_size,
            pairs=[(src_global, tgt_global)],
            global_to_local=global_to_local,
            points_by_global_frame=points_by_global_frame,
            query_chunk_size=query_chunk_size,
        )
        segments.append(segment)
    return CorrespondenceSet.concatenate(segments)


def build_correspondences(
    *,
    model: torch.nn.Module,
    video_native_rgb: np.ndarray,
    image_hw_model: tuple[int, int],
    points_by_frame: dict[int, np.ndarray],
    max_temporal_distance: int,
    query_chunk_size: int,
    anchor_stride: int | None = 10,
    anchor_frame_idx: int | None = None,
) -> CorrespondenceSet:
    """`video_native_rgb`: `[T, H, W, 3]` uint8 original-resolution frames -- native size is
    taken from this, but what's actually fed to the model is `video_model_rgb`, resized to
    `image_hw_model`. `points_by_frame`: `{frame_idx: [N, 2] native px}`, e.g. from
    `rink.query_points.select_query_points`.

    `anchor_stride`: spacing for the sparse long-range edges (module docstring); `None`
    disables them (short-range windows only). `anchor_frame_idx`: which frame the long-range
    edges pin to; defaults to the clip's midpoint, so the maximum hop distance from the anchor
    to any frame is bounded by `num_frames / 2` rather than up to `num_frames` (as a frame-0
    anchor would give).
    """
    clip_frames = _model_clip_frames(model)
    num_frames = int(video_native_rgb.shape[0])
    native_size = (int(video_native_rgb.shape[2]), int(video_native_rgb.shape[1]))

    video_model_rgb = _resize_video(video_native_rgb, image_hw=image_hw_model)
    device = next(model.parameters()).device
    aspect_value = np.asarray(
        [[float(video_model_rgb.shape[2]) / float(max(1, video_model_rgb.shape[1]))]],
        dtype=np.float32,
    )
    aspect_tensor = torch.from_numpy(aspect_value).to(device=device, dtype=torch.float32)
    video_tensor = (
        torch.from_numpy(video_model_rgb).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).unsqueeze(0) / 255.0
    )

    windows = _make_sliding_window_clip_ranges(num_frames, clip_frames)
    window_pairs = assign_pairs_to_windows(num_frames, windows, max_temporal_distance)

    segments: list[CorrespondenceSet] = []
    with torch.no_grad():
        for start, end in tqdm(windows, desc="D4RT correspondence windows", unit="window"):
            pairs = window_pairs[(start, end)]
            if not pairs:
                continue
            # t_src/t_tgt handed to the model below are always `global - start`, which by
            # construction of _make_sliding_window_clip_ranges is in [0, end-start) --
            # guarding this explicitly since out-of-range indices are *silently* clamped
            # (src/model/query_embedding.py:_clamp_t), never raise.
            assert end - start <= clip_frames
            video_clip = video_tensor[:, start:end]
            global_to_local = {g: g - start for g in range(start, end)}
            segment = _query_pairs_in_clip(
                model=model,
                video_clip=video_clip,
                aspect_ratio=aspect_tensor,
                native_size=native_size,
                pairs=pairs,
                global_to_local=global_to_local,
                points_by_global_frame=points_by_frame,
                query_chunk_size=query_chunk_size,
            )
            segments.append(segment)

        if anchor_stride is not None:
            anchor_idx = anchor_frame_idx if anchor_frame_idx is not None else num_frames // 2
            anchor_pairs = plan_anchor_pairs(num_frames, anchor_idx, anchor_stride)
            segments.append(
                _query_anchor_pairs(
                    model=model,
                    video_tensor=video_tensor,
                    aspect_ratio=aspect_tensor,
                    native_size=native_size,
                    anchor_pairs=anchor_pairs,
                    points_by_global_frame=points_by_frame,
                    clip_frames=clip_frames,
                    query_chunk_size=query_chunk_size,
                )
            )
    return CorrespondenceSet.concatenate(segments)
