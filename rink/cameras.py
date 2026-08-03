"""Per-frame camera geometry `(K_t, R_t, T_t)` derived from D4RT, for `rink/plane_synth.py`'s
plane-fit homography synthesis.

D4RT has no camera head (`src/model/heads.py` only emits `xyz_3d, uv_2d, visibility,
displacement, normal, confidence`); every camera parameter here is *decoded* from `xyz_3d` at
two different `t_cam` values for the same query points, exactly like
`vis/build_like_demo.py:_predict_camera_branches` -- but with one deliberate change from that
function: queries are built with `t_src = t_tgt = t` (the target frame itself), not `t_src =
t_tgt = ref_frame_idx`. `_predict_camera_branches` sources every query from a single anchor
frame's pixels and relies on that content staying visible/trackable all the way to frame `t`,
which degrades over a long pan as the anchor's content leaves the view. Sourcing from frame
`t`'s own pixels instead means the model only ever has to associate a point *within* the frame
it's visible in, out to the reference camera -- symmetric, and D4RT's encoder already processes
the whole clip window jointly, so there is no direction in which that association is harder.

Convention (matches `docs/data_schema.md`, `src/losses/d4rt_loss.py:_project_pred_xyz_to_tgt_uv`):
camera coords right-handed, +x right, +y down, +z forward; `r_ref_to_cam[t], t_ref_to_cam[t]`
map a point in the reference camera's (frame `ref_frame_idx`) coordinate frame into frame `t`'s
camera frame -- i.e. `R_t, T_t` in the plane-synthesis method's own notation. Translation
carries D4RT's arbitrary per-window monocular scale; `t_ref_to_cam` is stitched to one
consistent (still arbitrary) scale across the whole clip when `slide_window=True` (see below),
and is otherwise exact per-frame with no cross-window scale ambiguity at all when
`slide_window=False`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from infer_track_3d import (
    _apply_sim3_to_xyz,
    _build_query_for_targets,
    _estimate_overlap_sim3,
    _make_anchor_clip_indices,
    _make_sliding_window_clip_ranges,
    _resize_video,
)
from src.eval.tasks import (
    _encode_model_memory,
    _estimate_intrinsics_params_from_predictions,
    _model_clip_frames,
    _run_model_for_queries,
    _umeyama_rigid,
)
from vis.build_like_demo import _apply_sim3_to_pose_seq, _enforce_shared_focal_intrinsics, _make_normalized_uv_grid

MIN_POSE_POINTS = 16
"""Minimum finite correspondences `_umeyama_rigid` is trusted with -- matches
`vis/build_like_demo.py:_estimate_relative_pose_from_queries`'s own bar."""

MIN_INTRINSICS_POINTS = 16
"""Minimum points with a well-conditioned (non-degenerate, finite) camera-space position
required before trusting `_estimate_intrinsics_params_from_predictions` -- that helper silently
falls back to `(width, height)` focal defaults when its internal `fx_vals`/`fy_vals` end up
empty, so this pipeline checks the precondition itself rather than trusting its return value."""


@dataclass
class FrameCameras:
    """Per-frame D4RT-derived camera geometry, in the reference frame's (`ref_frame_idx`)
    coordinate system. `k`: NATIVE px (whatever resolution `video_native_rgb` was), not the
    640-estimation-space or model-input resolution used elsewhere in this pipeline."""

    k: np.ndarray
    """[T, 3, 3] float64, native px. `fx == fy` and `cx, cy` = image center, per
    `_estimate_intrinsics_params_from_predictions`'s own assumptions."""
    r_ref_to_cam: np.ndarray
    """[T, 3, 3] float64. Identity for `t == ref_frame_idx`."""
    t_ref_to_cam: np.ndarray
    """[T, 3] float64, arbitrary shared scale. Zero for `t == ref_frame_idx`."""
    valid: np.ndarray
    """[T] bool -- both pose and intrinsics were recoverable (enough finite, well-conditioned
    query points) and, in `slide_window=True` mode, this frame's window was successfully
    stitched to the reference frame's window. `k`/`r_ref_to_cam`/`t_ref_to_cam` are
    identity/zero (not NaN) for invalid frames, matching the rest of this pipeline's
    unrecoverable-frame convention -- callers must check `valid`, not the values."""

    def save(self, path: Path) -> None:
        np.savez(path, k=self.k, r_ref_to_cam=self.r_ref_to_cam, t_ref_to_cam=self.t_ref_to_cam, valid=self.valid)

    @classmethod
    def load(cls, path: Path) -> "FrameCameras":
        with np.load(path) as data:
            return cls(k=data["k"], r_ref_to_cam=data["r_ref_to_cam"], t_ref_to_cam=data["t_ref_to_cam"], valid=data["valid"])


def _query_clip_geometry(
    *,
    model: torch.nn.Module,
    video_clip: torch.Tensor,
    aspect_tensor: torch.Tensor,
    memory: torch.Tensor | None,
    uv_grid_norm: np.ndarray,
    local_ref: int,
    local_targets: np.ndarray,
    query_chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One query batch for every frame in `local_targets` against a single, fixed `local_ref`:
    `(p_ref, p_own, conf_ref, conf_own)`, each `[L, M, 3]`/`[L, M]` (`L = len(local_targets)`,
    `M = uv_grid_norm.shape[0]`). `p_ref[l]`/`p_own[l]` are the `M` query points -- sourced from
    `local_targets[l]`'s own pixels (`t_src = t_tgt = local_targets[l]`), per the module
    docstring -- read out in `local_ref`'s camera frame and `local_targets[l]`'s own camera
    frame respectively.

    Rows are laid out in two contiguous blocks (all-ref-cam, then all-own-cam), each
    frame-major, rather than interleaved per frame -- purely a reshape convenience, doesn't
    affect the query semantics."""
    device = next(model.parameters()).device
    m = int(uv_grid_norm.shape[0])
    num_targets = int(local_targets.shape[0])

    uv_block = np.tile(uv_grid_norm.astype(np.float32), (num_targets, 1))  # [L*M, 2], frame-major
    t_src_tgt_block = np.repeat(local_targets.astype(np.int64), m)  # [L*M]

    u_v_all = np.concatenate([uv_block, uv_block], axis=0)  # [2*L*M, 2]
    t_src_tgt_all = np.concatenate([t_src_tgt_block, t_src_tgt_block], axis=0)  # [2*L*M]
    t_cam_all = np.concatenate(
        [np.full((num_targets * m,), int(local_ref), dtype=np.int64), t_src_tgt_block], axis=0
    )  # [2*L*M]: first block reads out in local_ref's camera, second in each frame's own

    query = _build_query_for_targets(u_v_all, t_src_tgt_all, t_src_tgt_all, t_cam=t_cam_all, device=device)
    pred = _run_model_for_queries(
        model=model, video_b=video_clip, aspect_b=aspect_tensor, query=query, chunk_size=max(1, int(query_chunk_size)), memory_b=memory
    )
    xyz = pred["xyz_3d"].numpy().astype(np.float64)
    conf = 1.0 / (1.0 + np.exp(-pred["confidence"].numpy().astype(np.float64)))

    split = num_targets * m
    p_ref = xyz[:split].reshape(num_targets, m, 3)
    p_own = xyz[split:].reshape(num_targets, m, 3)
    conf_ref = conf[:split].reshape(num_targets, m)
    conf_own = conf[split:].reshape(num_targets, m)
    return p_ref, p_own, conf_ref, conf_own


def _pose_and_k_from_geometry(
    p_ref_frame: np.ndarray, p_own_frame: np.ndarray, uv_grid_native: np.ndarray, native_hw: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool, bool]:
    """`p_ref_frame`, `p_own_frame`: `[M, 3]` for one frame. Returns
    `(r_ref_to_cam, t_ref_to_cam, k, pose_valid, intrinsics_valid)`; invalid outputs are
    identity/zero, matching `FrameCameras.valid`'s contract."""
    finite = np.isfinite(p_ref_frame).all(axis=1) & np.isfinite(p_own_frame).all(axis=1)
    pose_valid = int(finite.sum()) >= MIN_POSE_POINTS
    rot, trans = np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    if pose_valid:
        rigid = _umeyama_rigid(p_ref_frame[finite], p_own_frame[finite])
        if rigid is None:
            pose_valid = False
        else:
            rot, trans = rigid

    x, y, z = p_own_frame[:, 0], p_own_frame[:, 1], p_own_frame[:, 2]
    well_conditioned = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (np.abs(x) > 1e-6) & (np.abs(y) > 1e-6)
    intrinsics_valid = int(well_conditioned.sum()) >= MIN_INTRINSICS_POINTS
    k = np.eye(3, dtype=np.float64)
    if intrinsics_valid:
        intr = _estimate_intrinsics_params_from_predictions(
            pred_tracks=p_own_frame[None, ...], pred_uv_norm=uv_grid_native[None, ...], image_hw=native_hw
        )
        intr = _enforce_shared_focal_intrinsics(intr)
        k = np.array([[intr[0], 0.0, intr[2]], [0.0, intr[1], intr[3]], [0.0, 0.0, 1.0]], dtype=np.float64)

    return rot, trans, k, pose_valid, intrinsics_valid


def _pose_to_4x4(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = rot
    out[:3, 3] = trans
    return out


def _estimate_cameras_sliding_window(
    *,
    model: torch.nn.Module,
    video_tensor: torch.Tensor,
    aspect_tensor: torch.Tensor,
    uv_grid_norm: np.ndarray,
    native_hw: tuple[int, int],
    clip_frames: int,
    query_chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """`(k, t_c2ref0, valid, p_ref0)`. `t_c2ref0[t]`: camera-`t`-to-global-window-0-frame-0
    pose (`[T,4,4]`), stitched across windows via `_estimate_overlap_sim3` +
    `_apply_sim3_to_pose_seq`/`_apply_sim3_to_xyz` on the overlap frames between consecutive
    windows -- the same pattern `vis/build_like_demo.py:_predict_camera_branches`'s own
    sliding-window branch uses for its point cloud, applied here to poses too. `p_ref0` (`[T, M,
    3]`) is the ref-cam-frame query points in that same stitched global frame, kept only to
    drive the next window's overlap fit.

    Deliberately does **not** fall back to an identity sim3 when stitching fails (unlike
    `_predict_camera_branches`, which silently uses `scale=1, rot=I, trans=0` and keeps going --
    fine for a point-cloud visualization where a stitch failure is a visible glitch, not
    acceptable here since a silently-misplaced camera pose would corrupt every downstream
    frame's synthesized homography without any signal that it happened). A failed stitch leaves
    every frame in that window (and, transitively, everything chained after it) `valid=False`.
    """
    num_frames = int(video_tensor.shape[1])
    m = int(uv_grid_norm.shape[0])
    windows = _make_sliding_window_clip_ranges(num_frames, clip_frames)

    k_seq = np.tile(np.eye(3, dtype=np.float64)[None], (num_frames, 1, 1))
    t_c2ref0 = np.tile(np.eye(4, dtype=np.float64)[None], (num_frames, 1, 1))
    valid = np.zeros(num_frames, dtype=bool)
    p_ref0 = np.full((num_frames, m, 3), np.nan, dtype=np.float64)
    conf_ref0 = np.full((num_frames, m), np.nan, dtype=np.float64)

    with torch.no_grad():
        for window_idx, (start, end) in enumerate(windows):
            local_targets = np.arange(end - start, dtype=np.int64)
            assert local_targets.shape[0] <= clip_frames
            video_clip = video_tensor[:, start:end]
            memory = _encode_model_memory(model=model, video_b=video_clip, aspect_b=aspect_tensor)
            p_ref_local, p_own_local, conf_ref_local, _conf_own_local = _query_clip_geometry(
                model=model,
                video_clip=video_clip,
                aspect_tensor=aspect_tensor,
                memory=memory,
                uv_grid_norm=uv_grid_norm,
                local_ref=0,
                local_targets=local_targets,
                query_chunk_size=query_chunk_size,
            )

            local_pose_valid = np.zeros(local_targets.shape[0], dtype=bool)
            local_pose_4x4 = np.tile(np.eye(4, dtype=np.float64)[None], (local_targets.shape[0], 1, 1))
            for lt in range(local_targets.shape[0]):
                rot, trans, k_local, pose_valid, intr_valid = _pose_and_k_from_geometry(
                    p_ref_local[lt], p_own_local[lt], uv_grid_norm, native_hw
                )
                g = start + lt
                if intr_valid:
                    k_seq[g] = k_local
                if pose_valid:
                    local_pose_valid[lt] = True
                    local_pose_4x4[lt] = np.linalg.inv(_pose_to_4x4(rot, trans))  # camera_lt -> window-local ref (lt=0)

            if window_idx == 0:
                scale, rot_g, trans_g, stitch_ok = 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), True
            else:
                prev_start, prev_end = windows[window_idx - 1]
                overlap_start, overlap_end = max(start, prev_start), min(end, prev_end)
                stitch_ok = False
                scale, rot_g, trans_g = 1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
                if overlap_end > overlap_start:
                    overlap_global = np.arange(overlap_start, overlap_end, dtype=np.int64)
                    overlap_local = overlap_global - start
                    prev_qt3 = np.transpose(p_ref0[overlap_global], (1, 0, 2))
                    curr_qt3 = np.transpose(p_ref_local[overlap_local], (1, 0, 2))
                    prev_vis = np.isfinite(prev_qt3).all(axis=-1)
                    curr_vis = np.isfinite(curr_qt3).all(axis=-1)
                    prev_conf = np.transpose(conf_ref0[overlap_global], (1, 0))
                    curr_conf = np.transpose(conf_ref_local[overlap_local], (1, 0))
                    sim3 = _estimate_overlap_sim3(
                        prev_xyz_qt3=prev_qt3, curr_xyz_qt3=curr_qt3, prev_vis_qt=prev_vis, curr_vis_qt=curr_vis,
                        prev_conf_qt=prev_conf, curr_conf_qt=curr_conf,
                    )
                    if sim3 is not None:
                        scale, rot_g, trans_g = sim3
                        stitch_ok = True

            if not stitch_ok:
                continue  # this window's frames stay valid=False; already-stitched overlap frames from the previous window are left untouched

            p_ref_global_window = _apply_sim3_to_xyz(p_ref_local, scale, rot_g, trans_g)
            pose_global_window = _apply_sim3_to_pose_seq(local_pose_4x4, scale, rot_g, trans_g)
            for lt in range(local_targets.shape[0]):
                g = start + lt
                p_ref0[g] = p_ref_global_window[lt]
                conf_ref0[g] = conf_ref_local[lt]
                if local_pose_valid[lt]:
                    t_c2ref0[g] = pose_global_window[lt]
                    valid[g] = True

    return k_seq, t_c2ref0, valid, p_ref0


def _estimate_cameras_anchor_clip(
    *,
    model: torch.nn.Module,
    video_tensor: torch.Tensor,
    aspect_tensor: torch.Tensor,
    uv_grid_norm: np.ndarray,
    native_hw: tuple[int, int],
    clip_frames: int,
    query_chunk_size: int,
    ref_frame_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(k, t_c2ref, valid)` -- every frame's pose is directly relative to `ref_frame_idx`
    (`_make_anchor_clip_indices` pins both into one clip regardless of how far apart they are),
    so there is no cross-window stitching and no scale ambiguity at all, at the cost of one
    `encode_video` per distinct clip (grouped by identical `clip_indices` the way
    `vis/build_like_demo.py:_predict_camera_branches`'s own anchor-clip branch groups them)."""
    num_frames = int(video_tensor.shape[1])
    m = int(uv_grid_norm.shape[0])
    k_seq = np.tile(np.eye(3, dtype=np.float64)[None], (num_frames, 1, 1))
    t_c2ref = np.tile(np.eye(4, dtype=np.float64)[None], (num_frames, 1, 1))
    valid = np.zeros(num_frames, dtype=bool)
    valid[ref_frame_idx] = True

    clip_groups: dict[tuple[int, ...], list[int]] = {}
    for frame_idx in range(num_frames):
        clip_indices = _make_anchor_clip_indices(
            num_frames=num_frames, clip_frames=clip_frames, target_idx=frame_idx, source_idx=ref_frame_idx
        )
        clip_groups.setdefault(tuple(int(v) for v in clip_indices.tolist()), []).append(frame_idx)

    with torch.no_grad():
        for clip_key, global_frame_ids in clip_groups.items():
            clip_indices = np.asarray(clip_key, dtype=np.int64)
            assert clip_indices.shape[0] <= clip_frames
            local_ref = int(np.flatnonzero(clip_indices == ref_frame_idx)[0])
            local_targets = np.asarray(
                [int(np.flatnonzero(clip_indices == g)[0]) for g in global_frame_ids if g != ref_frame_idx], dtype=np.int64
            )
            if local_targets.shape[0] == 0:
                continue
            video_clip = video_tensor[:, clip_indices]
            memory = _encode_model_memory(model=model, video_b=video_clip, aspect_b=aspect_tensor)
            p_ref, p_own, _conf_ref, _conf_own = _query_clip_geometry(
                model=model, video_clip=video_clip, aspect_tensor=aspect_tensor, memory=memory,
                uv_grid_norm=uv_grid_norm, local_ref=local_ref, local_targets=local_targets, query_chunk_size=query_chunk_size,
            )
            target_globals = [g for g in global_frame_ids if g != ref_frame_idx]
            for lt in range(local_targets.shape[0]):
                rot, trans, k_local, pose_valid, intr_valid = _pose_and_k_from_geometry(
                    p_ref[lt], p_own[lt], uv_grid_norm, native_hw
                )
                g = target_globals[lt]
                if intr_valid:
                    k_seq[g] = k_local
                if pose_valid:
                    t_c2ref[g] = np.linalg.inv(_pose_to_4x4(rot, trans))
                    valid[g] = True

    return k_seq, t_c2ref, valid


def estimate_frame_cameras(
    *,
    model: torch.nn.Module,
    video_native_rgb: np.ndarray,
    image_hw_model: tuple[int, int],
    grid_size: int = 32,
    query_chunk_size: int = 1024,
    slide_window: bool = True,
    ref_frame_idx: int = 0,
) -> FrameCameras:
    """`video_native_rgb`: `[T, H, W, 3]` uint8, original resolution. See the module docstring
    for the `t_src = t_tgt = t` querying convention and `slide_window`'s tradeoff."""
    num_frames = int(video_native_rgb.shape[0])
    native_hw = (int(video_native_rgb.shape[1]), int(video_native_rgb.shape[2]))
    clip_frames = _model_clip_frames(model)
    if not (0 <= ref_frame_idx < num_frames):
        raise ValueError(f"ref_frame_idx={ref_frame_idx} out of range for {num_frames} frames")

    video_model_rgb = _resize_video(video_native_rgb, image_hw=image_hw_model)
    device = next(model.parameters()).device
    aspect_value = np.asarray([[float(video_model_rgb.shape[2]) / float(max(1, video_model_rgb.shape[1]))]], dtype=np.float32)
    aspect_tensor = torch.from_numpy(aspect_value).to(device=device, dtype=torch.float32)
    video_tensor = torch.from_numpy(video_model_rgb).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2).unsqueeze(0) / 255.0

    uv_grid_norm = _make_normalized_uv_grid(grid_size)

    if slide_window:
        k_seq, t_c2ref0, valid, _p_ref0 = _estimate_cameras_sliding_window(
            model=model, video_tensor=video_tensor, aspect_tensor=aspect_tensor, uv_grid_norm=uv_grid_norm,
            native_hw=native_hw, clip_frames=clip_frames, query_chunk_size=query_chunk_size,
        )
        if ref_frame_idx != 0:
            if not valid[ref_frame_idx]:
                raise RuntimeError(
                    f"ref_frame_idx={ref_frame_idx} has no valid stitched pose; pick a different reference frame "
                    "or use slide_window=False."
                )
            rebase = np.linalg.inv(t_c2ref0[ref_frame_idx])
            t_c2ref = np.einsum("ij,tjk->tik", rebase, t_c2ref0)
        else:
            t_c2ref = t_c2ref0
    else:
        k_seq, t_c2ref, valid = _estimate_cameras_anchor_clip(
            model=model, video_tensor=video_tensor, aspect_tensor=aspect_tensor, uv_grid_norm=uv_grid_norm,
            native_hw=native_hw, clip_frames=clip_frames, query_chunk_size=query_chunk_size, ref_frame_idx=ref_frame_idx,
        )

    r_ref_to_cam = np.tile(np.eye(3, dtype=np.float64)[None], (num_frames, 1, 1))
    t_ref_to_cam = np.zeros((num_frames, 3), dtype=np.float64)
    t_cam2ref_valid = t_c2ref[valid]
    if t_cam2ref_valid.shape[0] > 0:
        cam_from_ref = np.linalg.inv(t_cam2ref_valid)
        r_ref_to_cam[valid] = cam_from_ref[:, :3, :3]
        t_ref_to_cam[valid] = cam_from_ref[:, :3, 3]

    return FrameCameras(k=k_seq, r_ref_to_cam=r_ref_to_cam, t_ref_to_cam=t_ref_to_cam, valid=valid)
