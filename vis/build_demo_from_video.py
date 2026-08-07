#!/usr/bin/env python3
"""Build a vis_like_demo package from a plain video file or a directory of frames.

Unlike vis/build_like_demo_for_worldtrack.py, this script has no ground-truth
tracks/camera to align against: predictions are written at raw model scale,
and the "GT" fields of the demo package schema are simply omitted (the
Viser server at vis/serve_demo_viser.py falls back gracefully when they are
absent).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
import sys

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from infer_track_3d import _load_video_rgb, _resize_video, _resolve_device, _unwrap_state_dict
from src.core import build_logger, load_checkpoint, load_yaml_config, seed_everything
from src.model import build_model
from vis.build_like_demo import (
    _build_uv_grid,
    _export_demo_data,
    _export_video_from_frames,
    _jsonable_float_array,
    _predict_camera_branches,
)
from vis.build_like_demo_for_worldtrack import _disable_encoder_pretrain, export_predicted_depth_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a vis_like_demo package from a video or a frames directory.")
    parser.add_argument("--config", required=True, help="Model config yaml.")
    parser.add_argument("--ckpt-path", required=True, help="Checkpoint path.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video-path", help="Path to a video file (mp4/mov/...).")
    source.add_argument("--frames-dir", help="Directory of numbered frame images (jpg/png).")
    parser.add_argument("--output-dir", required=True, help="Output package directory.")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--num-frames", type=int, default=0, help="Max frames to load. <=0 keeps all.")
    parser.add_argument("--fps", type=float, default=30.0, help="Playback fps for the exported video/package.")
    parser.add_argument("--point-query-chunk-size", type=int, default=512)
    parser.add_argument("--query-chunk-size", type=int, default=1024)
    parser.add_argument("--camera-grid-size", type=int, default=16)
    parser.add_argument("--camera-query-chunk-size", type=int, default=1024)
    parser.add_argument("--point-grid-cols", type=int, default=64)
    parser.add_argument("--point-grid-rows", type=int, default=64)
    parser.add_argument("--point-max-points", type=int, default=4096)
    parser.add_argument("--track-max-points", type=int, default=256, help="Max auto-selected motion tracks stored in viewer package.")
    parser.add_argument("--track-min-visible-frames", type=int, default=6)
    parser.add_argument("--export-depth-video", action="store_true", default=True)
    parser.add_argument("--no-export-depth-video", action="store_false", dest="export_depth_video")
    parser.add_argument("--suppress-depth-boundary-tracks", action="store_true", default=True)
    parser.add_argument("--no-suppress-depth-boundary-tracks", action="store_false", dest="suppress_depth_boundary_tracks")
    parser.add_argument("--depth-boundary-rel-thresh", type=float, default=0.12)
    parser.add_argument("--depth-boundary-abs-thresh", type=float, default=0.20)
    parser.add_argument("--depth-boundary-dilate", type=int, default=1)
    parser.add_argument(
        "--umeyama-slide-window",
        "--umeyama_slide_window",
        action="store_true",
        dest="umeyama_slide_window",
        help="Use paper-style overlapped sliding windows with Umeyama Sim(3) stitching for long sequences.",
    )
    parser.add_argument(
        "--umeyama-slide-window-dense",
        "--umeyama_slide_window_dense",
        action="store_true",
        dest="umeyama_slide_window_dense",
        help="Use dense high-confidence overlap point clouds to estimate chunk Sim(3) stitching.",
    )
    return parser.parse_args()


_FRAME_NUM_RE = re.compile(r"(\d+)(?=\.\w+$)")


def _frame_sort_key(path: Path) -> tuple[int, str]:
    match = _FRAME_NUM_RE.search(path.name)
    return (int(match.group(1)) if match else 0, path.name)


def load_frame_paths_resized(
    paths: list[Path], image_hw_model: tuple[int, int], expected_native_wh: tuple[int, int] | None = None
) -> np.ndarray:
    """Reads and resizes each frame to `image_hw_model` one at a time, never holding more than
    one native-resolution frame in memory -- for callers where native pixel data is only ever
    needed transiently to produce the resized model input (see rink/correspondences.py,
    rink/cameras.py: neither touches native pixels again after this resize), so materializing
    the full native-resolution video first (tens of GB for a long game) is pure waste. Peak
    memory here is ~one model-resolution video, independent of native resolution or game length.
    """
    if not paths:
        raise RuntimeError("No frame paths given to load_frame_paths_resized")
    h_model, w_model = image_hw_model
    frames = np.empty((len(paths), h_model, w_model, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"Failed to decode frame: {path}")
        if expected_native_wh is not None:
            native_wh = (int(image_bgr.shape[1]), int(image_bgr.shape[0]))
            assert native_wh == expected_native_wh, (
                f"{path} has resolution {native_wh}, expected {expected_native_wh}"
            )
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        interp = cv2.INTER_AREA if image_rgb.shape[0] >= h_model else cv2.INTER_LINEAR
        frames[i] = cv2.resize(image_rgb, (w_model, h_model), interpolation=interp)
    return frames


def load_frames_dir(frames_dir: Path, max_frames: int, frame_periodicity: int = 1) -> np.ndarray:
    """`frame_periodicity`: only load frames where frame_num % frame_periodicity == 0 (1 = every
    frame), matching HomographyDataset's frame_periodicity convention (see
    estimate_homography.py). Loaded directly into a preallocated array (rather than a Python
    list + np.stack) so peak memory is ~one video's array, not two -- large native-resolution
    games are already tens of GB at low periodicity."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths = sorted((p for p in frames_dir.iterdir() if p.suffix.lower() in exts), key=_frame_sort_key)
    if frame_periodicity > 1:
        paths = [p for p in paths if _frame_sort_key(p)[0] % frame_periodicity == 0]
    if max_frames > 0:
        paths = paths[: int(max_frames)]
    if not paths:
        raise RuntimeError(f"No frame images found in: {frames_dir}")
    frames: np.ndarray | None = None
    for i, path in enumerate(paths):
        image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"Failed to decode frame: {path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if frames is None:
            frames = np.empty((len(paths), *image_rgb.shape), dtype=image_rgb.dtype)
        frames[i] = image_rgb
    assert frames is not None
    return frames


def build_video_demo_package(
    *,
    model: torch.nn.Module,
    cfg: Any,
    video_rgb: np.ndarray,
    source_desc: dict[str, str],
    output_dir: Path,
    fps: float,
    point_query_chunk_size: int,
    track_query_chunk_size: int,
    camera_grid_size: int,
    camera_query_chunk_size: int,
    point_grid_cols: int,
    point_grid_rows: int,
    point_max_points: int,
    track_max_points: int,
    track_min_visible_frames: int,
    export_depth_video: bool,
    suppress_depth_boundary_tracks: bool,
    depth_boundary_rel_thresh: float,
    depth_boundary_abs_thresh: float,
    depth_boundary_dilate: int,
    umeyama_slide_window: bool = False,
    umeyama_slide_window_dense: bool = False,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    assets_dir = output_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger("build_demo_from_video", output_dir)

    image_size = cfg.get_path("model.input.image_size", [int(video_rgb.shape[1]), int(video_rgb.shape[2])])
    video_model_rgb = _resize_video(video_rgb, image_hw=(int(image_size[0]), int(image_size[1])))

    predicted_camera_data = _predict_camera_branches(
        model=model,
        video_model_rgb=video_model_rgb,
        image_hw=(int(video_rgb.shape[1]), int(video_rgb.shape[2])),
        camera_grid_size=int(camera_grid_size),
        camera_query_chunk_size=int(camera_query_chunk_size),
        predict_intrinsics=True,
        predict_extrinsics=True,
        umeyama_slide_window=bool(umeyama_slide_window),
        umeyama_slide_window_dense=bool(umeyama_slide_window_dense),
    )

    point_query_uv_px = _build_uv_grid(
        width=int(video_rgb.shape[2]),
        height=int(video_rgb.shape[1]),
        cols=int(point_grid_cols),
        rows=int(point_grid_rows),
        max_points=int(point_max_points),
    )

    package = _export_demo_data(
        model=model,
        video_rgb=video_rgb,
        video_model_rgb=video_model_rgb,
        point_query_uv_px=point_query_uv_px,
        point_query_chunk_size=int(point_query_chunk_size),
        track_query_chunk_size=int(track_query_chunk_size),
        track_selection="motion",
        track_max_points=int(track_max_points),
        track_min_visible_frames=int(track_min_visible_frames),
        camera_data=None,
        predicted_camera_data=predicted_camera_data,
        point_dynamic_mask_thw=None,
        suppress_depth_boundary_tracks=bool(suppress_depth_boundary_tracks),
        depth_boundary_rel_thresh=float(depth_boundary_rel_thresh),
        depth_boundary_abs_thresh=float(depth_boundary_abs_thresh),
        depth_boundary_dilate=int(depth_boundary_dilate),
        umeyama_slide_window=bool(umeyama_slide_window),
        umeyama_slide_window_dense=bool(umeyama_slide_window_dense),
    )

    depth_manifest = None
    if bool(export_depth_video) and predicted_camera_data is not None:
        depth_manifest = export_predicted_depth_video(
            package=package,
            camera_data=predicted_camera_data,
            output_dir=assets_dir,
            grid_rows=int(point_grid_rows),
            grid_cols=int(point_grid_cols),
        )

    meta = {
        "fps": float(fps if fps > 0.0 else 30.0),
        "numFrames": int(package["num_frames"]),
        "videoWidth": int(package["video_width"]),
        "videoHeight": int(package["video_height"]),
        "crop": {"top": 0, "bottom": int(package["video_height"])},
        "clipFrames": int(package["clip_frames"]),
        "umeyamaSlideWindow": bool(umeyama_slide_window),
        "umeyamaSlideWindowDense": bool(umeyama_slide_window_dense),
        "trackStitchDiagnostics": package.get("track_stitch_diagnostics", {}),
        "trackCount": int(package["track_query_uv_px"].shape[0]),
        "trackCountPred": int(package["track_query_uv_px"].shape[0]),
        "pointCountPerFrame": int(package["point_query_uv_px"].shape[0]),
        "bounds": {
            "min": _jsonable_float_array(package["bounds_min"]),
            "max": _jsonable_float_array(package["bounds_max"]),
            "center": _jsonable_float_array(package["bounds_center"]),
            "radius": float(package["bounds_radius"][0]),
        },
        "ref0K": _jsonable_float_array(package["ref0_K"], ndigits=5),
        "camera": None,
        "cameraPred": None if package["pred_camera_K_seq"] is None else {
            "K": _jsonable_float_array(package["pred_camera_K_seq"], ndigits=5),
            "TRef0Cam": _jsonable_float_array(package["pred_camera_T_ref0_cam"], ndigits=6),
            "validIntrinsics": package["pred_camera_valid_intrinsics"].astype(np.int32).tolist(),
            "validExtrinsics": package["pred_camera_valid_extrinsics"].astype(np.int32).tolist(),
            "source": "d4rt_queries",
        },
        "depthPred": None if depth_manifest is None else {
            "video": f"assets/{depth_manifest['video']}",
            "poster": f"assets/{depth_manifest['poster']}",
            "raw": depth_manifest["raw"],
            "vmin": float(depth_manifest["vmin"]),
            "vmax": float(depth_manifest["vmax"]),
            "source": "d4rt_dense_point_queries",
        },
        "source": source_desc,
    }

    data_json = {
        "meta": meta,
        "tracks": {
            "queryUvPx": _jsonable_float_array(package["track_query_uv_px"], ndigits=3),
            "queryTSrc": package["track_query_t_src"].astype(np.int32).tolist(),
            "xyzRef0": _jsonable_float_array(package["track_xyz_ref0"], ndigits=5),
            "uvPx": _jsonable_float_array(package["track_uv_px"], ndigits=3),
            "visibility": package["track_visibility"].astype(np.int32).tolist(),
            "confidence": _jsonable_float_array(package["track_confidence"], ndigits=4),
        },
        "points": {
            "queryUvPx": _jsonable_float_array(package["point_query_uv_px"], ndigits=3),
            "xyzRef0": _jsonable_float_array(package["point_xyz_ref0"], ndigits=5),
            "visibility": package["point_visibility"].astype(np.int32).tolist(),
            "rgb": package["point_rgb"].astype(np.int32).tolist(),
            "uvPx": _jsonable_float_array(package["point_uv_px"], ndigits=3),
            "confidence": _jsonable_float_array(package["point_confidence"], ndigits=4),
            "motionScore": _jsonable_float_array(package["point_motion_score"], ndigits=5),
            "isDynamic": package["point_is_dynamic"].astype(np.int32).tolist(),
        },
        "pointsRaw": {
            "xyzRef0": _jsonable_float_array(package["point_xyz_ref0"], ndigits=5),
        },
    }

    (assets_dir / "demo_data.json").write_text(json.dumps(data_json, ensure_ascii=False), encoding="utf-8")
    video_copy_name, poster_name = _export_video_from_frames(
        video_rgb=video_rgb,
        fps=float(fps if fps > 0.0 else 30.0),
        dst_video=assets_dir / "input_video.mp4",
    )

    manifest = {
        "source": source_desc,
        "video_copy": f"assets/{video_copy_name}",
        "video_poster": f"assets/{poster_name}",
        "data_json": "assets/demo_data.json",
        "viewer": "viser",
    }
    if depth_manifest is not None:
        manifest["depth_pred_video"] = f"assets/{depth_manifest['video']}"
        manifest["depth_pred_poster"] = f"assets/{depth_manifest['poster']}"
        manifest["depth_pred_raw"] = depth_manifest["raw"]
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    logger.info("Saved video demo package to %s", output_dir)
    return {"package": package, "manifest": manifest}


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_yaml_config(args.config)
    _disable_encoder_pretrain(cfg)
    seed_everything(int(cfg.get_path("experiment.seed", 42)), deterministic=True)
    device = _resolve_device(args.device)

    ckpt_path = Path(args.ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)

    if args.frames_dir:
        frames_dir = Path(args.frames_dir)
        if not frames_dir.is_dir():
            raise FileNotFoundError(frames_dir)
        video_rgb = load_frames_dir(frames_dir, max_frames=int(args.num_frames))
        source_desc = {"framesDir": str(frames_dir)}
    else:
        video_path = Path(args.video_path)
        if not video_path.exists():
            raise FileNotFoundError(video_path)
        video_rgb, _detected_fps = _load_video_rgb(video_path, max_frames=int(args.num_frames))
        source_desc = {"videoPath": str(video_path)}

    model = build_model(cfg["model"]).eval().to(device)
    payload = load_checkpoint(ckpt_path, map_location="cpu")
    state_dict = _unwrap_state_dict(payload)
    if not state_dict:
        raise RuntimeError(f"No model weights found in checkpoint: {ckpt_path}")
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    build_video_demo_package(
        model=model,
        cfg=cfg,
        video_rgb=video_rgb,
        source_desc=source_desc,
        output_dir=output_dir,
        fps=float(args.fps),
        point_query_chunk_size=int(args.point_query_chunk_size),
        track_query_chunk_size=int(args.query_chunk_size),
        camera_grid_size=int(args.camera_grid_size),
        camera_query_chunk_size=int(args.camera_query_chunk_size),
        point_grid_cols=int(args.point_grid_cols),
        point_grid_rows=int(args.point_grid_rows),
        point_max_points=int(args.point_max_points),
        track_max_points=int(args.track_max_points),
        track_min_visible_frames=int(args.track_min_visible_frames),
        export_depth_video=bool(args.export_depth_video),
        suppress_depth_boundary_tracks=bool(args.suppress_depth_boundary_tracks),
        depth_boundary_rel_thresh=float(args.depth_boundary_rel_thresh),
        depth_boundary_abs_thresh=float(args.depth_boundary_abs_thresh),
        depth_boundary_dilate=int(args.depth_boundary_dilate),
        umeyama_slide_window=bool(args.umeyama_slide_window),
        umeyama_slide_window_dense=bool(args.umeyama_slide_window_dense),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
