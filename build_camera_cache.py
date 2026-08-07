#!/usr/bin/env python3
"""Build a D4RT `FrameCameras` cache: derive per-frame camera geometry `(K_t, R_t, T_t)` from
D4RT against a game's per-frame homography estimator output (Wang et al.'s
`HomographyDataset`, used only to check frame alignment), and save the raw result to an npz
cache.

This is the D4RT-model-querying half of the rink-homography plane-synthesis pipeline -- the
pure numpy/scipy optimization that turns this cache into synthesized homographies (global
rink-plane fit) has no D4RT dependency and lives in the sibling `humanoid_gym` repo's
`humanoid_annotations.homography.video_refiner.plane_synth`/its `synthesize-homography` CLI
script. Run this script once (needs the D4RT checkpoint + GPU); the cache it writes is then
consumed independently, without ever touching this script, the model, or a GPU again.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from humanoid_annotations.homography import HomographyDataset
from infer_track_3d import _resolve_device, _unwrap_state_dict
from src.core import build_logger, load_checkpoint, load_yaml_config, seed_everything
from src.model import build_model
from vis.build_demo_from_video import _frame_sort_key, load_frames_dir
from vis.build_like_demo_for_worldtrack import _disable_encoder_pretrain

from rink.cameras import estimate_frame_cameras


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a D4RT FrameCameras cache for rink-homography plane synthesis.")
    parser.add_argument("--homography-npz", required=True, help="Path to h_output_<game>.npz (Wang et al.'s estimator output) -- used only to check frame alignment; camera estimation itself needs no homography input.")
    parser.add_argument("--game", default=None, help="Game name HomographyDataset.load needs; defaults to the h_output_<game>.npz filename.")
    parser.add_argument("--frames-dir", required=True, help="Directory of the game's native-resolution frame images; must align 1:1 with the npz's frame_nums row order.")
    parser.add_argument("--config", required=True, help="D4RT model config yaml.")
    parser.add_argument("--ckpt-path", required=True, help="D4RT checkpoint path.")
    parser.add_argument("--output-cache", required=True, help="npz path to save the estimated FrameCameras to.")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--camera-grid-size", type=int, default=32, help="Side length of the normalized uv query grid used to derive K_t/R_t/T_t; M = camera_grid_size^2 points.")
    parser.add_argument("--query-chunk-size", type=int, default=1024)
    parser.add_argument("--slide-window", action=argparse.BooleanOptionalAction, default=True, help="Sliding-window + sim3 stitching (cheap, ~clip_frames/2 encode_video calls). --no-slide-window uses anchor-clip mode instead: every pose is queried directly against --ref-frame-idx (no stitching, no scale ambiguity, but one encode_video per distinct clip -- more accurate on long pans, more expensive).")
    parser.add_argument("--ref-frame-idx", type=int, default=0, help="Local index (into this clip) of the D4RT reference camera R_t/T_t are expressed relative to.")
    return parser.parse_args()


def _load_aligned_video(frames_dir: Path, dataset: HomographyDataset) -> np.ndarray:
    """See `build_correspondence_cache.py`'s function of the same name -- duplicated rather
    than imported since these two entrypoints are deliberately independent."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    frame_paths = sorted((p for p in frames_dir.iterdir() if p.suffix.lower() in exts), key=_frame_sort_key)
    frame_nums_from_files = np.asarray([_frame_sort_key(p)[0] for p in frame_paths], dtype=np.int64)
    assert np.array_equal(frame_nums_from_files, dataset.frame_nums), (
        f"Frame numbers found in {frames_dir} don't match {dataset.game}'s homography "
        f"npz frame_nums row order -- refuse to proceed.\n  files: {frame_nums_from_files.tolist()}\n"
        f"  npz:   {dataset.frame_nums.tolist()}"
    )
    video_native_rgb = load_frames_dir(frames_dir, max_frames=0)
    native_wh = (int(video_native_rgb.shape[2]), int(video_native_rgb.shape[1]))
    assert native_wh == dataset.image_size, (
        f"Frame resolution {native_wh} doesn't match the npz's recorded image_size {dataset.image_size}"
    )
    return video_native_rgb


def main() -> int:
    args = parse_args()
    homography_npz = Path(args.homography_npz)
    game = args.game if args.game is not None else homography_npz.stem.removeprefix("h_output_")
    dataset = HomographyDataset.load(homography_npz, game)

    output_cache = Path(args.output_cache)
    logger = build_logger("build_camera_cache", output_cache.parent)
    logger.info("Loaded %s: %d frames, image_size=%s", homography_npz, len(dataset.frame_nums), dataset.image_size)

    video_native_rgb = _load_aligned_video(Path(args.frames_dir), dataset)

    device = _resolve_device(args.device)
    cfg = load_yaml_config(args.config)
    _disable_encoder_pretrain(cfg)
    seed_everything(int(cfg.get_path("experiment.seed", 42)), deterministic=True)

    model = build_model(cfg["model"]).eval().to(device)
    ckpt_path = Path(args.ckpt_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(ckpt_path)
    payload = load_checkpoint(ckpt_path, map_location="cpu")
    state_dict = _unwrap_state_dict(payload)
    if not state_dict:
        raise RuntimeError(f"No model weights found in checkpoint: {ckpt_path}")
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    image_size_model = cfg.get_path("model.input.image_size", [256, 256])
    image_hw_model = (int(image_size_model[0]), int(image_size_model[1]))

    with torch.no_grad():
        logger.info(
            "Estimating D4RT camera geometry (grid=%dx%d, slide_window=%s, ref_frame_idx=%d)...",
            args.camera_grid_size, args.camera_grid_size, args.slide_window, args.ref_frame_idx,
        )
        cameras = estimate_frame_cameras(
            model=model, video_native_rgb=video_native_rgb, image_hw_model=image_hw_model,
            grid_size=int(args.camera_grid_size), query_chunk_size=int(args.query_chunk_size),
            slide_window=bool(args.slide_window), ref_frame_idx=int(args.ref_frame_idx),
        )

    output_cache.parent.mkdir(parents=True, exist_ok=True)
    cameras.save(output_cache)
    logger.info(
        "Saved camera geometry for %d frames (%d valid) to %s",
        len(dataset.frame_nums), int(cameras.valid.sum()), output_cache,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
