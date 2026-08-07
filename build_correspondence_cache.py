#!/usr/bin/env python3
"""Build a D4RT `CorrespondenceSet` cache: query the D4RT model for inter-frame point
correspondences against a game's per-frame homography estimator output (Wang et al.'s
`HomographyDataset`), and save the raw result to an npz cache.

This is the D4RT-model-querying half of the rink-homography refinement pipeline -- the pure
numpy/scipy optimization that turns this cache into refined homographies (joint SL(3)
refinement) has no D4RT dependency and lives in the sibling `humanoid_gym` repo's
`humanoid_annotations.homography.video_refiner.refine`/its `refine-homography` CLI script. Run
this script once (needs the D4RT checkpoint + GPU); the cache it writes is then consumed
independently, without ever touching this script, the model, or a GPU again.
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
from infer_track_3d import _resize_video, _resolve_device, _unwrap_state_dict
from src.core import build_logger, load_checkpoint, load_yaml_config, seed_everything
from src.model import build_model
from vis.build_demo_from_video import _frame_sort_key, load_frames_dir
from vis.build_like_demo_for_worldtrack import _disable_encoder_pretrain

from rink.correspondences import build_correspondences
from rink.query_points import select_query_points


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a D4RT CorrespondenceSet cache for rink-homography refinement.")
    parser.add_argument("--homography-npz", required=True, help="Path to h_output_<game>.npz (Wang et al.'s estimator output).")
    parser.add_argument("--game", default=None, help="Game name HomographyDataset.load needs; defaults to the h_output_<game>.npz filename.")
    parser.add_argument("--frames-dir", required=True, help="Directory of the game's native-resolution frame images; must align 1:1 with the npz's frame_nums row order.")
    parser.add_argument("--config", required=True, help="D4RT model config yaml.")
    parser.add_argument("--ckpt-path", required=True, help="D4RT checkpoint path.")
    parser.add_argument("--output-cache", required=True, help="npz path to save the built CorrespondenceSet to.")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--query-selection", default="seg-thin", choices=("seg-thin", "seg-uniform", "plane-ransac"))
    parser.add_argument("--points-per-frame", type=int, default=300)
    parser.add_argument("--max-temporal-distance", type=int, default=5, help="k: short-range pairs |i-j|<=k are queried.")
    parser.add_argument("--anchor-stride", type=int, default=10, help="Spacing for sparse long-range loop-closure pairs back to a single anchor frame; <=0 disables them (short-range windows only -- NOT recommended, see rink/correspondences.py's module docstring for the drift this was added to fix).")
    parser.add_argument("--anchor-frame-idx", type=int, default=-1, help="Which frame index the long-range edges pin to; -1 (default) uses the clip's midpoint.")
    parser.add_argument("--query-chunk-size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _load_aligned_video(frames_dir: Path, dataset: HomographyDataset) -> np.ndarray:
    """Loads native-resolution frames and asserts their on-disk ordering matches
    `dataset.frame_nums` exactly -- every array downstream is indexed positionally against that
    row order, so a silent misalignment here would corrupt everything without ever raising."""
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
    logger = build_logger("build_correspondence_cache", output_cache.parent)
    logger.info("Loaded %s: %d frames, image_size=%s", homography_npz, len(dataset.frame_nums), dataset.image_size)

    rng = np.random.default_rng(args.seed)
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

    selection_kwargs: dict = {}
    if args.query_selection in ("seg-thin", "seg-uniform"):
        selection_kwargs["seg_pred"] = dataset.seg_pred
    else:
        selection_kwargs["model"] = model
        selection_kwargs["video_model_rgb"] = _resize_video(video_native_rgb, image_hw=image_hw_model)

    with torch.no_grad():
        points_by_frame = select_query_points(
            args.query_selection,
            native_size=dataset.image_size,
            num_points_per_frame=int(args.points_per_frame),
            rng=rng,
            query_chunk_size=int(args.query_chunk_size),
            **selection_kwargs,
        )
        anchor_stride = int(args.anchor_stride) if args.anchor_stride > 0 else None
        anchor_frame_idx = int(args.anchor_frame_idx) if args.anchor_frame_idx >= 0 else None
        logger.info(
            "Building D4RT correspondences (query-selection=%s, k=%d, anchor-stride=%s)...",
            args.query_selection, args.max_temporal_distance, anchor_stride,
        )
        correspondences = build_correspondences(
            model=model,
            video_native_rgb=video_native_rgb,
            image_hw_model=image_hw_model,
            points_by_frame=points_by_frame,
            max_temporal_distance=int(args.max_temporal_distance),
            query_chunk_size=int(args.query_chunk_size),
            anchor_stride=anchor_stride,
            anchor_frame_idx=anchor_frame_idx,
        )

    output_cache.parent.mkdir(parents=True, exist_ok=True)
    correspondences.save(output_cache)
    logger.info(
        "Saved %d correspondence rows to %s", int(correspondences.src_frame_idx.shape[0]), output_cache
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
