#!/usr/bin/env python3
"""Refine noisy per-frame rink homographies (Wang et al.'s estimator output) using D4RT's
inter-frame point correspondences as an independent consistency check. See `rink/__init__.py`
for the method overview and `rink/*.py` module docstrings for each step's rationale.

Two modes:
- `--diagnostic-only`: builds D4RT correspondences against the *input* homographies and prints
  the Phase-0 report (residual-vs-temporal-distance degradation curve, residual histogram,
  per-frame table) without refining anything. Run this first on a new clip/checkpoint to pick
  `--max-temporal-distance` and sanity-check that D4RT's residual actually tracks the input's
  known-bad frames before trusting the refinement.
- Full run: also runs the outlier gate, joint refinement, and prints the before/after
  validation report (thin-class seg IoU, corner jitter).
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

from infer_track_3d import _resize_video, _resolve_device, _unwrap_state_dict
from src.core import build_logger, load_checkpoint, load_yaml_config, seed_everything
from src.model import build_model
from vis.build_demo_from_video import _frame_sort_key, load_frames_dir
from vis.build_like_demo_for_worldtrack import _disable_encoder_pretrain

from rink.correspondences import CorrespondenceSet, build_correspondences
from rink.homography_io import HomographyInput, RefinedHomography, load_homography_input, native_to_estimation_space, write_homography_dataset_npz
from rink.metrics import corner_jitter, residual_histogram, residual_vs_temporal_distance, rewarp_seg_to_homography, thin_class_iou
from rink.query_points import select_query_points
from rink.refine import refine_homographies
from rink.residuals import aggregate_frame_residuals, outlier_gate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refine noisy rink homographies using D4RT correspondences.")
    parser.add_argument("--homography-npz", required=True, help="Path to h_output_<game>.npz (Wang et al.'s estimator output).")
    parser.add_argument("--frames-dir", required=True, help="Directory of the game's native-resolution frame images; must align 1:1 with the npz's frame_nums row order.")
    parser.add_argument("--config", required=True, help="D4RT model config yaml.")
    parser.add_argument("--ckpt-path", required=True, help="D4RT checkpoint path.")
    parser.add_argument("--output-npz", default=None, help="Where to write the refined RefinedHomography npz. Required unless --diagnostic-only.")
    parser.add_argument("--emit-homography-dataset", action="store_true", help="Also write a drop-in HomographyDataset-schema npz (copies seg_pred/seg_warped through -- ~550MB).")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--query-selection", default="seg-thin", choices=("seg-thin", "seg-uniform", "plane-ransac"))
    parser.add_argument("--points-per-frame", type=int, default=300)
    parser.add_argument("--min-confidence", type=float, default=0.5, help="sigmoid(confidence) threshold; this quantity has no fixed threshold anywhere in the base repo, so this is this pipeline's own choice.")
    parser.add_argument("--max-temporal-distance", type=int, default=5, help="k: short-range pairs |i-j|<=k are queried. Tune from --diagnostic-only's residual-vs-distance curve.")
    parser.add_argument("--anchor-stride", type=int, default=10, help="Spacing for sparse long-range loop-closure pairs back to a single anchor frame; <=0 disables them (short-range windows only -- NOT recommended, see rink/correspondences.py's module docstring for the drift this was added to fix).")
    parser.add_argument("--anchor-frame-idx", type=int, default=-1, help="Which frame index the long-range edges pin to; -1 (default) uses the clip's midpoint.")
    parser.add_argument("--query-chunk-size", type=int, default=1024)
    parser.add_argument("--outlier-mad-scale", type=float, default=3.0)
    parser.add_argument("--min-correspondences", type=int, default=20)
    parser.add_argument("--min-residual-floor-px", type=float, default=3.0)
    parser.add_argument("--huber-delta-px", type=float, default=3.0, help="Set from the measured D4RT correspondence noise (--diagnostic-only's histogram).")
    parser.add_argument("--lam", type=float, default=0.1, help="Prior weight. No ground truth to pick this automatically -- sweep it; see rink/refine.py's docstring.")
    parser.add_argument("--min-edge-correspondences", type=int, default=10)
    parser.add_argument("--ransac-seed-thresh-px", type=float, default=8.0)
    parser.add_argument("--max-nfev", type=int, default=200)
    parser.add_argument("--max-points-per-pair", type=int, default=40, help="Caps correspondence rows per (src,tgt) pair before LM fitting; set <=0 to use every row (much slower). See rink/refine.py.")
    parser.add_argument("--verbose", action="store_true", help="Pass verbose=2 to scipy.optimize.least_squares so iteration progress prints.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--correspondence-cache", default=None, help="npz path to load cached D4RT correspondences from if present, else save to after building.")
    parser.add_argument("--diagnostic-only", action="store_true", help="Run the Phase-0 diagnostic report and exit without refining.")
    return parser.parse_args()


def _load_aligned_video(frames_dir: Path, homography_input: HomographyInput) -> np.ndarray:
    """Loads native-resolution frames and asserts their on-disk ordering matches
    `homography_input.frame_nums` exactly -- every array downstream is indexed positionally
    against that row order, so a silent misalignment here would corrupt everything without
    ever raising."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    frame_paths = sorted((p for p in frames_dir.iterdir() if p.suffix.lower() in exts), key=_frame_sort_key)
    frame_nums_from_files = np.asarray([_frame_sort_key(p)[0] for p in frame_paths], dtype=np.int64)
    assert np.array_equal(frame_nums_from_files, homography_input.frame_nums), (
        f"Frame numbers found in {frames_dir} don't match {homography_input.game}'s homography "
        f"npz frame_nums row order -- refuse to proceed.\n  files: {frame_nums_from_files.tolist()}\n"
        f"  npz:   {homography_input.frame_nums.tolist()}"
    )
    video_native_rgb = load_frames_dir(frames_dir, max_frames=0)
    native_wh = (int(video_native_rgb.shape[2]), int(video_native_rgb.shape[1]))
    assert native_wh == homography_input.image_size, (
        f"Frame resolution {native_wh} doesn't match the npz's recorded image_size {homography_input.image_size}"
    )
    return video_native_rgb


def _print_diagnostic_report(
    *,
    homography_input: HomographyInput,
    correspondences: CorrespondenceSet,
    frame_residual: np.ndarray,
    n_correspondences: np.ndarray,
    rejected: np.ndarray,
) -> None:
    print("\n=== Phase 0 diagnostic ===")
    degradation = residual_vs_temporal_distance(homography_input.homography, correspondences)
    print("Residual (median px) vs |i-j| -- use this to pick --max-temporal-distance:")
    for distance in sorted(degradation):
        print(f"  k={distance}: {degradation[distance]:.2f} px")

    counts, edges = residual_histogram(homography_input.homography, correspondences)
    print("\nResidual histogram (px) -- bimodal implies a clean outlier gate exists:")
    for count, lo, hi in zip(counts, edges[:-1], edges[1:]):
        print(f"  [{lo:7.1f}, {hi:7.1f}): {count}")

    jitter = corner_jitter(homography_input.homography, homography_input.image_size)
    print("\nPer-frame table (frame_num, r_bar_px, n_corr, rejected, jitter[t]):")
    for idx in range(len(homography_input.frame_nums)):
        jitter_val = jitter[idx - 1] if 1 <= idx <= len(jitter) else float("nan")
        print(
            f"  {int(homography_input.frame_nums[idx]):5d}  r_bar={frame_residual[idx]:7.2f}  "
            f"n={int(n_correspondences[idx]):5d}  rejected={str(bool(rejected[idx])):5}  jitter={jitter_val:7.2f}"
        )


def _print_validation_report(*, homography_input: HomographyInput, refined: RefinedHomography) -> None:
    print("\n=== Validation (never seen by the optimizer) ===")
    seg_pred = homography_input.load_seg_pred()
    seg_warped_input = homography_input.load_seg_warped()
    canvas_size = (int(seg_pred.shape[2]), int(seg_pred.shape[1]))

    ious_before = np.full(len(homography_input.frame_nums), np.nan)
    ious_after = np.full(len(homography_input.frame_nums), np.nan)
    for idx in range(len(homography_input.frame_nums)):
        h_in_640 = native_to_estimation_space(homography_input.homography[idx], homography_input.image_size)
        h_out_640 = native_to_estimation_space(refined.homography_refined[idx], homography_input.image_size)
        ious_before[idx] = thin_class_iou(seg_pred[idx], seg_warped_input[idx])
        seg_warped_refined = rewarp_seg_to_homography(seg_warped_input[idx], h_in_640, h_out_640, canvas_size)
        ious_after[idx] = thin_class_iou(seg_pred[idx], seg_warped_refined)

    print(
        f"Thin-class seg IoU:   before median={np.nanmedian(ious_before):.3f} min={np.nanmin(ious_before):.3f}  |  "
        f"after median={np.nanmedian(ious_after):.3f} min={np.nanmin(ious_after):.3f}"
    )

    jitter_before = corner_jitter(homography_input.homography, homography_input.image_size)
    jitter_after = corner_jitter(refined.homography_refined, homography_input.image_size)
    print(
        f"Corner jitter (tmpl px): before median={np.median(jitter_before):.2f} p90={np.percentile(jitter_before, 90):.2f}  |  "
        f"after median={np.median(jitter_after):.2f} p90={np.percentile(jitter_after, 90):.2f}"
    )
    print(f"Rejected: {int(refined.rejected.sum())} / {len(refined.rejected)}   Unrecoverable: {int(refined.unrecoverable.sum())} / {len(refined.unrecoverable)}")


def main() -> int:
    args = parse_args()
    if not args.diagnostic_only and not args.output_npz:
        raise SystemExit("--output-npz is required unless --diagnostic-only is set")

    homography_input = load_homography_input(Path(args.homography_npz))
    num_frames = int(homography_input.homography.shape[0])
    log_dir = Path(args.output_npz).parent if args.output_npz else Path("tmp/rink_refine_diagnostic")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger("refine_rink_homography", log_dir)
    logger.info("Loaded %s: %d frames, image_size=%s", args.homography_npz, num_frames, homography_input.image_size)

    video_native_rgb = _load_aligned_video(Path(args.frames_dir), homography_input)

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

    rng = np.random.default_rng(args.seed)

    cache_path = Path(args.correspondence_cache) if args.correspondence_cache else None
    if cache_path is not None and cache_path.exists():
        logger.info("Loading cached correspondences from %s", cache_path)
        correspondences = CorrespondenceSet.load(cache_path)
    else:
        selection_kwargs: dict = {}
        if args.query_selection in ("seg-thin", "seg-uniform"):
            selection_kwargs["seg_pred"] = homography_input.load_seg_pred()
        else:
            selection_kwargs["model"] = model
            selection_kwargs["video_model_rgb"] = _resize_video(video_native_rgb, image_hw=image_hw_model)

        with torch.no_grad():
            points_by_frame = select_query_points(
                args.query_selection,
                native_size=homography_input.image_size,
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
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            correspondences.save(cache_path)
            logger.info("Cached correspondences to %s", cache_path)

    correspondences_filtered = correspondences.filtered(float(args.min_confidence))
    logger.info(
        "%d / %d correspondence rows survive visibility+confidence filtering",
        int(correspondences_filtered.src_frame_idx.shape[0]),
        int(correspondences.src_frame_idx.shape[0]),
    )

    frame_residual_input, n_correspondences_input = aggregate_frame_residuals(homography_input.homography, correspondences_filtered, num_frames)
    rejected = outlier_gate(
        frame_residual_input,
        n_correspondences_input,
        mad_scale=float(args.outlier_mad_scale),
        min_correspondences=int(args.min_correspondences),
        min_residual_floor_px=float(args.min_residual_floor_px),
    )

    if args.diagnostic_only:
        _print_diagnostic_report(
            homography_input=homography_input,
            correspondences=correspondences_filtered,
            frame_residual=frame_residual_input,
            n_correspondences=n_correspondences_input,
            rejected=rejected,
        )
        return 0

    logger.info("%d / %d frames rejected by the outlier gate", int(rejected.sum()), num_frames)
    result = refine_homographies(
        homography_input=homography_input.homography,
        correspondences=correspondences_filtered,
        native_size=homography_input.image_size,
        rejected=rejected,
        huber_delta_px=float(args.huber_delta_px),
        lam=float(args.lam),
        min_edge_correspondences=int(args.min_edge_correspondences),
        ransac_seed_thresh_px=float(args.ransac_seed_thresh_px),
        max_nfev=int(args.max_nfev),
        max_points_per_pair_for_fit=int(args.max_points_per_pair) if args.max_points_per_pair > 0 else None,
        rng=rng,
        verbose=2 if args.verbose else 0,
    )
    logger.info("%d / %d frames unrecoverable", int(result.unrecoverable.sum()), num_frames)

    refined = RefinedHomography(
        game=homography_input.game,
        image_size=homography_input.image_size,
        frame_nums=homography_input.frame_nums,
        homography_refined=result.homography_refined,
        homography_input=homography_input.homography,
        mean_residual_px=result.mean_residual_px,
        rejected=result.rejected,
        unrecoverable=result.unrecoverable,
        n_correspondences=result.n_correspondences,
        per_frame_confidence=result.per_frame_confidence,
    )
    output_path = Path(args.output_npz)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    refined.save(output_path)
    logger.info("Saved refined homographies to %s", output_path)

    if args.emit_homography_dataset:
        dataset_path = output_path.with_name(output_path.stem + "_dataset.npz")
        write_homography_dataset_npz(
            homography_native=refined.homography_refined,
            image_size=refined.image_size,
            frame_nums=refined.frame_nums,
            source_npz_path=Path(args.homography_npz),
            output_path=dataset_path,
        )
        logger.info("Saved drop-in HomographyDataset npz to %s", dataset_path)

    _print_validation_report(homography_input=homography_input, refined=refined)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
