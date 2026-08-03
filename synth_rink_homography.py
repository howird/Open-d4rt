#!/usr/bin/env python3
"""Synthesize rink homographies from a single global plane model fit to D4RT camera geometry --
an alternative to `refine_rink_homography.py`'s correspondence-based joint refinement. See
`rink/plane_synth.py`'s module docstring for why this is a *separate* pipeline: the
correspondence refiner can only enforce mutual consistency between frames (an 8-DOF-per-clip
gauge freedom it can never resolve on its own), so a block of frames that is smoothly wrong in
the same way passes through it unrefined. This pipeline instead explains the whole clip with 11
global parameters (the rink plane `v` and a template-alignment transform `B`) plus D4RT's own
per-frame camera pose, which has no such blind spot -- at the cost of being only as good as
D4RT's camera-geometry estimate, whereas the correspondence refiner never needs cameras at all.

Two modes, mirroring `refine_rink_homography.py`:
- `--diagnostic-only`: estimates D4RT camera geometry, prints the baseline/focal-length/residual
  report, and exits without fitting the RANSAC plane model. Run this first to sanity-check that
  D4RT's camera geometry is usable on this footage (steady focal length, non-degenerate
  parallax) before trusting the fit, and to pick `--tau-template-px`.
- Full run: also runs bootstrap -> RANSAC -> refit -> re-bootstrap -> replacement, and prints the
  before/after validation report (thin-class seg IoU, corner jitter -- neither ever seen by the
  optimizer).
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

from rink.cameras import FrameCameras, estimate_frame_cameras
from rink.correspondences import CorrespondenceSet
from rink.homography_io import (
    HomographyInput,
    SynthesizedHomography,
    load_homography_input,
    native_to_estimation_space,
    write_homography_dataset_npz,
)
from rink.metrics import corner_jitter, rewarp_seg_to_homography, thin_class_iou
from rink.plane_synth import DEFAULT_TEMPLATE_SIZE, PlaneSynthResult, synthesize_homographies
from rink.residuals import aggregate_frame_residuals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthesize rink homographies from a D4RT-camera-geometry plane fit.")
    parser.add_argument("--homography-npz", required=True, help="Path to h_output_<game>.npz (Wang et al.'s estimator output).")
    parser.add_argument("--frames-dir", required=True, help="Directory of the game's native-resolution frame images; must align 1:1 with the npz's frame_nums row order.")
    parser.add_argument("--config", required=True, help="D4RT model config yaml.")
    parser.add_argument("--ckpt-path", required=True, help="D4RT checkpoint path.")
    parser.add_argument("--output-npz", default=None, help="Where to write the SynthesizedHomography npz. Required unless --diagnostic-only.")
    parser.add_argument("--emit-homography-dataset", action="store_true", help="Also write a drop-in HomographyDataset-schema npz (copies seg_pred/seg_warped through -- ~550MB).")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    parser.add_argument("--camera-grid-size", type=int, default=32, help="Side length of the normalized uv query grid used to derive K_t/R_t/T_t; M = camera_grid_size^2 points.")
    parser.add_argument("--query-chunk-size", type=int, default=1024)
    parser.add_argument("--slide-window", action=argparse.BooleanOptionalAction, default=True, help="Sliding-window + sim3 stitching (cheap, ~clip_frames/2 encode_video calls). --no-slide-window uses anchor-clip mode instead: every pose is queried directly against --ref-frame-idx (no stitching, no scale ambiguity, but one encode_video per distinct clip -- more accurate on long pans, more expensive).")
    parser.add_argument("--ref-frame-idx", type=int, default=0, help="Local index (into this clip) of the D4RT reference camera R_t/T_t are expressed relative to.")
    parser.add_argument("--camera-cache", default=None, help="npz path to load cached FrameCameras from if present, else save to after estimating.")
    parser.add_argument("--tau-template-px", type=float, default=12.0, help="RANSAC inlier threshold, template px. Set from --diagnostic-only's residual histogram.")
    parser.add_argument("--huber-delta-px", type=float, default=6.0, help="Huber threshold for the plane-fit LM solves, template px.")
    parser.add_argument("--n-ransac-iter", type=int, default=200)
    parser.add_argument("--minimal-subset-size", type=int, default=3)
    parser.add_argument("--bootstrap-frames", type=int, default=8)
    parser.add_argument("--max-refit-iters", type=int, default=5)
    parser.add_argument("--fix-plane-normal", action="store_true", help="Pin v=0 (no plane tilt term), for near-fixed-position broadcast rigs where D4RT's baseline is too small to observe the plane -- see --diagnostic-only's baseline-norm report.")
    parser.add_argument("--grid-cols", type=int, default=9)
    parser.add_argument("--grid-rows", type=int, default=9)
    parser.add_argument("--max-nfev", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--correspondence-cache", default=None, help="Optional npz path to an existing rink/correspondences.py CorrespondenceSet cache -- if given, cross-checks homography_final's D4RT correspondence residual against homography_input's as an independent sanity signal (see the module docstring's method-vs-method note).")
    parser.add_argument("--diagnostic-only", action="store_true", help="Estimate D4RT camera geometry and print the report, then exit without fitting the plane.")
    return parser.parse_args()


def _load_aligned_video(frames_dir: Path, homography_input: HomographyInput) -> np.ndarray:
    """See `refine_rink_homography.py`'s function of the same name -- duplicated rather than
    imported since these two entrypoints are deliberately independent (see the module
    docstring)."""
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


def _print_camera_report(*, homography_input: HomographyInput, cameras: FrameCameras) -> None:
    num_frames = int(cameras.valid.shape[0])
    baseline_norm = np.linalg.norm(cameras.t_ref_to_cam, axis=1)
    focal = cameras.k[:, 0, 0]

    print("\n=== D4RT camera geometry ===")
    print(f"Valid: {int(cameras.valid.sum())} / {num_frames}")
    if cameras.valid.any():
        b_valid = baseline_norm[cameras.valid]
        f_valid = focal[cameras.valid]
        negligible = float(np.mean(b_valid < 1e-3))
        print(f"Baseline norm(T_t) (valid frames): median={np.median(b_valid):.4g} p10={np.percentile(b_valid, 10):.4g} p90={np.percentile(b_valid, 90):.4g}")
        print(f"  fraction with negligible parallax (<1e-3): {negligible:.2f} -- if high, consider --fix-plane-normal")
        print(f"Focal length (valid frames): median={np.median(f_valid):.1f} std={np.std(f_valid):.1f} -- should vary smoothly with broadcast zoom; a jumpy sequence flags the whole method")

    print("\nPer-frame table (frame_num, valid, baseline, focal):")
    for idx in range(num_frames):
        print(
            f"  {int(homography_input.frame_nums[idx]):5d}  valid={str(bool(cameras.valid[idx])):5}  "
            f"baseline={baseline_norm[idx]:9.4g}  focal={focal[idx]:9.1f}"
        )


def _print_bootstrap_residual_histogram(
    *, homography_input: HomographyInput, cameras: FrameCameras, grid: tuple[int, int], bootstrap_frames: int, seed: int
) -> None:
    """Fits a quick bootstrap-only plane (M4) to preview the residual distribution before
    committing to a full RANSAC run -- this is what `--tau-template-px` should be picked from."""
    result = synthesize_homographies(
        homography_input=homography_input.homography, cameras=cameras, native_size=homography_input.image_size,
        n_ransac_iter=0, bootstrap_frames=bootstrap_frames, max_refit_iters=0, grid=grid, rng=np.random.default_rng(seed),
    )
    residual = result.residual_px[np.isfinite(result.residual_px)]
    if residual.size == 0:
        print("\nBootstrap residual: no valid frames to score.")
        return
    print(f"\nBootstrap-only plane residual (template px, before RANSAC): median={np.median(residual):.2f} p90={np.percentile(residual, 90):.2f} max={np.max(residual):.2f}")
    counts, edges = np.histogram(residual, bins=20)
    for count, lo, hi in zip(counts, edges[:-1], edges[1:]):
        print(f"  [{lo:7.1f}, {hi:7.1f}): {count}")


def _print_validation_report(
    *, homography_input: HomographyInput, result: PlaneSynthResult, correspondence_cache: Path | None
) -> None:
    print("\n=== Validation (never seen by the optimizer) ===")
    seg_pred = homography_input.load_seg_pred()
    seg_warped_input = homography_input.load_seg_warped()
    canvas_size = (int(seg_pred.shape[2]), int(seg_pred.shape[1]))

    num_frames = len(homography_input.frame_nums)
    ious_before = np.full(num_frames, np.nan)
    ious_after = np.full(num_frames, np.nan)
    for idx in range(num_frames):
        h_in_640 = native_to_estimation_space(homography_input.homography[idx], homography_input.image_size)
        h_out_640 = native_to_estimation_space(result.homography_final[idx], homography_input.image_size)
        ious_before[idx] = thin_class_iou(seg_pred[idx], seg_warped_input[idx])
        seg_warped_final = rewarp_seg_to_homography(seg_warped_input[idx], h_in_640, h_out_640, canvas_size)
        ious_after[idx] = thin_class_iou(seg_pred[idx], seg_warped_final)

    print(
        f"Thin-class seg IoU:   before median={np.nanmedian(ious_before):.3f} min={np.nanmin(ious_before):.3f}  |  "
        f"after median={np.nanmedian(ious_after):.3f} min={np.nanmin(ious_after):.3f}"
    )

    jitter_before = corner_jitter(homography_input.homography, homography_input.image_size)
    jitter_after = corner_jitter(result.homography_final, homography_input.image_size)
    print(
        f"Corner jitter (tmpl px): before median={np.median(jitter_before):.2f} p90={np.percentile(jitter_before, 90):.2f}  |  "
        f"after median={np.median(jitter_after):.2f} p90={np.percentile(jitter_after, 90):.2f}"
    )
    print(f"Inliers: {int(result.inlier.sum())} / {num_frames}   Camera-invalid (passthrough): {int(result.camera_invalid.sum())} / {num_frames}")

    if correspondence_cache is not None and correspondence_cache.exists():
        correspondences = CorrespondenceSet.load(correspondence_cache)
        residual_before, _n = aggregate_frame_residuals(homography_input.homography, correspondences, num_frames)
        residual_after, _n = aggregate_frame_residuals(result.homography_final, correspondences, num_frames)
        finite = np.isfinite(residual_before) & np.isfinite(residual_after)
        print(
            f"D4RT correspondence residual (cross-check, frame px, never in this pipeline's objective): "
            f"before median={np.nanmedian(residual_before[finite]):.2f}  |  after median={np.nanmedian(residual_after[finite]):.2f}"
        )


def main() -> int:
    args = parse_args()
    if not args.diagnostic_only and not args.output_npz:
        raise SystemExit("--output-npz is required unless --diagnostic-only is set")

    homography_input = load_homography_input(Path(args.homography_npz))
    log_dir = Path(args.output_npz).parent if args.output_npz else Path("tmp/rink_synth_diagnostic")
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = build_logger("synth_rink_homography", log_dir)
    logger.info("Loaded %s: %d frames, image_size=%s", args.homography_npz, len(homography_input.frame_nums), homography_input.image_size)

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

    cache_path = Path(args.camera_cache) if args.camera_cache else None
    if cache_path is not None and cache_path.exists():
        logger.info("Loading cached camera geometry from %s", cache_path)
        cameras = FrameCameras.load(cache_path)
    else:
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
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cameras.save(cache_path)
            logger.info("Cached camera geometry to %s", cache_path)

    logger.info("%d / %d frames have valid D4RT camera geometry", int(cameras.valid.sum()), len(homography_input.frame_nums))

    if args.diagnostic_only:
        _print_camera_report(homography_input=homography_input, cameras=cameras)
        _print_bootstrap_residual_histogram(
            homography_input=homography_input, cameras=cameras, grid=(int(args.grid_cols), int(args.grid_rows)),
            bootstrap_frames=int(args.bootstrap_frames), seed=int(args.seed),
        )
        return 0

    result = synthesize_homographies(
        homography_input=homography_input.homography,
        cameras=cameras,
        native_size=homography_input.image_size,
        template_size=DEFAULT_TEMPLATE_SIZE,
        tau_template_px=float(args.tau_template_px),
        huber_delta_px=float(args.huber_delta_px),
        n_ransac_iter=int(args.n_ransac_iter),
        minimal_subset_size=int(args.minimal_subset_size),
        bootstrap_frames=int(args.bootstrap_frames),
        max_refit_iters=int(args.max_refit_iters),
        fix_plane_normal=bool(args.fix_plane_normal),
        grid=(int(args.grid_cols), int(args.grid_rows)),
        max_nfev=int(args.max_nfev),
        rng=rng,
    )
    logger.info(
        "%d / %d frames inlier, %d / %d camera-invalid (passthrough)",
        int(result.inlier.sum()), len(homography_input.frame_nums), int(result.camera_invalid.sum()), len(homography_input.frame_nums),
    )

    synthesized = SynthesizedHomography(
        game=homography_input.game,
        image_size=homography_input.image_size,
        frame_nums=homography_input.frame_nums,
        homography_final=result.homography_final,
        homography_synth=result.homography_synth,
        homography_input=homography_input.homography,
        residual_px=result.residual_px,
        inlier=result.inlier,
        camera_invalid=result.camera_invalid,
        plane_v=result.plane_v,
        transform_b=result.transform_b,
        k=cameras.k,
        r_ref_to_cam=cameras.r_ref_to_cam,
        t_ref_to_cam=cameras.t_ref_to_cam,
    )
    output_path = Path(args.output_npz)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    synthesized.save(output_path)
    logger.info("Saved synthesized homographies to %s", output_path)

    if args.emit_homography_dataset:
        dataset_path = output_path.with_name(output_path.stem + "_dataset.npz")
        write_homography_dataset_npz(
            homography_native=synthesized.homography_final,
            image_size=synthesized.image_size,
            frame_nums=synthesized.frame_nums,
            source_npz_path=Path(args.homography_npz),
            output_path=dataset_path,
        )
        logger.info("Saved drop-in HomographyDataset npz to %s", dataset_path)

    correspondence_cache = Path(args.correspondence_cache) if args.correspondence_cache else None
    _print_validation_report(homography_input=homography_input, result=result, correspondence_cache=correspondence_cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
