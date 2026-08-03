#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

# Some shells export an LD_LIBRARY_PATH (e.g. from a nix profile) that shadows
# the system libasound and breaks the apt-installed ffmpeg used by cv2/imageio.
# Unsetting it here is local to this script's process only.
unset LD_LIBRARY_PATH || true

if [[ -z "${HOMOGRAPHY_NPZ:-}" || -z "${FRAMES_DIR:-}" ]]; then
  echo "Set HOMOGRAPHY_NPZ=/path/to/h_output_<game>.npz and FRAMES_DIR=/path/to/frames_dir." >&2
  exit 2
fi

EXP="${EXP:-checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG}"
CKPT_PATH="${CKPT_PATH:-$EXP/opend4rt.ckpt}"
OUTPUT_NPZ="${OUTPUT_NPZ:-tmp/rink_refine/refined_homography.npz}"
DEVICE="${DEVICE:-cuda}"
QUERY_SELECTION="${QUERY_SELECTION:-seg-thin}"
POINTS_PER_FRAME="${POINTS_PER_FRAME:-300}"
MIN_CONFIDENCE="${MIN_CONFIDENCE:-0.5}"
MAX_TEMPORAL_DISTANCE="${MAX_TEMPORAL_DISTANCE:-5}"
ANCHOR_STRIDE="${ANCHOR_STRIDE:-10}"
ANCHOR_FRAME_IDX="${ANCHOR_FRAME_IDX:--1}"
QUERY_CHUNK_SIZE="${QUERY_CHUNK_SIZE:-1024}"
OUTLIER_MAD_SCALE="${OUTLIER_MAD_SCALE:-3.0}"
MIN_CORRESPONDENCES="${MIN_CORRESPONDENCES:-20}"
MIN_RESIDUAL_FLOOR_PX="${MIN_RESIDUAL_FLOOR_PX:-3.0}"
HUBER_DELTA_PX="${HUBER_DELTA_PX:-3.0}"
LAM="${LAM:-0.1}"
MIN_EDGE_CORRESPONDENCES="${MIN_EDGE_CORRESPONDENCES:-10}"
RANSAC_SEED_THRESH_PX="${RANSAC_SEED_THRESH_PX:-8.0}"
MAX_NFEV="${MAX_NFEV:-200}"
MAX_POINTS_PER_PAIR="${MAX_POINTS_PER_PAIR:-40}"
SEED="${SEED:-0}"
CORRESPONDENCE_CACHE="${CORRESPONDENCE_CACHE:-}"

ARGS=(
  --homography-npz "$HOMOGRAPHY_NPZ"
  --frames-dir "$FRAMES_DIR"
  --config "$EXP/model.yaml"
  --ckpt-path "$CKPT_PATH"
  --output-npz "$OUTPUT_NPZ"
  --device "$DEVICE"
  --query-selection "$QUERY_SELECTION"
  --points-per-frame "$POINTS_PER_FRAME"
  --min-confidence "$MIN_CONFIDENCE"
  --max-temporal-distance "$MAX_TEMPORAL_DISTANCE"
  --anchor-stride "$ANCHOR_STRIDE"
  --anchor-frame-idx "$ANCHOR_FRAME_IDX"
  --query-chunk-size "$QUERY_CHUNK_SIZE"
  --outlier-mad-scale "$OUTLIER_MAD_SCALE"
  --min-correspondences "$MIN_CORRESPONDENCES"
  --min-residual-floor-px "$MIN_RESIDUAL_FLOOR_PX"
  --huber-delta-px "$HUBER_DELTA_PX"
  --lam "$LAM"
  --min-edge-correspondences "$MIN_EDGE_CORRESPONDENCES"
  --ransac-seed-thresh-px "$RANSAC_SEED_THRESH_PX"
  --max-nfev "$MAX_NFEV"
  --max-points-per-pair "$MAX_POINTS_PER_PAIR"
  --seed "$SEED"
)

if [[ -n "$CORRESPONDENCE_CACHE" ]]; then
  ARGS+=(--correspondence-cache "$CORRESPONDENCE_CACHE")
fi

if [[ "${EMIT_HOMOGRAPHY_DATASET:-0}" != "0" ]]; then
  ARGS+=(--emit-homography-dataset)
fi

if [[ "${DIAGNOSTIC_ONLY:-0}" != "0" ]]; then
  ARGS+=(--diagnostic-only)
fi

if [[ "${VERBOSE:-0}" != "0" ]]; then
  ARGS+=(--verbose)
fi

uv run python refine_rink_homography.py "${ARGS[@]}"
