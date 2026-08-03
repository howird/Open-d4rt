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
OUTPUT_NPZ="${OUTPUT_NPZ:-tmp/rink_synth/synthesized_homography.npz}"
DEVICE="${DEVICE:-cuda}"
CAMERA_GRID_SIZE="${CAMERA_GRID_SIZE:-32}"
QUERY_CHUNK_SIZE="${QUERY_CHUNK_SIZE:-1024}"
REF_FRAME_IDX="${REF_FRAME_IDX:-0}"
TAU_TEMPLATE_PX="${TAU_TEMPLATE_PX:-12.0}"
HUBER_DELTA_PX="${HUBER_DELTA_PX:-6.0}"
N_RANSAC_ITER="${N_RANSAC_ITER:-200}"
MINIMAL_SUBSET_SIZE="${MINIMAL_SUBSET_SIZE:-3}"
BOOTSTRAP_FRAMES="${BOOTSTRAP_FRAMES:-8}"
MAX_REFIT_ITERS="${MAX_REFIT_ITERS:-5}"
GRID_COLS="${GRID_COLS:-9}"
GRID_ROWS="${GRID_ROWS:-9}"
MAX_NFEV="${MAX_NFEV:-200}"
SEED="${SEED:-0}"
CAMERA_CACHE="${CAMERA_CACHE:-}"
CORRESPONDENCE_CACHE="${CORRESPONDENCE_CACHE:-}"

ARGS=(
  --homography-npz "$HOMOGRAPHY_NPZ"
  --frames-dir "$FRAMES_DIR"
  --config "$EXP/model.yaml"
  --ckpt-path "$CKPT_PATH"
  --output-npz "$OUTPUT_NPZ"
  --device "$DEVICE"
  --camera-grid-size "$CAMERA_GRID_SIZE"
  --query-chunk-size "$QUERY_CHUNK_SIZE"
  --ref-frame-idx "$REF_FRAME_IDX"
  --tau-template-px "$TAU_TEMPLATE_PX"
  --huber-delta-px "$HUBER_DELTA_PX"
  --n-ransac-iter "$N_RANSAC_ITER"
  --minimal-subset-size "$MINIMAL_SUBSET_SIZE"
  --bootstrap-frames "$BOOTSTRAP_FRAMES"
  --max-refit-iters "$MAX_REFIT_ITERS"
  --grid-cols "$GRID_COLS"
  --grid-rows "$GRID_ROWS"
  --max-nfev "$MAX_NFEV"
  --seed "$SEED"
)

if [[ "${SLIDE_WINDOW:-1}" == "0" ]]; then
  ARGS+=(--no-slide-window)
fi

if [[ "${FIX_PLANE_NORMAL:-0}" != "0" ]]; then
  ARGS+=(--fix-plane-normal)
fi

if [[ -n "$CAMERA_CACHE" ]]; then
  ARGS+=(--camera-cache "$CAMERA_CACHE")
fi

if [[ -n "$CORRESPONDENCE_CACHE" ]]; then
  ARGS+=(--correspondence-cache "$CORRESPONDENCE_CACHE")
fi

if [[ "${EMIT_HOMOGRAPHY_DATASET:-0}" != "0" ]]; then
  ARGS+=(--emit-homography-dataset)
fi

if [[ "${DIAGNOSTIC_ONLY:-0}" != "0" ]]; then
  ARGS+=(--diagnostic-only)
fi

uv run python synth_rink_homography.py "${ARGS[@]}"
