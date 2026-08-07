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
OUTPUT_CACHE="${OUTPUT_CACHE:-tmp/rink_synth/cameras.npz}"
DEVICE="${DEVICE:-cuda}"
CAMERA_GRID_SIZE="${CAMERA_GRID_SIZE:-32}"
QUERY_CHUNK_SIZE="${QUERY_CHUNK_SIZE:-1024}"
REF_FRAME_IDX="${REF_FRAME_IDX:-0}"
GAME="${GAME:-}"

ARGS=(
  --homography-npz "$HOMOGRAPHY_NPZ"
  --frames-dir "$FRAMES_DIR"
  --config "$EXP/model.yaml"
  --ckpt-path "$CKPT_PATH"
  --output-cache "$OUTPUT_CACHE"
  --device "$DEVICE"
  --camera-grid-size "$CAMERA_GRID_SIZE"
  --query-chunk-size "$QUERY_CHUNK_SIZE"
  --ref-frame-idx "$REF_FRAME_IDX"
)

if [[ "${SLIDE_WINDOW:-1}" == "0" ]]; then
  ARGS+=(--no-slide-window)
fi

if [[ -n "$GAME" ]]; then
  ARGS+=(--game "$GAME")
fi

uv run python build_camera_cache.py "${ARGS[@]}"
