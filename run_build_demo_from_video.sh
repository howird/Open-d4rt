#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

# Some shells export an LD_LIBRARY_PATH (e.g. from a nix profile) that shadows
# the system libasound and breaks the apt-installed ffmpeg used to encode
# demo videos. Unsetting it here is local to this script's process only.
unset LD_LIBRARY_PATH || true

if [[ -z "${VIDEO_PATH:-}" && -z "${FRAMES_DIR:-}" ]]; then
  echo "Set either VIDEO_PATH=/path/to/video.mp4 or FRAMES_DIR=/path/to/frames_dir." >&2
  exit 2
fi

EXP="${EXP:-checkpoints/OpenD4RT_32CLIP_9Dataset_NoAUG}"
CKPT_PATH="${CKPT_PATH:-$EXP/opend4rt.ckpt}"
OUTPUT_DIR="${OUTPUT_DIR:-tmp/video_demo}"
FPS="${FPS:-30}"
NUM_FRAMES="${NUM_FRAMES:-0}"
DEVICE="${DEVICE:-cuda}"
POINT_GRID_COLS="${POINT_GRID_COLS:-64}"
POINT_GRID_ROWS="${POINT_GRID_ROWS:-64}"
POINT_MAX_POINTS="${POINT_MAX_POINTS:-4096}"
TRACK_MAX_POINTS="${TRACK_MAX_POINTS:-256}"
QUERY_CHUNK_SIZE="${QUERY_CHUNK_SIZE:-1024}"
POINT_QUERY_CHUNK_SIZE="${POINT_QUERY_CHUNK_SIZE:-512}"
CAMERA_QUERY_CHUNK_SIZE="${CAMERA_QUERY_CHUNK_SIZE:-1024}"

ARGS=(
  --config "$EXP/model.yaml"
  --ckpt-path "$CKPT_PATH"
  --output-dir "$OUTPUT_DIR"
  --fps "$FPS"
  --num-frames "$NUM_FRAMES"
  --device "$DEVICE"
  --point-grid-cols "$POINT_GRID_COLS"
  --point-grid-rows "$POINT_GRID_ROWS"
  --point-max-points "$POINT_MAX_POINTS"
  --track-max-points "$TRACK_MAX_POINTS"
  --query-chunk-size "$QUERY_CHUNK_SIZE"
  --point-query-chunk-size "$POINT_QUERY_CHUNK_SIZE"
  --camera-query-chunk-size "$CAMERA_QUERY_CHUNK_SIZE"
)

if [[ -n "${FRAMES_DIR:-}" ]]; then
  ARGS+=(--frames-dir "$FRAMES_DIR")
  echo "Using frames dir: $FRAMES_DIR"
else
  ARGS+=(--video-path "$VIDEO_PATH")
  echo "Using video: $VIDEO_PATH"
fi

if [[ "${UMEYAMA_SLIDE_WINDOW:-1}" != "0" ]]; then
  ARGS+=(--umeyama-slide-window)
fi

uv run python vis/build_demo_from_video.py "${ARGS[@]}"
