"""Repo root isn't a package, so top-level modules like `infer_track_3d.py` aren't importable
under pytest's default rootdir-relative sys.path unless it's added explicitly -- mirrors the
`sys.path.insert` every script in this repo (e.g. `vis/build_demo_from_video.py`,
`build_correspondence_cache.py`) already does for the same reason."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
