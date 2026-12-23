"""Moment Finder: search a long video by describing what happened."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, VIDEOS = ROOT / "data", ROOT / "videos"
os.environ.setdefault("HF_HOME", str(ROOT / "models"))  # keep every model in this folder
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
