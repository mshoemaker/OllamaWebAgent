"""Where the agent keeps its config, sessions, memory, logs and scratch files.

  1. OLLAMA_WEB_HOME, when set
  2. a source checkout: the repo folder itself
  3. an installed copy (uv tool / pip): a per-user data folder, never site-packages

An installed copy gets starter files (routing, skills, SearXNG setup) the first time it runs.
Files that already exist are never overwritten, so user edits survive upgrades.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULTS_DIR = PACKAGE_DIR / "defaults"  # only present in built wheels, see pyproject.toml


def resolve_home(package_dir: Path = PACKAGE_DIR) -> Path:
    override = os.environ.get("OLLAMA_WEB_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    root = package_dir.parent
    if (root / "pyproject.toml").is_file():
        return root
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
        return base / "OllamaWebAgent"
    base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "ollama-web-agent"


def seed_defaults(home: Path, defaults_dir: Path = DEFAULTS_DIR) -> None:
    """Copy starter files into `home`, skipping every top-level entry that is already there."""
    if not defaults_dir.is_dir():
        return
    try:
        home.mkdir(parents=True, exist_ok=True)
        for src in defaults_dir.iterdir():
            dest = home / src.name
            if dest.exists():
                continue
            if src.is_dir():
                shutil.copytree(src, dest)
            else:
                shutil.copy2(src, dest)
    except OSError:
        pass  # every starter file is optional; the built-in defaults still apply


PROJECT_ROOT = resolve_home()
seed_defaults(PROJECT_ROOT)
