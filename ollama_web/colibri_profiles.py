"""Named Colibri servers ("profiles"): a small fast model by default, a bigger expert one on demand.

Colibri serves one model per server process (on Windows it cannot swap models in place), so each
profile is its own server on its own port. Switching is then instant: only the URL changes.

Configured in colibri_models.json at the project root; DEFAULT_CONFIG applies when it is missing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "colibri_models.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "default": "fast",
    "profiles": {
        "fast": {
            "url": "http://127.0.0.1:8001",
            "description": "Small, quick model for everyday file work",
        },
        "expert": {
            "url": "http://127.0.0.1:8000",
            "description": "Bigger, slower model for hard problems",
        },
    },
}


def load_config(path: Path = CONFIG_FILE) -> dict[str, Any]:
    cfg: dict[str, Any] = json.loads(json.dumps(DEFAULT_CONFIG))
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return cfg
    if isinstance(data, dict):
        if isinstance(data.get("default"), str):
            cfg["default"] = data["default"]
        profiles = data.get("profiles")
        if isinstance(profiles, dict):
            cfg["profiles"] = {
                str(k): dict(v) for k, v in profiles.items() if isinstance(v, dict) and v.get("url")
            }
    return cfg


def profile_names(cfg: dict[str, Any] | None = None) -> list[str]:
    return list((cfg or load_config())["profiles"].keys())


def profile_url(name: str, cfg: dict[str, Any] | None = None) -> str | None:
    p = (cfg or load_config())["profiles"].get(name)
    return str(p["url"]).rstrip("/") if p else None


def probe(url: str, timeout: float = 2.5) -> tuple[bool, str]:
    """(is it serving, the model id it serves)."""
    try:
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            r = client.get(f"{url.rstrip('/')}/v1/models")
            if r.status_code != 200:
                return False, ""
            data = r.json().get("data") or []
            mid = str(data[0].get("id") or "") if data and isinstance(data[0], dict) else ""
            return True, mid
    except Exception:
        return False, ""


def resolve(preferred: str | None = None, cfg: dict[str, Any] | None = None) -> tuple[str, str, str]:
    """Pick the profile to start on: (name, url, notice).

    The preferred profile (or the configured default) if its server answers; otherwise the first
    other profile that does, with a notice saying so. When none answers, the preferred one anyway.
    """
    cfg = cfg or load_config()
    names = profile_names(cfg)
    want = preferred if preferred in names else cfg.get("default")
    if want not in names:
        want = names[0] if names else ""
    if not want:
        return "", "", ""
    url = profile_url(want, cfg) or ""
    if probe(url)[0]:
        return want, url, ""
    for other in names:
        if other == want:
            continue
        o_url = profile_url(other, cfg) or ""
        if probe(o_url)[0]:
            return other, o_url, (
                f"The '{want}' Colibri server ({url}) is not running, so using '{other}' instead. "
                f"Start it with G:\\colibri-data\\start-colibri.ps1."
            )
    return want, url, ""
