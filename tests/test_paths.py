"""Where data lives for a checkout, an installed copy and OLLAMA_WEB_HOME, and starter-file seeding."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama_web.paths import resolve_home, seed_defaults  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def test_resolve_home() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        site = Path(tmp) / "site-packages"
        pkg = site / "ollama_web"
        pkg.mkdir(parents=True)
        env = {"OLLAMA_WEB_HOME": "", "LOCALAPPDATA": tmp, "XDG_DATA_HOME": tmp}
        with mock.patch.dict(os.environ, env):
            assert resolve_home(REPO / "ollama_web") == REPO
            home = resolve_home(pkg)
            assert home.parent == Path(tmp) and site not in home.parents
        with mock.patch.dict(os.environ, {"OLLAMA_WEB_HOME": tmp}):
            assert resolve_home(pkg) == Path(tmp).resolve()


def test_seed_keeps_user_files() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        defaults, home = Path(tmp) / "defaults", Path(tmp) / "home"
        (defaults / "skills").mkdir(parents=True)
        (defaults / "skills" / "a.md").write_text("a")
        (defaults / "routing.json").write_text("new")
        home.mkdir()
        (home / "routing.json").write_text("mine")
        seed_defaults(home, defaults)
        assert (home / "routing.json").read_text() == "mine"
        assert (home / "skills" / "a.md").read_text() == "a"
        (home / "skills" / "a.md").unlink()
        seed_defaults(home, defaults)
        assert not (home / "skills" / "a.md").exists(), "a deleted skill must stay deleted"
        seed_defaults(Path(tmp) / "other", Path(tmp) / "missing")
        assert not (Path(tmp) / "other").exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
