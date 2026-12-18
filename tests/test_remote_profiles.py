"""Tests for fast/expert Colibri profiles on the Remote Control server (the phone app's Expert switch).

Run: .venv\\Scripts\\python.exe tests\\test_remote_profiles.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from ollama_web import colibri_profiles  # noqa: E402
from ollama_web.remote import RemoteSessionManager, create_remote_app  # noqa: E402

TOKEN = "test-secret-token-1234567890abcd"
# Closed ports: nothing real is ever contacted.
FAST = "http://127.0.0.1:9"
EXPERT = "http://127.0.0.1:7"
CONFIG = {
    "default": "fast",
    "profiles": {
        "fast": {"url": FAST, "model": "small-4b", "description": "Quick"},
        "expert": {"url": EXPERT, "model": "big-flint", "description": "Slow but smart"},
    },
}

_up: dict[str, bool] = {FAST: True, EXPERT: True}
_real_load_config = colibri_profiles.load_config
_real_probe = colibri_profiles.probe


def _install_fakes() -> None:
    colibri_profiles.load_config = lambda *a, **k: json.loads(json.dumps(CONFIG))  # type: ignore[assignment]
    colibri_profiles.probe = lambda url, timeout=2.5: (_up.get(url.rstrip("/"), False), "")  # type: ignore[assignment]


def _remove_fakes() -> None:
    colibri_profiles.load_config = _real_load_config  # type: ignore[assignment]
    colibri_profiles.probe = _real_probe  # type: ignore[assignment]


def setup_function() -> None:
    _up.clear()
    _up.update({FAST: True, EXPERT: True})
    _install_fakes()


def teardown_function() -> None:
    _remove_fakes()


def _manager(tmp: Path, url: str = FAST) -> RemoteSessionManager:
    return RemoteSessionManager(
        default_model="auto",
        ollama_url=url,
        fallback_url="",
        default_mode="plan",
        default_cwd=tmp,
        sessions_dir=tmp / "sessions",
        memory_file=tmp / "memory.json",
        projects_file=tmp / "projects.json",
    )


def _login(client: TestClient) -> None:
    r = client.post("/api/login", json={"token": TOKEN})
    assert r.status_code == 200, r.text


def test_meta_create_switch_persist_and_reload() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_prof_"))
    _up.update({FAST: True, EXPERT: True})
    mgr = _manager(tmp)
    assert mgr.default_profile == "fast"
    app = create_remote_app(mgr, TOKEN)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        _login(client)
        meta = client.get("/api/meta").json()
        assert meta["default_profile"] == "fast"
        assert [p["name"] for p in meta["profiles"]] == ["fast", "expert"]
        assert meta["profiles"][1]["model"] == "big-flint"

        # New session: default profile unless one is asked for.
        s1 = client.post("/api/sessions", json={"name": "a"}).json()
        assert s1["profile"] == "fast"
        assert mgr.get_or_load_session(s1["session_id"]).agent.ollama_url == FAST
        s2 = client.post("/api/sessions", json={"name": "b", "profile": "expert"}).json()
        assert s2["profile"] == "expert"
        assert mgr.get_or_load_session(s2["session_id"]).agent.ollama_url == EXPERT
        assert client.post("/api/sessions", json={"name": "c", "profile": "huge"}).status_code == 400

        # Switch an existing session; history is kept and the choice is saved to disk.
        sid = s1["session_id"]
        rs = mgr.get_or_load_session(sid)
        rs.agent.messages.append({"role": "user", "content": "remember me"})
        r = client.patch(f"/api/sessions/{sid}", json={"profile": "expert"})
        assert r.status_code == 200, r.text
        assert r.json()["profile"] == "expert"
        assert rs.agent.ollama_url == EXPERT
        assert any(m.get("content") == "remember me" for m in rs.agent.messages)
        saved = json.loads(next((tmp / "sessions").glob(f"{sid}*.json")).read_text(encoding="utf-8"))
        assert saved["profile"] == "expert"

        # Unknown profile is refused.
        assert client.patch(f"/api/sessions/{sid}", json={"profile": "huge"}).status_code == 400

    # A restarted server reloads the session on the profile it was saved with.
    mgr2 = _manager(tmp)
    again = mgr2.get_or_load_session(sid)
    assert again.agent.profile == "expert" and again.agent.ollama_url == EXPERT


def test_down_server_running_turn_and_slash_commands() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_prof2_"))
    _up.update({FAST: True, EXPERT: False})
    mgr = _manager(tmp)
    app = create_remote_app(mgr, TOKEN)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        _login(client)
        sid = client.post("/api/sessions", json={"name": "d"}).json()["session_id"]
        rs = mgr.get_or_load_session(sid)

        # Expert server down: refused with a clear reason, session unchanged.
        r = client.patch(f"/api/sessions/{sid}", json={"profile": "expert"})
        assert r.status_code == 503 and "not running" in r.json()["detail"]
        assert rs.agent.profile == "fast" and rs.agent.ollama_url == FAST

        # Re-sending the current profile is a no-op, even while a turn runs.
        rs.running = True
        assert client.patch(f"/api/sessions/{sid}", json={"profile": "fast"}).status_code == 200
        # A real change while running is refused.
        _up[EXPERT] = True
        assert client.patch(f"/api/sessions/{sid}", json={"profile": "expert"}).status_code == 409
        rs.running = False

        out = mgr.handle_slash_command(rs, "/expert")
        assert out["ok"] and rs.agent.profile == "expert", out
        out = mgr.handle_slash_command(rs, "/fast")
        assert out["ok"] and rs.agent.profile == "fast", out


def test_profiles_off_when_server_is_not_a_profile() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_prof3_"))
    mgr = _manager(tmp, url="http://127.0.0.1:5")
    assert not mgr.profiles_enabled()
    app = create_remote_app(mgr, TOKEN)
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        _login(client)
        meta = client.get("/api/meta").json()
        assert meta["profiles"] == [] and meta["default_profile"] == ""
        s = client.post("/api/sessions", json={"name": "e"}).json()
        assert s["profile"] == ""
        assert mgr.get_or_load_session(s["session_id"]).agent.ollama_url == "http://127.0.0.1:5"
        r = client.patch(f"/api/sessions/{s['session_id']}", json={"profile": "expert"})
        assert r.status_code == 400
        assert not mgr.handle_slash_command(mgr.get_or_load_session(s["session_id"]), "/expert")["ok"]


if __name__ == "__main__":
    tests = [
        test_meta_create_switch_persist_and_reload,
        test_down_server_running_turn_and_slash_commands,
        test_profiles_off_when_server_is_not_a_profile,
    ]
    _install_fakes()
    failed = 0
    try:
        for t in tests:
            try:
                t()
                print(f"PASS {t.__name__}")
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print(f"FAIL {t.__name__}: {exc!r}")
                import traceback

                traceback.print_exc()
    finally:
        _remove_fakes()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
