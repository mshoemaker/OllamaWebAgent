"""Tests for OllamaWebAgent Remote Control (Milestone 1 & Milestone 2).

Run: .venv\\Scripts\\python.exe tests\\test_remote.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from ollama_web.agentic import (  # noqa: E402
    PermissionPolicy,
    is_secret_read_path,
    is_sensitive_edit_path,
    run_foreground,
)
from ollama_web.remote import (  # noqa: E402
    RemoteSessionManager,
    build_approval_request,
    create_remote_app,
)
from ollama_web.workspace import resolve_path  # noqa: E402


def _make_manager(tmp: Path, **overrides: Any) -> RemoteSessionManager:
    kwargs: dict[str, Any] = {
        "default_model": "qwen3.5:4b",
        "default_mode": "plan",
        "default_cwd": tmp,
        "sessions_dir": tmp / "sessions",
        "memory_file": tmp / "memory.json",
        "projects_file": tmp / "projects.json",
        "approval_timeout_s": 15,
    }
    kwargs.update(overrides)
    return RemoteSessionManager(**kwargs)


def _login(client: TestClient, token: str = "test-secret-token-1234567890abcd") -> None:
    r = client.post("/api/login", json={"token": token})
    assert r.status_code == 200, r.text
    assert r.json()["authenticated"] is True


def test_sensitive_paths_and_plan_mode_security() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_sec_"))
    policy_ae = PermissionPolicy("accept-edits")
    for rel in [
        ".ollama-web/hooks.json",
        "hooks.json",
        "approved_commands.json",
        ".git/config",
        ".env",
        ".env.local",
        ".ollama-web-remote-token",
    ]:
        dec, _ = policy_ae.decide("write_file", {"path": rel}, tmp, resolve_path)
        assert dec == "ask", f"Expected ask for sensitive path {rel}, got {dec}"
        assert is_sensitive_edit_path(resolve_path(rel, tmp))

    # Normal file inside cwd is still allowed in accept-edits
    dec_ok, _ = policy_ae.decide("write_file", {"path": "src/app.py"}, tmp, resolve_path)
    assert dec_ok == "allow"

    # Secret read guard
    assert is_secret_read_path(Path.home() / ".ollama-web-remote-token")
    assert is_secret_read_path(Path.home() / ".ssh" / "id_ed25519")
    assert not is_secret_read_path(tmp / "README.md")

    # Plan mode blocks every approval-required tool AND save_memory
    mgr = _make_manager(tmp, default_mode="plan")
    rs = mgr.create_session(name="plan-test")
    plan_cases = [
        ("write_file", {"path": "x.txt", "content": "hi"}),
        ("run_command", {"command": "echo hi"}),
        ("ask_claude", {"prompt": "hi"}),
        ("ask_antigravity", {"prompt": "hi"}),
        ("generate_image", {"prompt": "cat"}),
        ("save_memory", {"fact": "secret"}),
    ]
    rs.agent.lean = False  # the full tool set: every tool reaches the plan-mode policy
    for tname, targs in plan_cases:
        out, _ = rs.agent._execute_tool(tname, targs, set(), {})
        assert out.get("status") == "denied_by_mode", f"{tname} not denied in plan mode: {out}"
    rs.agent.lean = True  # lean mode: blocked too, as unavailable or by the policy
    for tname, targs in plan_cases:
        out, _ = rs.agent._execute_tool(tname, targs, set(), {})
        assert out.get("status") in ("denied_by_mode", "unavailable"), f"{tname} not blocked in lean plan mode: {out}"
    rs.agent.lean = None

    # Remote mode blocks reading secret files AND skips them during recursive grep_files
    tok_dir = tmp / "fake_home"
    tok_dir.mkdir()
    (tok_dir / ".ollama-web-remote-token").write_text("super-secret-needle-999\n", encoding="utf-8")
    (tok_dir / "notes.txt").write_text("public-needle-111\n", encoding="utf-8")
    out_read, _ = rs.agent._execute_tool("read_file", {"path": str(tok_dir / ".ollama-web-remote-token")}, set(), {})
    assert "blocked" in str(out_read.get("error", "")).lower()
    out_grep, _ = rs.agent._execute_tool("grep_files", {"pattern": "needle", "path": str(tok_dir)}, set(), {})
    matched_files = [m["file"] for m in out_grep.get("matches", [])]
    assert "notes.txt" in matched_files
    assert ".ollama-web-remote-token" not in matched_files


def test_auth_rate_limit_host_origin_and_csp() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_auth_"))
    token = "test-secret-token-1234567890abcd"
    app = create_remote_app(_make_manager(tmp), token, allowed_hosts={"*.ts.net"})

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/auth/me").json() == {"authenticated": False}
        assert client.get("/api/sessions").status_code == 401

        # CSP & security headers on index
        idx = client.get("/")
        assert idx.status_code == 200
        csp = idx.headers.get("content-security-policy", "")
        assert "script-src 'self'" in csp and "'unsafe-inline'" not in csp
        assert idx.headers.get("x-frame-options") == "DENY"

        # Disallowed Host rejected
        bad_host = client.get("/api/health", headers={"host": "evil.example.com"})
        assert bad_host.status_code == 403

        # Allowed Tailscale Host accepted
        ts_ok = client.get("/api/health", headers={"host": "server.tail1234.ts.net"})
        assert ts_ok.status_code == 200

        # Cross-origin POST rejected
        bad_origin = client.post(
            "/api/login",
            json={"token": token},
            headers={"origin": "https://evil.example.com"},
        )
        assert bad_origin.status_code == 403

        # Rate limit after 5 failed logins (spoofed X-Forwarded-For must NOT bypass it)
        for i in range(5):
            r = client.post(
                "/api/login",
                json={"token": "wrong-token"},
                headers={"x-forwarded-for": f"10.0.0.{i + 1}"},
            )
            assert r.status_code == 401
        r_limited = client.post(
            "/api/login",
            json={"token": token},
            headers={"x-forwarded-for": "10.0.0.99"},
        )
        assert r_limited.status_code == 429

    # Fresh app for valid login + logout
    app2 = create_remote_app(_make_manager(tmp), token)
    with TestClient(app2, base_url="http://127.0.0.1:8765") as client:
        _login(client, token)
        assert client.get("/api/auth/me").json() == {"authenticated": True}
        assert client.get("/api/sessions").status_code == 200
        client.post("/api/logout")
        assert client.get("/api/auth/me").json() == {"authenticated": False}


def test_session_lifecycle_cwd_isolation_and_slash_commands() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_sess_"))
    sub = tmp / "subproject"
    sub.mkdir()
    orig_proc_cwd = Path.cwd()

    token = "test-secret-token-1234567890abcd"
    app = create_remote_app(_make_manager(tmp), token)

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        _login(client, token)
        s = client.post("/api/sessions", json={"name": "alpha"}).json()
        sid = s["session_id"]
        assert s["mode"] == "plan"

        # `auto` is blocked remotely by default
        bad_mode = client.patch(f"/api/sessions/{sid}", json={"mode": "auto"})
        assert bad_mode.status_code == 400

        # Switch to ask & change cwd without mutating process-wide os.getcwd()
        patched = client.patch(f"/api/sessions/{sid}", json={"mode": "ask", "cwd": str(sub)})
        assert patched.status_code == 200
        assert Path(patched.json()["cwd"]).resolve() == sub.resolve()
        assert Path.cwd() == orig_proc_cwd

        # Slash commands
        r_help = client.post(f"/api/sessions/{sid}/turn", json={"prompt": "/help"}).json()
        assert r_help["kind"] == "command" and "/mode" in r_help["text"]

        r_status = client.post(f"/api/sessions/{sid}/turn", json={"prompt": "/status"}).json()
        assert r_status["kind"] == "command" and r_status["ok"] is True and "Mode:" in r_status["text"]

        # /kill refuses arbitrary untracked PID
        r_kill = client.post(f"/api/sessions/{sid}/turn", json={"prompt": "/kill 999999"}).json()
        assert r_kill["ok"] is False and "not a tracked" in r_kill["text"].lower()

        # Exact delete refuses substring
        assert client.delete("/api/sessions/alpha").status_code == 404
        assert client.delete(f"/api/sessions/{sid}").status_code == 200


def test_streaming_websocket_and_replay() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_ws_"))
    token = "test-secret-token-1234567890abcd"
    mgr = _make_manager(tmp)
    app = create_remote_app(mgr, token)

    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        _login(client, token)
        sid = client.post("/api/sessions", json={"name": "stream-test"}).json()["session_id"]
        rs = mgr.get_or_load_session(sid)

        def fake_call_ollama(self_agent, **kwargs):
            on_token = kwargs.get("on_token")
            for chunk in ["Hello ", "from ", "remote!"]:
                if on_token:
                    on_token(chunk)
                time.sleep(0.02)
            return {"role": "assistant", "content": "Hello from remote!"}, 10, 5, 0.1

        rs.agent._call_ollama = fake_call_ollama.__get__(rs.agent, type(rs.agent))

        cookie_hdr = f"ow_remote_session={client.cookies.get('ow_remote_session')}"
        ws_headers = {"host": "127.0.0.1:8765", "origin": "http://127.0.0.1:8765", "cookie": cookie_hdr}

        # Unauthenticated WebSocket rejected with 4401
        try:
            with client.websocket_connect(
                f"/ws/sessions/{sid}?since=0",
                headers={"host": "127.0.0.1:8765", "origin": "http://127.0.0.1:8765"},
            ):
                raise AssertionError("Expected unauthenticated WebSocket to fail")
        except Exception as exc:
            assert getattr(exc, "code", None) == 4401

        # Cross-origin WebSocket rejected
        try:
            with client.websocket_connect(
                f"/ws/sessions/{sid}?since=0",
                headers={"host": "127.0.0.1:8765", "origin": "https://evil.example.com", "cookie": cookie_hdr},
            ):
                raise AssertionError("Expected cross-origin WebSocket to fail")
        except Exception as exc:
            assert getattr(exc, "code", None) == 1008

        with client.websocket_connect(f"/ws/sessions/{sid}?since=0", headers=ws_headers) as ws:
            first = ws.receive_json()
            assert first["type"] == "resync"

            r = client.post(f"/api/sessions/{sid}/turn", json={"prompt": "Say hi"})
            assert r.status_code == 200

            seen_types = []
            tokens = []
            turn_done_ev = None
            for _ in range(20):
                ev = ws.receive_json()
                seen_types.append(ev["type"])
                if ev["type"] == "token":
                    tokens.append(ev["chunk"])
                if ev["type"] == "turn_done":
                    turn_done_ev = ev
                    break
            assert "".join(tokens) == "Hello from remote!"
            assert "turn_done" in seen_types
            assert turn_done_ev is not None and turn_done_ev["snapshot"]["running"] is False

        # Replay missed events from since=1
        with client.websocket_connect(f"/ws/sessions/{sid}?since=1", headers=ws_headers) as ws2:
            replayed = ws2.receive_json()
            assert replayed["seq"] > 1


def test_milestone2_approvals_full_diff_single_use_and_timeout() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_appr_"))
    token = "test-secret-token-1234567890abcd"
    mgr = _make_manager(tmp, default_mode="ask", approval_timeout_s=20)
    app = create_remote_app(mgr, token)

    # Full untruncated diff test (>100 lines)
    rs_preview = mgr.create_session(name="diff-check", mode="ask")
    big_content = "\n".join(f"line_{i}" for i in range(120))
    req = build_approval_request(
        rs_preview.session_id,
        rs_preview.agent,
        "write_file",
        {"path": "big.txt", "content": big_content},
    )
    assert "line_119" in req.diff and "more lines" not in req.diff

    # End-to-end approval -> write file succeeds, single-use enforced
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        _login(client, token)
        sid = client.post("/api/sessions", json={"name": "approve-test", "mode": "ask"}).json()["session_id"]
        rs = mgr.get_or_load_session(sid)

        calls = {"n": 0}

        def fake_call_ollama(self_agent, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return (
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "write_file",
                                    "arguments": {"path": "hello.txt", "content": "approved content\n"},
                                }
                            }
                        ],
                    },
                    10,
                    5,
                    0.05,
                )
            return {"role": "assistant", "content": "File written!"}, 10, 5, 0.05

        rs.agent._call_ollama = fake_call_ollama.__get__(rs.agent, type(rs.agent))

        cookie_hdr = f"ow_remote_session={client.cookies.get('ow_remote_session')}"
        ws_headers = {"host": "127.0.0.1:8765", "origin": "http://127.0.0.1:8765", "cookie": cookie_hdr}
        with client.websocket_connect(f"/ws/sessions/{sid}?since=0", headers=ws_headers) as ws:
            assert ws.receive_json()["type"] == "resync"
            client.post(f"/api/sessions/{sid}/turn", json={"prompt": "Create hello.txt"})

            approval_id = None
            for _ in range(25):
                ev = ws.receive_json()
                if ev["type"] == "approval_request":
                    approval_id = ev["approval"]["approval_id"]
                    assert "hello.txt" in ev["approval"]["title"]
                    assert "+approved content" in ev["approval"]["diff"]
                    # Approve via API
                    r_ok = client.post(
                        f"/api/sessions/{sid}/approve",
                        json={"approval_id": approval_id, "approved": True},
                    )
                    assert r_ok.status_code == 200
                    # Single-use: duplicate click must fail with 409
                    r_dup = client.post(
                        f"/api/sessions/{sid}/approve",
                        json={"approval_id": approval_id, "approved": True},
                    )
                    assert r_dup.status_code == 409
                elif ev["type"] == "turn_done":
                    break

            assert approval_id is not None
            assert (tmp / "hello.txt").read_text(encoding="utf-8") == "approved content\n"

    # Timeout auto-denies cleanly
    rs_to = mgr.create_session(name="timeout-test", mode="ask")
    t0 = time.monotonic()
    approved = rs_to.request_approval("run_command", {"command": "echo hi"}, timeout_s=1)
    assert approved is False
    assert time.monotonic() - t0 >= 0.9


def test_cancel_foreground_command() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="ow_cancel_"))
    cancel_ev = threading.Event()
    timer = threading.Timer(0.6, cancel_ev.set)
    timer.start()
    t0 = time.monotonic()
    res = run_foreground("Start-Sleep -Seconds 15", tmp, shell="powershell", timeout=20, cancel_event=cancel_ev)
    elapsed = time.monotonic() - t0
    timer.cancel()
    assert res["status"] == "cancelled", res
    assert elapsed < 6.0, f"Cancel took too long: {elapsed:.2f}s"


def test_subscribe_resyncs_client_from_older_server_process() -> None:
    """A browser reconnecting with a seq from before a server restart must get a resync."""
    tmp = Path(tempfile.mkdtemp(prefix="ow_resync_"))
    mgr = _make_manager(tmp)
    rs = mgr.create_session(name="resync-test")
    rs.emit("notice", {"text": "one"})
    rs.emit("notice", {"text": "two"})

    _, missed, snap = rs.subscribe(since=34)  # client's lastSeq from the previous process
    assert snap is not None and snap["last_seq"] == rs.last_seq
    assert missed == []

    _, missed_ok, snap_ok = rs.subscribe(since=1)  # normal reconnect still replays
    assert snap_ok is None
    assert [e["text"] for e in missed_ok] == ["two"]


if __name__ == "__main__":
    tests = [
        test_sensitive_paths_and_plan_mode_security,
        test_auth_rate_limit_host_origin_and_csp,
        test_session_lifecycle_cwd_isolation_and_slash_commands,
        test_streaming_websocket_and_replay,
        test_milestone2_approvals_full_diff_single_use_and_timeout,
        test_cancel_foreground_command,
        test_subscribe_resyncs_client_from_older_server_process,
    ]
    for fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({time.perf_counter() - t0:.2f}s)")
    print(f"All {len(tests)} remote tests passed.")
