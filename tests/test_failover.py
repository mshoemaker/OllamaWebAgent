"""Tests for Colibri -> local Ollama backend failover and switching.

Run: .venv\\Scripts\\python.exe tests\\test_failover.py
"""

from __future__ import annotations

import json
import os
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama_web.agent import OllamaWebAgent, _is_failover_error, resolve_backend_urls  # noqa: E402
from ollama_web.router import ModelRouter  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _MockServer:
    """Tiny local HTTP server wrapper for simulating Colibri and Ollama."""

    def __init__(self, handler_cls: type[BaseHTTPRequestHandler], port: int | None = None) -> None:
        self.port = port or _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), handler_cls)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> "_MockServer":
        self.thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=3.0)


def _make_colibri_server(
    model_id: str = "Qwen3.5-27B",
    reply_text: str = "Hello from Colibri!",
    require_key: str = "",
    fail_chat_status: int = 0,
    port: int | None = None,
) -> tuple[_MockServer, dict[str, Any]]:
    state: dict[str, Any] = {"chat_calls": 0, "fail_chat_status": fail_chat_status, "last_auth": ""}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization", "")
            state["last_auth"] = auth
            if require_key and auth != f"Bearer {require_key}":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return False
            return True

        def do_GET(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            if self.path == "/v1/models":
                body = json.dumps(
                    {"data": [{"id": model_id, "input_modalities": ["text", "image"]}]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/health":
                body = json.dumps({"status": "ok", "arch": "cuda"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length) if length else b""
            if self.path == "/v1/chat/completions":
                state["chat_calls"] += 1
                if state["fail_chat_status"]:
                    self.send_response(state["fail_chat_status"])
                    self.end_headers()
                    self.wfile.write(b"backend unavailable")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunk = {
                    "choices": [{"delta": {"content": reply_text}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            self.send_response(404)
            self.end_headers()

    srv = _MockServer(Handler, port=port).start()
    return srv, state


def _make_ollama_server(
    models: list[str] | None = None,
    reply_text: str = "Hello from local Ollama!",
) -> tuple[_MockServer, dict[str, Any]]:
    installed = models or ["qwen3.5:4b", "qwen3-coder:30b"]
    state: dict[str, Any] = {"chat_calls": 0, "last_model": ""}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/version":
                body = json.dumps({"version": "0.40.22"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/tags":
                body = json.dumps(
                    {"models": [{"name": m, "size": 3_000_000_000} for m in installed]}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
            if self.path == "/api/show":
                name = payload.get("name", "")
                caps = ["completion", "tools", "thinking"]
                if "3.5" in name:
                    caps.append("vision")
                body = json.dumps({"capabilities": caps}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if self.path == "/api/chat":
                state["chat_calls"] += 1
                state["last_model"] = str(payload.get("model") or "")
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                line1 = json.dumps({"message": {"role": "assistant", "content": reply_text}, "done": False}) + "\n"
                line2 = json.dumps(
                    {"message": {"role": "assistant", "content": ""}, "done": True, "prompt_eval_count": 10, "eval_count": 6, "eval_duration": 500_000_000}
                ) + "\n"
                self.wfile.write(line1.encode("utf-8"))
                self.wfile.write(line2.encode("utf-8"))
                self.wfile.flush()
                return
            self.send_response(404)
            self.end_headers()

    srv = _MockServer(Handler).start()
    return srv, state


def test_resolve_backend_urls_env_and_overrides() -> None:
    saved = {k: os.environ.get(k) for k in ("COLIBRI_URL", "OLLAMA_HOST", "OLLAMA_FALLBACK_URL")}
    try:
        for k in saved:
            os.environ.pop(k, None)

        assert resolve_backend_urls() == ("http://127.0.0.1:8000", "http://127.0.0.1:11434")

        os.environ["COLIBRI_URL"] = "192.168.200.121:8000/"
        assert resolve_backend_urls() == ("http://192.168.200.121:8000", "http://127.0.0.1:11434")

        assert resolve_backend_urls(fallback_url="") == ("http://192.168.200.121:8000", "")
        assert resolve_backend_urls(fallback_url="none") == ("http://192.168.200.121:8000", "")
        assert resolve_backend_urls(ollama_url="http://127.0.0.1:11434") == ("http://127.0.0.1:11434", "")

        os.environ["OLLAMA_FALLBACK_URL"] = "http://127.0.0.1:11435"
        assert resolve_backend_urls() == ("http://192.168.200.121:8000", "http://127.0.0.1:11435")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_http_timeouts_trigger_failover() -> None:
    for exc in (
        httpx.TimeoutException("timed out"),
        httpx.ReadTimeout("read timed out"),
        httpx.WriteTimeout("write timed out"),
    ):
        assert _is_failover_error(exc), type(exc).__name__


def test_startup_uses_colibri_when_available() -> None:
    colibri, c_state = _make_colibri_server()
    ollama, o_state = _make_ollama_server()
    try:
        agent = OllamaWebAgent(model="auto", ollama_url=colibri.url, fallback_url=ollama.url)
        ok, msg = agent.check_ollama()
        assert ok and "Colibri" in msg and "Qwen3.5-27B" in msg, msg
        assert agent.model == "Qwen3.5-27B"
        assert not agent._using_fallback

        res = agent.ask("hi")
        assert res.answer == "Hello from Colibri!", res.answer
        assert c_state["chat_calls"] == 1
        assert o_state["chat_calls"] == 0
    finally:
        colibri.stop()
        ollama.stop()


def test_startup_failover_when_colibri_unreachable() -> None:
    dead_url = f"http://127.0.0.1:{_free_port()}"
    ollama, o_state = _make_ollama_server()
    try:
        agent = OllamaWebAgent(model="auto", ollama_url=dead_url, fallback_url=ollama.url)
        agent.router = ModelRouter(agent, default_model="auto", config_file=Path("does-not-exist.json"))
        ok, msg = agent.check_ollama()
        assert ok and "Ollama 0.40.22" in msg and "failover" in msg, msg
        assert agent._using_fallback
        assert agent.ollama_url == ollama.url
        assert agent.model == "qwen3.5:4b"
        assert agent.router.default_model == "qwen3.5:4b"

        res = agent.ask("hi")
        assert res.answer == "Hello from local Ollama!", res.answer
        assert o_state["chat_calls"] == 1
        assert o_state["last_model"] == "qwen3.5:4b"
    finally:
        ollama.stop()


def test_mid_session_failover_and_manual_recovery() -> None:
    colibri, c_state = _make_colibri_server(model_id="Qwen3.5-27B", reply_text="Turn 1 from Colibri")
    ollama, o_state = _make_ollama_server(reply_text="Turn 2 from Ollama")
    notices: list[str] = []
    colibri_port = colibri.port
    colibri_restarted: _MockServer | None = None
    try:
        agent = OllamaWebAgent(model="auto", ollama_url=colibri.url, fallback_url=ollama.url)
        agent.on_notice = notices.append
        agent.router = ModelRouter(agent, default_model="auto", config_file=Path("does-not-exist.json"))

        # Turn 1 succeeds on Colibri
        r1 = agent.ask("first")
        assert r1.answer == "Turn 1 from Colibri"
        assert agent.model == "Qwen3.5-27B"
        assert agent.router.installed() == ["Qwen3.5-27B"]

        # Colibri crashes / goes offline mid-session
        colibri.stop()

        # Turn 2 seamlessly fails over to local Ollama
        r2 = agent.ask("second")
        assert r2.answer == "Turn 2 from Ollama", r2.answer
        assert agent._using_fallback
        assert agent.ollama_url == ollama.url
        assert agent.model == "qwen3.5:4b"
        assert o_state["chat_calls"] == 1
        assert o_state["last_model"] == "qwen3.5:4b"
        assert any("failed over" in n.lower() for n in notices), notices
        # Router cache was invalidated and now sees local Ollama models
        assert "qwen3-coder:30b" in agent.router.installed()

        # Retrying primary while still down fails cleanly without losing fallback
        ok_still_down, _ = agent.switch_to_primary()
        assert not ok_still_down
        assert agent._using_fallback and agent.ollama_url == ollama.url

        # Colibri comes back up -> /backend primary switches back
        colibri_restarted, c2_state = _make_colibri_server(
            model_id="Qwen3.5-27B", reply_text="Back on Colibri!", port=colibri_port
        )
        ok_back, msg_back = agent.switch_to_primary()
        assert ok_back and "Colibri" in msg_back, msg_back
        assert not agent._using_fallback
        assert agent.ollama_url == colibri_restarted.url
        assert agent.model == "Qwen3.5-27B"

        r3 = agent.ask("third")
        assert r3.answer == "Back on Colibri!"
        assert c2_state["chat_calls"] == 1
    finally:
        try:
            colibri.stop()
        except Exception:
            pass
        if colibri_restarted:
            colibri_restarted.stop()
        ollama.stop()


def test_http_503_failover_and_api_key_header() -> None:
    saved_key = os.environ.get("COLI_API_KEY")
    os.environ["COLI_API_KEY"] = "secret-test-key"
    colibri, c_state = _make_colibri_server(require_key="secret-test-key", fail_chat_status=503)
    ollama, o_state = _make_ollama_server(reply_text="Recovered via 503 failover")
    try:
        agent = OllamaWebAgent(model="auto", ollama_url=colibri.url, fallback_url=ollama.url)
        ok, _ = agent.check_ollama()
        assert ok and c_state["last_auth"] == "Bearer secret-test-key"

        res = agent.ask("hello")
        assert res.answer == "Recovered via 503 failover"
        assert agent._using_fallback
        assert c_state["chat_calls"] == 1
        assert o_state["chat_calls"] == 1
    finally:
        if saved_key is None:
            os.environ.pop("COLI_API_KEY", None)
        else:
            os.environ["COLI_API_KEY"] = saved_key
        colibri.stop()
        ollama.stop()


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                bad += 1
                print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if bad else 0)
