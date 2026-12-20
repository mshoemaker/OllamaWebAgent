"""Remote Control FastAPI + WebSocket server for OllamaWebAgent.

Provides secure, mobile-friendly remote access over Tailscale (`tailscale serve`)
or Cloudflare Tunnel + Access without exposing raw terminal execution.

Security guarantees:
- Binds to 127.0.0.1 by default.
- Token auth -> HttpOnly, SameSite=Strict session cookie (Secure over HTTPS).
- Login rate-limiting (5 failed attempts / 60s per IP).
- Host + Origin validation on API mutations and WebSocket upgrades.
- Strict CSP (`script-src 'self'`, no remote images, no frame ancestors).
- Remote permission defaults to `plan` (read-only); `auto` disabled unless opted in.
- Remote never uses or mutates `approved_commands.json`.
- Single-use approval IDs with timeout-to-deny and full untruncated previews.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import secrets
import shlex
import socket
import subprocess
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import colibri_profiles
from .agent import OllamaWebAgent, ToolEvent, resolve_backend_urls
from .agentic import (
    EDIT_TOOLS,
    PROJECT_ROOT,
    git_status_summary,
    is_high_stakes_command,
    is_sensitive_edit_path,
)
from .extras import git_status_for_repo, load_projects
from .memory import MemoryStore, SessionStore
from .search import WebToolbox, get_gpu_status, resolve_download_path
from .workspace import preview_edit_file, preview_write_file, resolve_path

DEFAULT_REMOTE_PORT = 8765
DEFAULT_APPROVAL_TIMEOUT_S = 120
EVENT_BUFFER_SIZE = 1000
MAX_IMAGES_PER_TURN = 4
MAX_TOTAL_IMAGE_BYTES = 6 * 1024 * 1024  # 6 MB decoded cap
COOKIE_NAME = "ow_remote_session"
SESSION_TTL_S = 7 * 24 * 3600

TOKEN_FILE = Path.home() / ".ollama-web-remote-token"
PROJECTS_FILE = Path(os.environ.get("OLLAMA_WEB_PROJECTS_FILE", str(PROJECT_ROOT / "projects.json")))
SESSIONS_DIR = Path(os.environ.get("OLLAMA_WEB_SESSIONS_DIR", str(PROJECT_ROOT / "sessions")))
MEMORY_FILE = Path(os.environ.get("OLLAMA_WEB_MEMORY_FILE", str(PROJECT_ROOT / "memory.json")))

STATIC_DIR = Path(__file__).resolve().parent / "remote_static"


# --------------------------------------------------------------------------- token & auth helpers
def load_or_create_token(token_file: Path = TOKEN_FILE, rotate: bool = False) -> tuple[str, Path | None]:
    """Return (token, path_or_None). Env var OLLAMA_WEB_REMOTE_TOKEN takes precedence unless rotating."""
    env_tok = os.environ.get("OLLAMA_WEB_REMOTE_TOKEN", "").strip()
    if env_tok and not rotate:
        return env_tok, None

    if not rotate and token_file.exists():
        existing = token_file.read_text(encoding="utf-8").strip()
        if len(existing) >= 24:
            return existing, token_file

    token = secrets.token_urlsafe(32)
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(token + "\n", encoding="utf-8")
    _restrict_file_permissions(token_file)
    return token, token_file


def _restrict_file_permissions(path: Path) -> None:
    if os.name == "nt":
        principal = ""
        try:
            proc = subprocess.run(
                ["whoami.exe", "/user", "/fo", "csv", "/nh"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip().strip('"') for p in proc.stdout.strip().split(",")]
                if len(parts) >= 2 and parts[1].startswith("S-1-"):
                    principal = f"*{parts[1]}"
        except Exception:
            pass
        if not principal:
            user = os.environ.get("USERNAME", "")
            domain = os.environ.get("USERDOMAIN", "")
            principal = f"{domain}\\{user}" if domain and user else user
        if principal:
            try:
                subprocess.run(
                    [
                        "icacls.exe",
                        str(path),
                        "/inheritance:r",
                        "/grant:r",
                        f"{principal}:(F)",
                        "*S-1-5-18:(F)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            except Exception:
                pass
    else:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


class LoginRateLimiter:
    """Sliding-window failed-login limiter per client IP."""

    def __init__(self, max_failures: int = 5, window_s: int = 60) -> None:
        self.max_failures = max_failures
        self.window_s = window_s
        self._failures: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def _prune(self, dq: deque[float], now: float) -> None:
        cutoff = now - self.window_s
        while dq and dq[0] < cutoff:
            dq.popleft()

    def check_allowed(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        with self._lock:
            dq = self._failures.get(key)
            if not dq:
                return True, 0
            self._prune(dq, now)
            if len(dq) >= self.max_failures:
                retry_after = max(1, int(self.window_s - (now - dq[0])) + 1)
                return False, retry_after
            return True, 0

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            dq = self._failures.setdefault(key, deque())
            self._prune(dq, now)
            dq.append(now)

    def clear(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


class AuthStore:
    """Validates bearer token -> HttpOnly session cookies."""

    def __init__(self, token: str) -> None:
        self._token = token
        self._sessions: dict[str, float] = {}
        self._lock = threading.Lock()

    def verify_token(self, candidate: str) -> bool:
        return bool(candidate) and hmac.compare_digest(candidate.strip(), self._token)

    def issue_session(self) -> str:
        sid = secrets.token_urlsafe(32)
        with self._lock:
            self._sessions[sid] = time.time() + SESSION_TTL_S
        return sid

    def is_valid_session(self, sid: str | None) -> bool:
        if not sid:
            return False
        now = time.time()
        with self._lock:
            exp = self._sessions.get(sid)
            if exp is None:
                return False
            if exp < now:
                self._sessions.pop(sid, None)
                return False
            return True

    def revoke(self, sid: str | None) -> None:
        if not sid:
            return
        with self._lock:
            self._sessions.pop(sid, None)


def _strip_port(host: str) -> str:
    h = (host or "").strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end > 0 else h
    if ":" in h:
        return h.split(":", 1)[0]
    return h


def is_host_allowed(host_header: str, allowed_hosts: set[str]) -> bool:
    host = _strip_port(host_header)
    if not host:
        return False
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    for pat in allowed_hosts:
        p = pat.strip().lower()
        if not p:
            continue
        if p.startswith("*."):
            suffix = p[1:]  # ".ts.net"
            if host.endswith(suffix) and len(host) > len(suffix):
                return True
        elif host == p:
            return True
    return False


def is_origin_allowed(
    origin_header: str | None,
    host_header: str,
    allowed_hosts: set[str],
) -> bool:
    if not origin_header:
        return True
    try:
        parsed = urlparse(origin_header)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    origin_host = _strip_port(parsed.netloc)
    req_host = _strip_port(host_header)
    if not origin_host or not is_host_allowed(origin_host, allowed_hosts):
        return False
    return origin_host == req_host


# --------------------------------------------------------------------------- approvals
@dataclass
class PendingApproval:
    approval_id: str
    session_id: str
    tool_name: str
    arguments: dict[str, Any]
    title: str
    summary: str
    diff: str = ""
    preview_error: str = ""
    high_stakes: bool = False
    reason: str = ""
    created_at: float = field(default_factory=time.time)
    timeout_s: int = DEFAULT_APPROVAL_TIMEOUT_S
    event: threading.Event = field(default_factory=threading.Event)
    decision: bool | None = None
    resolution_reason: str = ""

    @property
    def expires_at(self) -> float:
        return self.created_at + self.timeout_s

    def to_payload(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "session_id": self.session_id,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "title": self.title,
            "summary": self.summary,
            "diff": self.diff,
            "preview_error": self.preview_error,
            "high_stakes": self.high_stakes,
            "reason": self.reason,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "timeout_s": self.timeout_s,
            "remaining_s": max(0, int(self.expires_at - time.time())),
        }


def build_approval_request(
    session_id: str,
    agent: OllamaWebAgent,
    tool_name: str,
    args: dict[str, Any],
    timeout_s: int = DEFAULT_APPROVAL_TIMEOUT_S,
) -> PendingApproval:
    """Build a complete, untruncated approval card payload for the remote UI."""
    aid = uuid.uuid4().hex
    title = f"Approve {tool_name}"
    summary = ""
    diff = ""
    preview_error = ""
    high_stakes = False
    reason = ""

    if tool_name == "write_file":
        path_str = str(args.get("path", ""))
        content = str(args.get("content", ""))
        target, existed, preview = preview_write_file(path_str, content, agent.cwd, max_lines=0)
        verb = "Overwrite" if existed else "Create"
        title = f"{verb} file: {target.name}"
        summary = str(target)
        diff = preview
        if is_sensitive_edit_path(target):
            high_stakes = True
            reason = "Modifies a sensitive hook/config/git/secret file."
    elif tool_name == "edit_file":
        path_str = str(args.get("path", ""))
        target_text = str(args.get("target", ""))
        replacement = str(args.get("replacement", ""))
        replace_all = bool(args.get("replace_all", False))
        fpath, count, preview, err = preview_edit_file(
            path_str, target_text, replacement, agent.cwd, replace_all=replace_all, max_lines=0
        )
        title = f"Edit file: {fpath.name}"
        summary = f"{fpath} ({count} replacement(s))" if not err else str(fpath)
        diff = preview
        preview_error = err
        if is_sensitive_edit_path(fpath):
            high_stakes = True
            reason = "Modifies a sensitive hook/config/git/secret file."
    elif tool_name == "multi_edit":
        path_str = str(args.get("path", ""))
        edits = args.get("edits") or []
        if isinstance(edits, str):
            try:
                edits = json.loads(edits)
            except Exception:
                edits = []
        fpath, count, preview, err = preview_edit_file(
            path_str, "", "", agent.cwd, edits=list(edits), max_lines=0
        )
        title = f"Multi-edit file: {fpath.name}"
        summary = f"{fpath} ({len(edits)} edits, {count} replacements)" if not err else str(fpath)
        diff = preview
        preview_error = err
        if is_sensitive_edit_path(fpath):
            high_stakes = True
            reason = "Modifies a sensitive hook/config/git/secret file."
    elif tool_name == "run_command":
        cmd = str(args.get("command", ""))
        shell = str(args.get("shell", "powershell") or "powershell")
        cwd_str = str(args.get("cwd", "") or agent.cwd)
        bg = bool(args.get("background", False))
        high_stakes = is_high_stakes_command(cmd)
        title = f"Run {shell} command" + (" (background)" if bg else "")
        summary = f"cwd: {cwd_str}"
        diff = cmd
        if high_stakes:
            reason = "High-stakes command (irreversible or outward-facing)."
    elif tool_name == "download_file":
        url = str(args.get("url", ""))
        dest = str(args.get("destination", ""))
        resolved = resolve_download_path(url, dest, cwd=agent.cwd)
        title = f"Download file: {resolved.name}"
        summary = f"URL: {url}\nDestination: {resolved}"
    elif tool_name == "ask_claude":
        mode = str(args.get("mode", "advisory") or "advisory")
        model = str(args.get("model", "sonnet") or "sonnet")
        title = f"Consult Claude Code ({mode} / {model})"
        summary = f"Uses Claude quota (mode={mode}, model={model})"
        diff = str(args.get("prompt", ""))
        if mode.lower() in ("agent", "auto"):
            high_stakes = True
            reason = f"Sub-agent runs in '{mode}' mode (can modify files)."
    elif tool_name == "ask_antigravity":
        mode = str(args.get("mode", "plan") or "plan")
        title = f"Consult Antigravity ({mode})"
        summary = f"Uses Antigravity quota (mode={mode})"
        diff = str(args.get("prompt", ""))
        if mode.lower() in ("auto", "accept-edits"):
            high_stakes = True
            reason = f"Sub-agent runs in '{mode}' mode (can modify files/commands)."
    elif tool_name == "generate_image":
        backend = str(args.get("backend", "auto") or "auto")
        title = f"Generate image ({backend})"
        summary = f"Output: {args.get('output_path') or 'auto'}"
        diff = str(args.get("prompt", ""))
        if backend.lower() == "agy":
            reason = "Uses Antigravity cloud quota."
    elif tool_name == "stop_job":
        pid = args.get("pid")
        title = f"Stop background job PID {pid}"
        job = agent.jobs.find(pid)
        summary = f"Command: {job.command}" if job else f"PID {pid} (not tracked in this session)"
        if not job:
            high_stakes = True
            reason = "PID is not a tracked background job in this session."
    else:
        summary = json.dumps(args, indent=2, ensure_ascii=False)

    return PendingApproval(
        approval_id=aid,
        session_id=session_id,
        tool_name=tool_name,
        arguments=args,
        title=title,
        summary=summary,
        diff=diff,
        preview_error=preview_error,
        high_stakes=high_stakes,
        reason=reason,
        timeout_s=timeout_s,
    )


# --------------------------------------------------------------------------- remote session
class RemoteSession:
    """Owns one OllamaWebAgent instance, its event ring buffer, and active approval state."""

    def __init__(
        self,
        session_id: str,
        name: str,
        agent: OllamaWebAgent,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> None:
        self.session_id = session_id
        self.name = name
        self.agent = agent
        self._loop = loop
        self._lock = threading.Lock()
        self.running = False
        self.waiting_for_gpu = False
        self.cancel_event = threading.Event()
        self.pending_approval: PendingApproval | None = None
        self._seq = 0
        self._events: deque[dict[str, Any]] = deque(maxlen=EVENT_BUFFER_SIZE)
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._streaming_text = ""

        self.agent.on_notice = lambda text: self.emit("notice", {"text": text})

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def min_seq(self) -> int:
        with self._lock:
            return self._events[0]["seq"] if self._events else self._seq + 1

    def emit(self, event_type: str, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            ev = {
                "seq": self._seq,
                "type": event_type,
                "ts": time.time(),
                "session_id": self.session_id,
                **data,
            }
            self._events.append(ev)
            subs = list(self._subscribers)
            loop = self._loop

        if loop and subs:
            for q in subs:
                try:
                    loop.call_soon_threadsafe(_enqueue_drop_oldest, q, ev)
                except RuntimeError:
                    pass
        return ev

    def subscribe(self, since: int = 0) -> tuple[asyncio.Queue[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
        """Register a subscriber queue atomically.

        Returns (queue, missed_events, resync_snapshot_or_None).
        """
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=500)
        with self._lock:
            self._subscribers.add(q)
            # since > self._seq means the client's counter is from an older server process (seq
            # restarts at 0 on restart). Without a resync the browser would drop every new event
            # as "already seen" and the turn would look dead.
            if since <= 0 or since > self._seq or (self._events and since < self._events[0]["seq"] - 1):
                snap = self._snapshot_unlocked()
                return q, [], snap
            missed = [e for e in self._events if e["seq"] > since]
            return q, missed, None

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers.discard(q)

    def request_approval(self, tool_name: str, args: dict[str, Any], timeout_s: int) -> bool:
        if self.cancel_event.is_set():
            return False
        req = build_approval_request(self.session_id, self.agent, tool_name, args, timeout_s=timeout_s)
        # Fail-closed if an edit preview already failed (never let user blindly approve a broken diff).
        if req.preview_error and tool_name in EDIT_TOOLS:
            self.emit(
                "notice",
                {"text": f"Blocked {tool_name} preview error: {req.preview_error}"},
            )
            return False

        with self._lock:
            self.pending_approval = req
        self.emit("approval_request", {"approval": req.to_payload()})

        try:
            while not req.event.is_set():
                if self.cancel_event.is_set():
                    req.decision = False
                    req.resolution_reason = "cancelled"
                    req.event.set()
                    break
                remaining = req.expires_at - time.time()
                if remaining <= 0:
                    req.decision = False
                    req.resolution_reason = "timeout"
                    req.event.set()
                    break
                req.event.wait(timeout=min(0.25, remaining))
        finally:
            with self._lock:
                if self.pending_approval is req:
                    self.pending_approval = None
            approved = bool(req.decision)
            reason = req.resolution_reason or ("approved" if approved else "denied")
            self.emit(
                "approval_resolved",
                {
                    "approval_id": req.approval_id,
                    "approved": approved,
                    "reason": reason,
                },
            )
        return bool(req.decision)

    def resolve_approval(self, approval_id: str, approved: bool) -> tuple[bool, str]:
        with self._lock:
            req = self.pending_approval
            if not req or req.approval_id != approval_id:
                return False, "No matching pending approval (already resolved or expired)."
            if req.event.is_set():
                return False, "Approval already resolved."
            if req.preview_error and approved:
                return False, "Cannot approve an action with a preview error."
            req.decision = bool(approved)
            req.resolution_reason = "approved" if approved else "denied"
            req.event.set()
            return True, req.resolution_reason

    def stop(self) -> None:
        self.cancel_event.set()
        self.agent.cancel_active_stream()
        with self._lock:
            req = self.pending_approval
            if req and not req.event.is_set():
                req.decision = False
                req.resolution_reason = "cancelled"
                req.event.set()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> dict[str, Any]:
        pending = self.pending_approval.to_payload() if self.pending_approval else None
        last_seq = self._seq
        running = self.running
        waiting_gpu = self.waiting_for_gpu
        streaming = self._streaming_text
        visible_msgs: list[dict[str, Any]] = []
        for m in self.agent.messages:
            role = m.get("role")
            if role == "system":
                continue
            if role == "tool":
                visible_msgs.append(
                    {
                        "role": "tool",
                        "tool_name": m.get("tool_name", ""),
                        "content": str(m.get("content") or "")[:1200],
                    }
                )
            else:
                entry: dict[str, Any] = {
                    "role": role,
                    "content": str(m.get("content") or ""),
                }
                if m.get("tool_calls"):
                    entry["tool_calls"] = [
                        (tc.get("function") or {}).get("name", "") for tc in m["tool_calls"]
                    ]
                if m.get("images"):
                    entry["image_count"] = len(m["images"])
                visible_msgs.append(entry)

        jobs = [
            {
                "pid": j.pid,
                "command": j.command,
                "finished": j.finished(),
                "exit_code": j.exit_code(),
            }
            for j in self.agent.jobs.jobs
        ]
        return {
            "session_id": self.session_id,
            "name": self.name,
            "model": self.agent.model,
            "mode": self.agent.policy.mode,
            "cwd": str(self.agent.cwd),
            "think": self.agent.think,
            "profile": self.agent.profile,
            "running": running,
            "waiting_for_gpu": waiting_gpu,
            "streaming_text": streaming,
            "pending_approval": pending,
            "last_seq": last_seq,
            "messages": visible_msgs,
            "sources": list(self.agent.last_sources),
            "todos": list(self.agent.todos.items),
            "jobs": jobs,
            "tokens": {
                "ctx_used": self.agent.estimated_ctx_tokens(),
                "ctx_max": self.agent.num_ctx,
                "session_in": self.agent.session_in_tokens,
                "session_out": self.agent.session_out_tokens,
                "turns": self.agent.session_turns,
            },
        }


def _enqueue_drop_oldest(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        pass


# --------------------------------------------------------------------------- session manager
class RemoteSessionManager:
    """Manages active + saved sessions, serialized GPU execution, and UI-neutral slash commands."""

    def __init__(
        self,
        *,
        default_model: str = "auto",
        ollama_url: str | None = None,
        fallback_url: str | None = None,
        searxng_url: str = "http://127.0.0.1:8888",
        strict_searxng: bool = False,
        num_ctx: int = 32768,
        cpu_only: bool = False,
        default_mode: str = "plan",
        allow_remote_auto: bool = False,
        approval_timeout_s: int = DEFAULT_APPROVAL_TIMEOUT_S,
        default_cwd: Path | None = None,
        sessions_dir: Path = SESSIONS_DIR,
        memory_file: Path = MEMORY_FILE,
        projects_file: Path = PROJECTS_FILE,
    ) -> None:
        primary, fallback = resolve_backend_urls(ollama_url=ollama_url, fallback_url=fallback_url)
        self.default_model = default_model
        self.ollama_url = primary
        self.fallback_url = fallback
        self.searxng_url = searxng_url
        self.strict_searxng = strict_searxng
        self.num_ctx = num_ctx
        self.cpu_only = cpu_only
        self.allow_remote_auto = allow_remote_auto
        self.allowed_modes = (
            ("plan", "ask", "accept-edits", "auto")
            if allow_remote_auto
            else ("plan", "ask", "accept-edits")
        )
        self.default_mode = default_mode if default_mode in self.allowed_modes else "plan"
        self.approval_timeout_s = max(15, min(int(approval_timeout_s), 600))
        self.default_cwd = (default_cwd or Path.cwd()).resolve()
        self.session_store = SessionStore(sessions_dir)
        self.memory_store = MemoryStore(memory_file)
        self.projects_file = projects_file

        # Colibri profiles (fast / expert servers): switchable per session, but only when the
        # server we were started on is one of them. Otherwise profiles stay off.
        self.profiles_config: dict[str, Any] = colibri_profiles.load_config()
        self.default_profile = ""
        for pname in colibri_profiles.profile_names(self.profiles_config):
            if colibri_profiles.profile_url(pname, self.profiles_config) == self.ollama_url.rstrip("/"):
                self.default_profile = pname
                break

        self._sessions: dict[str, RemoteSession] = {}
        self._lock = threading.Lock()
        self._gpu_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def profiles_enabled(self) -> bool:
        return bool(self.default_profile)

    def profile_list(self) -> list[dict[str, Any]]:
        if not self.profiles_enabled():
            return []
        out = []
        for name, p in self.profiles_config["profiles"].items():
            out.append(
                {
                    "name": name,
                    "model": str(p.get("model") or ""),
                    "description": str(p.get("description") or ""),
                    "default": name == self.default_profile,
                }
            )
        return out

    def _profile_target(self, profile: str) -> tuple[str, str]:
        """(profile name, server url) for a requested profile; the default when none or unknown."""
        if self.profiles_enabled():
            name = profile if profile in self.profiles_config["profiles"] else self.default_profile
            return name, colibri_profiles.profile_url(name, self.profiles_config) or self.ollama_url
        return "", self.ollama_url

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        with self._lock:
            for rs in self._sessions.values():
                rs.set_loop(loop)

    def _build_agent(
        self, model: str, cwd: Path, mode: str, think: bool = False, profile: str = ""
    ) -> OllamaWebAgent:
        safe_mode = mode if mode in self.allowed_modes else self.default_mode
        toolbox = WebToolbox(
            searxng_url=self.searxng_url,
            allow_ddg_fallback=not self.strict_searxng,
        )
        profile_name, url = self._profile_target(profile)
        return OllamaWebAgent(
            model=model or self.default_model,
            ollama_url=url,
            fallback_url=self.fallback_url,
            profile=profile_name,
            toolbox=toolbox,
            num_ctx=self.num_ctx,
            think=think,
            allow_actions=True,
            memory_store=self.memory_store,
            cwd=cwd,
            cpu_only=self.cpu_only,
            permission_mode=safe_mode,
            remote_mode=True,
        )

    def create_session(
        self,
        *,
        name: str = "",
        model: str = "",
        cwd: str = "",
        mode: str = "",
        think: bool = False,
        profile: str = "",
    ) -> RemoteSession:
        if profile and self.profiles_enabled() and profile not in self.profiles_config["profiles"]:
            raise HTTPException(status_code=400, detail=f"Unknown model profile '{profile}'.")
        target_cwd = self.default_cwd
        if cwd:
            cand = Path(cwd).expanduser().resolve()
            if cand.exists() and cand.is_dir():
                target_cwd = cand
            else:
                raise HTTPException(status_code=400, detail=f"Directory not found: {cand}")
        chosen_mode = mode or self.default_mode
        if chosen_mode not in self.allowed_modes:
            raise HTTPException(
                status_code=400,
                detail=f"Mode '{chosen_mode}' is not allowed remotely. Allowed: {', '.join(self.allowed_modes)}",
            )
        sid = self.session_store.make_new_id(name or "remote")
        agent = self._build_agent(
            model or self.default_model, target_cwd, chosen_mode, think=think, profile=profile
        )
        rs = RemoteSession(session_id=sid, name=name or sid, agent=agent, loop=self._loop)
        with self._lock:
            self._sessions[sid] = rs
        self._persist(rs)
        return rs

    def get_or_load_session(self, session_id: str) -> RemoteSession:
        with self._lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                return existing

        # Load exact saved session from disk
        for info in self.session_store.list_sessions():
            if info.session_id == session_id:
                data = json.loads(info.path.read_text(encoding="utf-8"))
                saved_cwd = Path(data.get("cwd") or str(self.default_cwd))
                if not saved_cwd.exists() or not saved_cwd.is_dir():
                    saved_cwd = self.default_cwd
                saved_mode = str(data.get("mode") or self.default_mode)
                if saved_mode not in self.allowed_modes:
                    saved_mode = self.default_mode
                agent = self._build_agent(
                    model=str(data.get("model") or self.default_model),
                    cwd=saved_cwd,
                    mode=saved_mode,
                    think=bool(data.get("think", False)),
                    profile=str(data.get("profile") or ""),
                )
                agent.load_session_messages(
                    data.get("messages") or [],
                    data.get("last_sources") or [],
                )
                rs = RemoteSession(
                    session_id=info.session_id,
                    name=str(data.get("name") or info.name),
                    agent=agent,
                    loop=self._loop,
                )
                with self._lock:
                    self._sessions[info.session_id] = rs
                return rs

        raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    def list_sessions(self) -> list[dict[str, Any]]:
        disk = {s.session_id: s for s in self.session_store.list_sessions()}
        with self._lock:
            active = dict(self._sessions)

        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for sid, info in disk.items():
            seen.add(sid)
            rs = active.get(sid)
            out.append(
                {
                    "session_id": sid,
                    "name": rs.name if rs else info.name,
                    "model": rs.agent.model if rs else info.model,
                    "mode": rs.agent.policy.mode if rs else self.default_mode,
                    "cwd": str(rs.agent.cwd) if rs else "",
                    "updated_at": info.updated_at,
                    "turns": info.turns,
                    "preview": info.preview,
                    "running": bool(rs and rs.running),
                    "has_pending_approval": bool(rs and rs.pending_approval is not None),
                }
            )
        for sid, rs in active.items():
            if sid not in seen:
                out.append(
                    {
                        "session_id": sid,
                        "name": rs.name,
                        "model": rs.agent.model,
                        "mode": rs.agent.policy.mode,
                        "cwd": str(rs.agent.cwd),
                        "updated_at": "",
                        "turns": rs.agent.session_turns,
                        "preview": "",
                        "running": rs.running,
                        "has_pending_approval": rs.pending_approval is not None,
                    }
                )
        return out

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            rs = self._sessions.get(session_id)
            if rs and rs.running:
                raise HTTPException(status_code=409, detail="Stop the running turn before deleting this session.")
            self._sessions.pop(session_id, None)
        removed = self.session_store.delete_exact(session_id)
        if not removed and rs is None:
            raise HTTPException(status_code=404, detail=f"Session not found: {session_id}")

    def _persist(self, rs: RemoteSession) -> None:
        self.session_store.save(
            session_id=rs.session_id,
            messages=rs.agent.messages,
            model=rs.agent.model,
            think=rs.agent.think,
            name=rs.name,
            sources=rs.agent.last_sources,
            token_stats={
                "in": rs.agent.session_in_tokens,
                "out": rs.agent.session_out_tokens,
                "turns": rs.agent.session_turns,
            },
            cwd=str(rs.agent.cwd),
            mode=rs.agent.policy.mode,
            profile=rs.agent.profile,
        )

    def update_session_settings(
        self,
        rs: RemoteSession,
        *,
        mode: str | None = None,
        model: str | None = None,
        cwd: str | None = None,
        think: bool | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        # Re-sending the profile the session already has is a no-op, so the phone can safely
        # re-assert its switch before every turn (even while a turn is still finishing).
        if profile is not None and profile == rs.agent.profile and all(
            v is None for v in (mode, model, cwd, think)
        ):
            return rs.snapshot()
        with rs._lock:
            if rs.running:
                raise HTTPException(status_code=409, detail="Cannot change settings while a turn is running.")
        if profile is not None and profile != rs.agent.profile:
            if not self.profiles_enabled():
                raise HTTPException(status_code=400, detail="Model profiles are not available on this server.")
            if profile not in self.profiles_config["profiles"]:
                raise HTTPException(status_code=400, detail=f"Unknown model profile '{profile}'.")
            name, url = self._profile_target(profile)
            if not colibri_profiles.probe(url)[0]:
                raise HTTPException(
                    status_code=503,
                    detail=f"The '{name}' Colibri server ({url}) is not running. "
                    "Start it on the PC with G:\\colibri-data\\start-colibri.ps1.",
                )
            rs.agent.use_server(url, name)
        if mode is not None:
            if mode not in self.allowed_modes:
                raise HTTPException(
                    status_code=400,
                    detail=f"Mode '{mode}' not allowed remotely. Allowed: {', '.join(self.allowed_modes)}",
                )
            rs.agent.policy.mode = mode
            rs.agent.messages[0] = {"role": "system", "content": rs.agent._system_prompt()}
        if model is not None and model.strip():
            rs.agent.set_model(model.strip())
        if cwd is not None and cwd.strip():
            ok, msg = rs.agent.set_cwd(cwd.strip(), change_process_dir=False)
            if not ok:
                raise HTTPException(status_code=400, detail=msg)
        if think is not None:
            rs.agent.think = bool(think)
        self._persist(rs)
        snap = rs.snapshot()
        rs.emit("state", {"snapshot": snap})
        return snap

    def handle_slash_command(self, rs: RemoteSession, raw: str) -> dict[str, Any]:
        """UI-neutral slash commands returning structured text + updated state."""
        try:
            parts = shlex.split(raw)
        except ValueError:
            parts = raw.split()
        cmd = (parts[0] if parts else "").lower()
        arg = raw[len(parts[0]):].strip() if parts else ""

        if cmd == "/help":
            text = (
                "Remote slash commands:\n"
                "- `/mode [plan|ask|accept-edits]` — view or change permission mode\n"
                "- `/model [name]` / `/models` — view or switch Ollama model\n"
                "- `/go [alias]` — jump to a bookmarked project\n"
                "- `/cd <folder>` — change this session's working folder\n"
                "- `/status` — Ollama, GPU, mode, cwd, and token stats\n"
                "- `/git` / `/git-all` — git status for this folder or all bookmarks\n"
                "- `/jobs` / `/kill <pid>` — list or stop tracked background jobs\n"
                "- `/todo` — show current task list\n"
                "- `/memory` — list persistent memories\n"
                "- `/think [on|off]` — toggle thinking mode\n"
                "- `/fast` / `/expert` — switch to the fast or the expert Colibri model\n"
                "- `/compact` — summarize conversation to free context\n"
                "- `/clear` — reset conversation messages"
            )
            return {"ok": True, "text": text}

        if cmd == "/mode":
            if not arg:
                return {"ok": True, "text": f"Current mode: `{rs.agent.policy.mode}` (allowed: {', '.join(self.allowed_modes)})"}
            val = arg.strip().lower()
            if val not in self.allowed_modes:
                return {"ok": False, "text": f"Mode `{val}` is not allowed remotely. Allowed: {', '.join(self.allowed_modes)}"}
            self.update_session_settings(rs, mode=val)
            return {"ok": True, "text": f"Switched mode to `{val}`."}

        if cmd == "/model":
            if not arg:
                return {"ok": True, "text": f"Current model: `{rs.agent.model}`"}
            self.update_session_settings(rs, model=arg.strip())
            return {"ok": True, "text": f"Switched model to `{rs.agent.model}`."}

        if cmd == "/models":
            try:
                models = rs.agent.list_models()
                lines = [
                    f"- `{m['name']}` ({m['size_gb']} GB)"
                    + (" [vision]" if m.get("supports_vision") else "")
                    + (" [tools]" if m.get("supports_tools") else "")
                    for m in models
                ]
                return {"ok": True, "text": "Installed Ollama models:\n" + ("\n".join(lines) or "(none)")}
            except Exception as exc:
                return {"ok": False, "text": f"Failed to list models: {exc}"}

        if cmd == "/go":
            projects = load_projects(self.projects_file)
            if not arg:
                if not projects:
                    return {"ok": True, "text": "No bookmarked projects in projects.json."}
                lines = [f"- `{k}` → `{v}`" for k, v in projects.items()]
                return {"ok": True, "text": "Bookmarked projects:\n" + "\n".join(lines)}
            alias = arg.strip()
            target = projects.get(alias)
            if not target:
                return {"ok": False, "text": f"Unknown project alias `{alias}`."}
            self.update_session_settings(rs, cwd=target)
            return {"ok": True, "text": f"Working folder set to `{rs.agent.cwd}`."}

        if cmd == "/cd":
            if not arg:
                return {"ok": True, "text": f"Current working folder: `{rs.agent.cwd}`"}
            self.update_session_settings(rs, cwd=arg.strip())
            return {"ok": True, "text": f"Working folder set to `{rs.agent.cwd}`."}

        if cmd == "/think":
            if not arg:
                val = not rs.agent.think
            else:
                val = arg.strip().lower() in ("on", "true", "1", "yes")
            self.update_session_settings(rs, think=val)
            return {"ok": True, "text": f"Thinking mode: `{'on' if val else 'off'}`."}

        if cmd == "/backend":
            sub = arg.strip()
            sub_low = sub.lower()
            if not sub:
                st = rs.agent.backend_status()
                lines = [
                    f"- **Active:** `{st['active_url']}` ({st['active_kind']}, model: `{st['active_model']}`)"
                    + (" [failover]" if st["using_fallback"] else ""),
                    f"- **Primary:** `{st['primary_url']}` — {'ONLINE' if st['primary_ok'] else 'UNREACHABLE'} ({st['primary_detail']})",
                ]
                if st["fallback_url"]:
                    lines.append(
                        f"- **Fallback:** `{st['fallback_url']}` — {'ONLINE' if st['fallback_ok'] else 'UNREACHABLE'} ({st['fallback_detail']})"
                    )
                return {"ok": True, "text": "\n".join(lines)}
            if sub_low in ("primary", "colibri", "retry", "server"):
                ok_sw, msg_sw = rs.agent.switch_to_primary()
                return {"ok": ok_sw, "text": msg_sw}
            if sub_low in ("fallback", "ollama", "local"):
                ok_sw, msg_sw = rs.agent.switch_to_fallback()
                return {"ok": ok_sw, "text": msg_sw}
            ok_sw, msg_sw = rs.agent.switch_backend_url(sub)
            return {"ok": ok_sw, "text": msg_sw}

        if cmd in ("/fast", "/expert"):
            if not self.profiles_enabled():
                return {"ok": False, "text": "Model profiles are not available on this server."}
            target = cmd[1:]
            try:
                self.update_session_settings(rs, profile=target)
            except HTTPException as exc:
                return {"ok": False, "text": str(exc.detail)}
            return {"ok": True, "text": f"Using the `{target}` model (`{rs.agent.ollama_url}`)."}

        if cmd == "/status":
            ok_ol, ol_msg = rs.agent.check_ollama()
            gpu = get_gpu_status()
            if isinstance(gpu, dict):
                gpu_line = (
                    f"{gpu.get('name', 'GPU')} ({gpu.get('memory_used_mb', '?')}/{gpu.get('memory_total_mb', '?')} MB)"
                    if gpu.get("available")
                    else "No NVIDIA GPU info"
                )
            else:
                gpu_line = str(gpu or "No GPU info").strip()
            text = (
                f"- **Host:** `{socket.gethostname()}`\n"
                f"- **Backend:** {'OK' if ok_ol else 'ERR'} — {ol_msg}\n"
                f"- **GPU:** {gpu_line}\n"
                f"- **Model:** `{rs.agent.model}` (think: `{'on' if rs.agent.think else 'off'}`)\n"
                f"- **Mode:** `{rs.agent.policy.mode}`\n"
                f"- **Working folder:** `{rs.agent.cwd}`\n"
                f"- **Context:** ~{rs.agent.estimated_ctx_tokens():,} / {rs.agent.num_ctx:,} tokens"
            )
            return {"ok": True, "text": text}

        if cmd == "/git":
            info = git_status_summary(rs.agent.cwd)
            if info.get("error"):
                return {"ok": False, "text": str(info["error"])}
            branch = ", ".join(info.get("branch_status") or [])
            changes = "\n".join(info.get("changes") or []) or "(clean)"
            return {"ok": True, "text": f"**Repo:** `{info['repo']}`\n**Branch:** `{branch}`\n```text\n{changes}\n```"}

        if cmd == "/git-all":
            projects = load_projects(self.projects_file)
            if not projects:
                return {"ok": True, "text": "No bookmarked projects."}
            lines: list[str] = []
            for alias, path_str in projects.items():
                st = git_status_for_repo(Path(path_str))
                if st.get("error"):
                    lines.append(f"- `{alias}`: {st['error']}")
                else:
                    lines.append(
                        f"- `{alias}` ({st.get('branch', '?')}): "
                        f"{st.get('dirty_count', 0)} dirty, ahead {st.get('ahead', 0)} / behind {st.get('behind', 0)}"
                    )
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "/jobs":
            if not rs.agent.jobs.jobs:
                return {"ok": True, "text": "No background jobs in this session."}
            lines = []
            for j in rs.agent.jobs.jobs:
                state = f"finished (exit {j.exit_code()})" if j.finished() else "running"
                lines.append(f"- PID `{j.pid}` [{state}]: `{j.command[:100]}`")
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "/kill":
            if not arg.isdigit():
                return {"ok": False, "text": "Usage: `/kill <pid>` (only tracked session background jobs can be stopped)."}
            pid = int(arg)
            job = rs.agent.jobs.find(pid)
            if not job:
                return {"ok": False, "text": f"Refused: PID {pid} is not a tracked background job in this session."}
            res = rs.agent.jobs.stop(pid)
            return {"ok": res.get("status") == "stopped", "text": f"Stop PID {pid}: {res.get('status')} {res.get('detail', '')}".strip()}

        if cmd == "/todo":
            rendered = rs.agent.todos.render()
            return {"ok": True, "text": rendered or "Todo list is empty."}

        if cmd == "/memory":
            items = self.memory_store.list_items()
            if not items:
                return {"ok": True, "text": "Persistent memory is empty."}
            lines = [f"{i}. [{it.get('type') or 'note'}] {it['fact']}" for i, it in enumerate(items, 1)]
            return {"ok": True, "text": "\n".join(lines)}

        if cmd == "/clear":
            with rs._lock:
                if rs.running:
                    return {"ok": False, "text": "Stop the active turn before clearing."}
            rs.agent.reset()
            self._persist(rs)
            rs.emit("state", {"snapshot": rs.snapshot()})
            return {"ok": True, "text": "Conversation cleared."}

        if cmd == "/compact":
            with rs._lock:
                if rs.running:
                    return {"ok": False, "text": "Wait for the active turn to finish before compacting."}
                if not self._gpu_lock.acquire(blocking=False):
                    return {"ok": False, "text": "Another session is currently using Ollama; try /compact after it finishes."}
                rs.running = True
            try:
                ok, summary, before, after = rs.agent.compact_history(keep_last=6)
            finally:
                with rs._lock:
                    rs.running = False
                self._gpu_lock.release()
            if not ok:
                return {"ok": False, "text": summary}
            self._persist(rs)
            rs.emit("state", {"snapshot": rs.snapshot()})
            return {"ok": True, "text": f"Compacted {before} → {after} messages.\n\n{summary}"}

        return {"ok": False, "text": f"Unknown remote slash command `{cmd}`. Try `/help`."}

    def start_turn(self, rs: RemoteSession, prompt: str, images: list[str] | None = None) -> dict[str, Any]:
        prompt = (prompt or "").strip()
        if not prompt and not images:
            raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

        if prompt.startswith("/") and not images:
            res = self.handle_slash_command(rs, prompt)
            rs.emit("command_result", {"command": prompt, **res})
            return {"kind": "command", **res, "snapshot": rs.snapshot()}

        clean_images: list[str] | None = None
        if images:
            if len(images) > MAX_IMAGES_PER_TURN:
                raise HTTPException(status_code=400, detail=f"At most {MAX_IMAGES_PER_TURN} images per message.")
            total_bytes = 0
            clean_images = []
            for raw_b64 in images:
                b64 = raw_b64.split(",", 1)[1] if "," in raw_b64 else raw_b64
                try:
                    decoded = base64.b64decode(b64, validate=True)
                except Exception:
                    raise HTTPException(status_code=400, detail="Invalid base64 image payload.")
                total_bytes += len(decoded)
                if total_bytes > MAX_TOTAL_IMAGE_BYTES:
                    raise HTTPException(status_code=413, detail="Total image payload exceeds 6 MB limit.")
                clean_images.append(b64)

        with rs._lock:
            if rs.running:
                raise HTTPException(status_code=409, detail="A turn is already running in this session.")
            rs.running = True
            rs.cancel_event.clear()
            rs._streaming_text = ""

        rs.emit("user_message", {"content": prompt, "image_count": len(clean_images or [])})

        thread = threading.Thread(
            target=self._run_turn_worker,
            args=(rs, prompt, clean_images),
            daemon=True,
        )
        thread.start()
        return {"kind": "turn_started", "session_id": rs.session_id}

    def _run_turn_worker(self, rs: RemoteSession, prompt: str, images: list[str] | None) -> None:
        acquired = False
        result = None
        err_msg = ""
        cancelled_before_gpu = False
        try:
            # Serialize GPU turns across sessions so Ollama VRAM isn't thrashed.
            if not self._gpu_lock.acquire(blocking=False):
                with rs._lock:
                    rs.waiting_for_gpu = True
                rs.emit("notice", {"text": "Waiting for another session to finish using Ollama..."})
                while not acquired:
                    if rs.cancel_event.is_set():
                        cancelled_before_gpu = True
                        return
                    acquired = self._gpu_lock.acquire(timeout=0.25)
                with rs._lock:
                    rs.waiting_for_gpu = False
            else:
                acquired = True

            def on_thinking_start(step: int) -> None:
                rs.emit("thinking", {"step": step})

            def on_token(chunk: str) -> None:
                with rs._lock:
                    rs._streaming_text += chunk
                rs.emit("token", {"chunk": chunk})

            def on_tool_start(step: int, name: str, args: dict[str, Any]) -> None:
                with rs._lock:
                    rs._streaming_text = ""
                rs.emit("tool_start", {"step": step, "name": name, "arguments": args})

            def on_tool_done(ev: ToolEvent) -> None:
                rs.emit(
                    "tool_done",
                    {
                        "step": ev.step,
                        "name": ev.name,
                        "summary": ev.summary,
                        "elapsed_s": ev.elapsed_s,
                    },
                )

            def on_approval_needed(tool_name: str, args: dict[str, Any]) -> bool:
                return rs.request_approval(tool_name, args, timeout_s=self.approval_timeout_s)

            result = rs.agent.ask(
                prompt=prompt,
                images=images,
                on_tool_start=on_tool_start,
                on_tool_done=on_tool_done,
                on_thinking_start=on_thinking_start,
                on_approval_needed=on_approval_needed,
                on_token=on_token,
                cancel_event=rs.cancel_event,
            )
            self._persist(rs)
        except Exception as exc:
            err_msg = str(exc)
        finally:
            if acquired:
                self._gpu_lock.release()
            with rs._lock:
                rs.running = False
                rs.waiting_for_gpu = False
                rs._streaming_text = ""

        # Emit final terminal event AFTER running=False and GPU lock released so snapshot has running=False.
        if cancelled_before_gpu:
            rs.emit("cancelled", {"answer": "[Stopped while waiting for GPU]", "snapshot": rs.snapshot()})
        elif err_msg:
            rs.emit("error", {"error": err_msg, "snapshot": rs.snapshot()})
        elif result is not None and result.cancelled:
            rs.emit(
                "cancelled",
                {
                    "answer": result.answer,
                    "elapsed_s": result.elapsed_s,
                    "snapshot": rs.snapshot(),
                },
            )
        elif result is not None:
            rs.emit(
                "turn_done",
                {
                    "answer": result.answer,
                    "thinking": result.thinking,
                    "sources": result.sources,
                    "elapsed_s": result.elapsed_s,
                    "model": result.model,
                    "tokens_per_sec": result.tokens_per_sec,
                    "snapshot": rs.snapshot(),
                },
            )


# --------------------------------------------------------------------------- FastAPI app factory
class LoginBody(BaseModel):
    token: str = Field(..., min_length=1, max_length=256)


class CreateSessionBody(BaseModel):
    name: str = ""
    model: str = ""
    cwd: str = ""
    mode: str = ""
    think: bool = False
    profile: str = ""


class UpdateSessionBody(BaseModel):
    mode: str | None = None
    model: str | None = None
    cwd: str | None = None
    think: bool | None = None
    profile: str | None = None


class TurnBody(BaseModel):
    prompt: str = Field(default="", max_length=64000)
    images: list[str] | None = None


class ApproveBody(BaseModel):
    approval_id: str = Field(..., min_length=1, max_length=128)
    approved: bool


def create_remote_app(
    manager: RemoteSessionManager,
    token: str,
    *,
    allowed_hosts: set[str] | None = None,
    force_secure_cookies: bool = False,
) -> FastAPI:
    auth = AuthStore(token)
    limiter = LoginRateLimiter(max_failures=5, window_s=60)
    hosts_allow = {h.strip().lower() for h in (allowed_hosts or set()) if h.strip()}

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        manager.set_loop(asyncio.get_running_loop())
        yield

    app = FastAPI(
        title="OllamaWebAgent Remote Control",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=_lifespan,
    )
    app.state.manager = manager
    app.state.auth = auth

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        host_hdr = request.headers.get("host", "")
        if not is_host_allowed(host_hdr, hosts_allow):
            return JSONResponse({"detail": "Host not allowed."}, status_code=403)

        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            origin = request.headers.get("origin")
            if not is_origin_allowed(origin, host_hdr, hosts_allow):
                return JSONResponse({"detail": "Origin not allowed."}, status_code=403)

        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data: blob:; "
            "connect-src 'self' ws: wss:; "
            "object-src 'none'; "
            "base-uri 'none'; "
            "frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    def _extract_bearer(headers: Any) -> str:
        raw = str(headers.get("authorization") or headers.get("Authorization") or "").strip()
        if raw.lower().startswith("bearer "):
            return raw[7:].strip()
        return ""

    def require_auth(request: Request) -> str:
        sid = request.cookies.get(COOKIE_NAME)
        if auth.is_valid_session(sid):
            return sid or ""
        bearer = _extract_bearer(request.headers)
        if bearer and auth.verify_token(bearer):
            return "bearer"
        raise HTTPException(status_code=401, detail="Authentication required.")

    def _is_secure_request(request: Request) -> bool:
        if force_secure_cookies:
            return True
        if request.url.scheme == "https":
            return True
        return request.headers.get("x-forwarded-proto", "").lower() == "https"

    # ---- static PWA assets ----
    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/static/app.js")
    async def app_js() -> PlainTextResponse:
        return PlainTextResponse(
            (STATIC_DIR / "app.js").read_text(encoding="utf-8"),
            media_type="application/javascript; charset=utf-8",
        )

    @app.get("/static/style.css")
    async def style_css() -> PlainTextResponse:
        return PlainTextResponse(
            (STATIC_DIR / "style.css").read_text(encoding="utf-8"),
            media_type="text/css; charset=utf-8",
        )

    @app.get("/manifest.webmanifest")
    async def manifest() -> JSONResponse:
        return JSONResponse(
            {
                "name": "OllamaWebAgent Remote",
                "short_name": "OllamaWeb",
                "start_url": "/",
                "display": "standalone",
                "background_color": "#0f1117",
                "theme_color": "#0f1117",
                "icons": [
                    {
                        "src": "/static/icon.svg",
                        "sizes": "any",
                        "type": "image/svg+xml",
                    }
                ],
            },
            media_type="application/manifest+json",
        )

    @app.get("/static/icon.svg")
    async def icon_svg() -> PlainTextResponse:
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128">'
            '<rect width="128" height="128" rx="28" fill="#181c28"/>'
            '<circle cx="64" cy="64" r="36" fill="none" stroke="#60a5fa" stroke-width="10"/>'
            '<circle cx="64" cy="64" r="12" fill="#34d399"/>'
            "</svg>"
        )
        return PlainTextResponse(svg, media_type="image/svg+xml")

    @app.get("/sw.js")
    async def service_worker() -> PlainTextResponse:
        return PlainTextResponse(
            (STATIC_DIR / "sw.js").read_text(encoding="utf-8"),
            media_type="application/javascript; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )

    # ---- public health & auth ----
    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"ok": True}

    @app.get("/api/auth/me")
    async def auth_me(request: Request) -> dict[str, Any]:
        bearer = _extract_bearer(request.headers)
        ok = auth.is_valid_session(request.cookies.get(COOKIE_NAME)) or (bool(bearer) and auth.verify_token(bearer))
        return {"authenticated": ok}

    @app.post("/api/login")
    async def login(body: LoginBody, request: Request, response: Response) -> dict[str, Any]:
        # Key rate-limiting on peer address rather than spoofable X-Forwarded-For headers.
        client_ip = request.client.host if request.client else "unknown"
        ok_rate, retry_after = limiter.check_allowed(client_ip)
        if not ok_rate:
            raise HTTPException(
                status_code=429,
                detail=f"Too many failed logins. Retry in {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
        if not auth.verify_token(body.token):
            limiter.record_failure(client_ip)
            raise HTTPException(status_code=401, detail="Invalid token.")

        limiter.clear(client_ip)
        sid = auth.issue_session()
        response.set_cookie(
            key=COOKIE_NAME,
            value=sid,
            httponly=True,
            samesite="strict",
            secure=_is_secure_request(request),
            max_age=SESSION_TTL_S,
            path="/",
        )
        return {"authenticated": True}

    @app.post("/api/logout")
    async def logout(request: Request, response: Response) -> dict[str, Any]:
        auth.revoke(request.cookies.get(COOKIE_NAME))
        response.delete_cookie(COOKIE_NAME, path="/")
        return {"authenticated": False}

    # ---- authenticated API ----
    @app.get("/api/meta")
    async def meta(request: Request) -> dict[str, Any]:
        require_auth(request)
        probe = manager._build_agent(manager.default_model, manager.default_cwd, manager.default_mode)
        models: list[dict[str, Any]] = []
        try:
            models = await asyncio.to_thread(probe.list_models)
        except Exception:
            pass
        return {
            "hostname": socket.gethostname(),
            "default_model": manager.default_model,
            "default_mode": manager.default_mode,
            "default_cwd": str(manager.default_cwd),
            "allowed_modes": list(manager.allowed_modes),
            "projects": load_projects(manager.projects_file),
            "models": models,
            "profiles": manager.profile_list(),
            "default_profile": manager.default_profile,
        }

    @app.get("/api/sessions")
    async def list_sessions(request: Request) -> dict[str, Any]:
        require_auth(request)
        return {"sessions": manager.list_sessions()}

    @app.post("/api/sessions")
    async def create_session(body: CreateSessionBody, request: Request) -> dict[str, Any]:
        require_auth(request)
        rs = manager.create_session(
            name=body.name,
            model=body.model,
            cwd=body.cwd,
            mode=body.mode,
            think=body.think,
            profile=body.profile,
        )
        return rs.snapshot()

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str, request: Request) -> dict[str, Any]:
        require_auth(request)
        rs = manager.get_or_load_session(session_id)
        return rs.snapshot()

    @app.patch("/api/sessions/{session_id}")
    async def patch_session(session_id: str, body: UpdateSessionBody, request: Request) -> dict[str, Any]:
        require_auth(request)
        rs = manager.get_or_load_session(session_id)
        return manager.update_session_settings(
            rs,
            mode=body.mode,
            model=body.model,
            cwd=body.cwd,
            think=body.think,
            profile=body.profile,
        )

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str, request: Request) -> dict[str, Any]:
        require_auth(request)
        manager.delete_session(session_id)
        return {"deleted": session_id}

    @app.post("/api/sessions/{session_id}/turn")
    async def submit_turn(session_id: str, body: TurnBody, request: Request) -> dict[str, Any]:
        require_auth(request)
        rs = manager.get_or_load_session(session_id)
        return await asyncio.to_thread(manager.start_turn, rs, body.prompt, body.images)

    @app.post("/api/sessions/{session_id}/stop")
    async def stop_turn(session_id: str, request: Request) -> dict[str, Any]:
        require_auth(request)
        rs = manager.get_or_load_session(session_id)
        rs.stop()
        return {"stopping": True}

    @app.post("/api/sessions/{session_id}/approve")
    async def approve_action(session_id: str, body: ApproveBody, request: Request) -> dict[str, Any]:
        require_auth(request)
        rs = manager.get_or_load_session(session_id)
        ok, detail = rs.resolve_approval(body.approval_id, body.approved)
        if not ok:
            raise HTTPException(status_code=409, detail=detail)
        return {"ok": True, "resolution": detail}

    # ---- WebSocket live stream with replay + heartbeats ----
    @app.websocket("/ws/sessions/{session_id}")
    async def ws_session(websocket: WebSocket, session_id: str, since: int = 0) -> None:
        host_hdr = websocket.headers.get("host", "")
        origin_hdr = websocket.headers.get("origin")
        if not is_host_allowed(host_hdr, hosts_allow) or not is_origin_allowed(origin_hdr, host_hdr, hosts_allow):
            await websocket.close(code=1008, reason="Host/Origin not allowed")
            return
        bearer = _extract_bearer(websocket.headers)
        if not auth.is_valid_session(websocket.cookies.get(COOKIE_NAME)) and not (bearer and auth.verify_token(bearer)):
            await websocket.close(code=4401, reason="Unauthorized")
            return

        try:
            rs = manager.get_or_load_session(session_id)
        except HTTPException:
            await websocket.close(code=4404, reason="Session not found")
            return

        await websocket.accept()
        q, missed, resync_snap = rs.subscribe(since=since)

        try:
            if resync_snap is not None:
                await websocket.send_json({"type": "resync", "snapshot": resync_snap})
            else:
                for ev in missed:
                    await websocket.send_json(ev)
                with rs._lock:
                    pending = rs.pending_approval.to_payload() if rs.pending_approval else None
                if pending:
                    await websocket.send_json({"type": "approval_request", "approval": pending})

            async def _sender() -> None:
                try:
                    while True:
                        try:
                            ev = await asyncio.wait_for(q.get(), timeout=20.0)
                            await websocket.send_json(ev)
                        except asyncio.TimeoutError:
                            await websocket.send_json({"type": "ping", "ts": time.time()})
                except (WebSocketDisconnect, asyncio.CancelledError):
                    return

            async def _receiver() -> None:
                try:
                    while True:
                        msg = await websocket.receive_json()
                        mtype = msg.get("type")
                        if mtype == "ping":
                            await websocket.send_json({"type": "pong", "ts": time.time()})
                        elif mtype == "stop":
                            rs.stop()
                except (WebSocketDisconnect, asyncio.CancelledError):
                    return

            send_task = asyncio.create_task(_sender())
            recv_task = asyncio.create_task(_receiver())
            done, pending_tasks = await asyncio.wait(
                {send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for t in pending_tasks:
                t.cancel()
            await asyncio.gather(*pending_tasks, return_exceptions=True)
            for t in done:
                t.exception() if not t.cancelled() else None
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            rs.unsubscribe(q)

    return app


def default_backend_url(ollama_url: str | None = None) -> tuple[str | None, str]:
    """(backend url, notice): the Colibri profile default, as in the CLI, unless a URL was given.

    An explicit URL, COLIBRI_URL or OLLAMA_HOST wins; those are left to resolve_backend_urls().
    """
    if ollama_url or os.environ.get("COLIBRI_URL") or os.environ.get("OLLAMA_HOST"):
        return ollama_url, ""
    _, url, notice = colibri_profiles.resolve()
    return url or None, notice


def run_remote_server(
    *,
    host: str = "127.0.0.1",
    port: int = DEFAULT_REMOTE_PORT,
    model: str = "auto",
    ollama_url: str | None = None,
    fallback_url: str | None = None,
    searxng_url: str = "http://127.0.0.1:8888",
    strict_searxng: bool = False,
    num_ctx: int = 32768,
    cpu_only: bool = False,
    mode: str = "plan",
    allow_remote_auto: bool = False,
    approval_timeout_s: int = DEFAULT_APPROVAL_TIMEOUT_S,
    rotate_token: bool = False,
    allowed_hosts: list[str] | None = None,
    force_secure_cookies: bool = False,
) -> int:
    import uvicorn

    token, tok_path = load_or_create_token(rotate=rotate_token)
    env_hosts = [h.strip() for h in os.environ.get("OLLAMA_WEB_ALLOWED_HOSTS", "").split(",") if h.strip()]
    host_set = set(env_hosts) | set(allowed_hosts or [])
    # Always allow local hostname and *.ts.net when accessed through Tailscale Serve.
    local_hn = socket.gethostname().strip().lower()
    if local_hn:
        host_set.add(local_hn)

    ollama_url, profile_notice = default_backend_url(ollama_url)
    if profile_notice:
        print(profile_notice)

    manager = RemoteSessionManager(
        default_model=model,
        ollama_url=ollama_url,
        fallback_url=fallback_url,
        searxng_url=searxng_url,
        strict_searxng=strict_searxng,
        num_ctx=num_ctx,
        cpu_only=cpu_only,
        default_mode=mode,
        allow_remote_auto=allow_remote_auto,
        approval_timeout_s=approval_timeout_s,
    )
    app = create_remote_app(
        manager,
        token,
        allowed_hosts=host_set,
        force_secure_cookies=force_secure_cookies,
    )

    print(f"OllamaWebAgent Remote Control listening on http://{host}:{port}")
    print(f"Mode: {manager.default_mode} | Allowed remote modes: {', '.join(manager.allowed_modes)}")
    if host_set:
        print(f"Allowed external hosts: {', '.join(sorted(host_set))}")
    if tok_path:
        print(f"Auth token saved in: {tok_path} (read this file locally to sign in; never logged to stdout)")
    else:
        print("Auth token loaded from OLLAMA_WEB_REMOTE_TOKEN")
    print("Tip: Bind stays on 127.0.0.1; expose privately via `tailscale serve` or Cloudflare Access.")

    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="ollama-web-remote",
        description="Run the OllamaWebAgent Remote Control web/PWA server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_REMOTE_PORT, help=f"Port (default: {DEFAULT_REMOTE_PORT}).")
    parser.add_argument("-m", "--model", default=os.environ.get("OLLAMA_WEB_MODEL", "auto"))
    parser.add_argument(
        "--ollama-url",
        default=None,
        help="Primary backend URL (Colibri or Ollama; defaults to COLIBRI_URL / OLLAMA_HOST / the default profile in colibri_models.json).",
    )
    parser.add_argument(
        "--fallback-url",
        default=None,
        help="Fallback backend URL if primary is unreachable (defaults to OLLAMA_FALLBACK_URL / http://127.0.0.1:11434).",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable automatic failover to local Ollama.",
    )
    parser.add_argument("--searxng-url", default=os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888"))
    parser.add_argument("--strict-searxng", action="store_true")
    parser.add_argument("--ctx", type=int, default=int(os.environ.get("OLLAMA_WEB_CTX", "32768")))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument(
        "--mode",
        choices=["plan", "ask", "accept-edits", "auto"],
        default="plan",
        help="Default permission mode for remote sessions (default: plan).",
    )
    parser.add_argument(
        "--allow-remote-auto",
        action="store_true",
        help="Allow switching remote sessions to `auto` mode (disabled by default).",
    )
    parser.add_argument(
        "--approval-timeout",
        type=int,
        default=DEFAULT_APPROVAL_TIMEOUT_S,
        help=f"Seconds before pending remote approvals auto-deny (default: {DEFAULT_APPROVAL_TIMEOUT_S}).",
    )
    parser.add_argument("--rotate-token", action="store_true", help="Generate a new remote access token.")
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Allowed Host header for reverse proxy/tunnel (repeatable, e.g. server.tail1234.ts.net or *.ts.net).",
    )
    parser.add_argument(
        "--secure-cookies",
        action="store_true",
        help="Force Secure attribute on session cookies (recommended behind HTTPS tunnels).",
    )
    args = parser.parse_args(argv)
    return run_remote_server(
        host=args.host,
        port=args.port,
        model=args.model,
        ollama_url=args.ollama_url,
        fallback_url="" if args.no_fallback else args.fallback_url,
        searxng_url=args.searxng_url,
        strict_searxng=args.strict_searxng,
        num_ctx=args.ctx,
        cpu_only=args.cpu,
        mode=args.mode,
        allow_remote_auto=args.allow_remote_auto,
        approval_timeout_s=args.approval_timeout,
        rotate_token=args.rotate_token,
        allowed_hosts=args.allowed_host,
        force_secure_cookies=args.secure_cookies,
    )


if __name__ == "__main__":
    raise SystemExit(main())
