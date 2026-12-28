"""Claude Code / Antigravity-style agent machinery for the Ollama agent.

Kept separate from agent.py so each piece stays small and testable:
  * FileTracker      - read-before-edit + stale-file protection
  * TodoList         - the model's visible multi-step plan
  * LoopGuard        - stops repeated identical calls / long error streaks
  * PermissionPolicy - plan / ask / accept-edits / auto modes + "high-stakes always asks"
  * JobManager       - background jobs with exit markers, completion notices, wait-until, chaining
  * spool_tool_output, run_post_edit_hooks, git_status_summary, shell argv helpers
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from .paths import PROJECT_ROOT

SCRATCH_DIR = PROJECT_ROOT / "scratch"
LOGS_DIR = PROJECT_ROOT / "logs"
EXIT_MARKER = "[[job-exit:"


# --------------------------------------------------------------------------- files
class FileTracker:
    """Remembers which files the model has read (and their mtime) so edits are never blind or stale."""

    def __init__(self) -> None:
        self._seen: dict[str, float] = {}

    @staticmethod
    def _key(path: Path) -> str:
        return str(path.resolve()).lower()

    def record(self, path: Path) -> None:
        try:
            self._seen[self._key(path)] = path.stat().st_mtime
        except OSError:
            pass

    def forget(self, path: Path) -> None:
        self._seen.pop(self._key(path), None)

    def check_before_write(self, path: Path) -> str | None:
        """Return an error string if writing/editing `path` would be blind or stale, else None."""
        if not path.exists():
            return None  # creating a new file is fine
        key = self._key(path)
        if key not in self._seen:
            return (
                f"You have not read {path.name} in this session. Call read_file on it first, "
                "then retry the edit with text copied exactly from what you read."
            )
        try:
            if path.stat().st_mtime > self._seen[key] + 0.5:
                return (
                    f"{path.name} changed on disk since you last read it. Read it again before editing "
                    "so you don't overwrite someone else's changes."
                )
        except OSError:
            pass
        return None


# --------------------------------------------------------------------------- undo
def _read_or_none(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


class EditHistory:
    """In-memory record of the agent's own file edits, so `/undo` can roll back one turn at a time."""

    MAX_TURNS = 50

    def __init__(self) -> None:
        self._turns: list[list[tuple[Path, bytes | None, bytes | None]]] = []

    def begin_turn(self) -> None:
        if not self._turns or self._turns[-1]:
            self._turns.append([])
            del self._turns[:-self.MAX_TURNS]

    def record(self, path: Path, before: bytes | None) -> None:
        """Call after an edit; `before` is the old content, or None if the file did not exist."""
        if not self._turns:
            self.begin_turn()
        self._turns[-1].append((path, before, _read_or_none(path)))

    def undo(self) -> tuple[list[Path], dict[Path, str]]:
        """Roll back the latest turn that changed files. Returns (restored, {skipped file: reason}).

        A file that no longer matches what the agent wrote is left alone, so later changes are never lost.
        """
        while self._turns and not self._turns[-1]:
            self._turns.pop()
        restored: list[Path] = []
        skipped: dict[Path, str] = {}
        for path, before, after in reversed(self._turns.pop() if self._turns else []):
            if path in skipped:
                continue
            try:
                if _read_or_none(path) != after:
                    skipped[path] = "changed since the edit"
                    continue
                if before is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(before)
            except OSError as exc:
                skipped[path] = str(exc)
                continue
            if path not in restored:
                restored.append(path)
        return restored, skipped


# --------------------------------------------------------------------------- todo list
VALID_TODO_STATUS = ("pending", "in_progress", "completed")


class TodoList:
    def __init__(self) -> None:
        self.items: list[dict[str, str]] = []

    def set(self, items: list[Any]) -> tuple[bool, str]:
        clean: list[dict[str, str]] = []
        for it in items or []:
            if isinstance(it, str):
                it = {"content": it, "status": "pending"}
            if not isinstance(it, dict) or not str(it.get("content", "")).strip():
                continue
            status = str(it.get("status", "pending")).strip().lower().replace(" ", "_")
            if status not in VALID_TODO_STATUS:
                status = "pending"
            clean.append({"content": str(it["content"]).strip(), "status": status})
        if not clean:
            return False, "Todo list needs at least one item with 'content'."
        if sum(1 for c in clean if c["status"] == "in_progress") > 1:
            return False, "Keep exactly one item in_progress at a time."
        self.items = clean
        return True, self.render()

    def render(self) -> str:
        if not self.items:
            return ""
        icon = {"pending": "[ ]", "in_progress": "[~]", "completed": "[x]"}
        return "\n".join(f"{icon[i['status']]} {i['content']}" for i in self.items)

    def summary(self) -> str:
        done = sum(1 for i in self.items if i["status"] == "completed")
        cur = next((i["content"] for i in self.items if i["status"] == "in_progress"), "")
        return f"{done}/{len(self.items)} done" + (f" - now: {cur}" if cur else "")


# --------------------------------------------------------------------------- loop guard
class LoopGuard:
    """Detects a model spinning: the same call 3x in a turn, or a long streak of failing calls."""

    def __init__(self, max_repeats: int = 3, max_error_streak: int = 4) -> None:
        self.max_repeats = max_repeats
        self.max_error_streak = max_error_streak
        self.reset()

    def reset(self) -> None:
        self.counts: dict[str, int] = {}
        self.error_streak = 0

    def should_block(self, name: str, args: dict[str, Any]) -> str | None:
        sig = f"{name}:{json.dumps(args, sort_keys=True, default=str)}"
        self.counts[sig] = self.counts.get(sig, 0) + 1
        if self.counts[sig] >= self.max_repeats:
            return (
                f"Blocked: this exact {name} call has now been attempted {self.counts[sig]} times this turn. "
                "Change approach (different arguments, a different tool) or stop and explain the problem."
            )
        return None

    def record_result(self, ok: bool) -> str | None:
        self.error_streak = 0 if ok else self.error_streak + 1
        if self.error_streak >= self.max_error_streak:
            return (
                f"{self.error_streak} tool calls in a row have failed. Stop retrying variations; "
                "summarize what is going wrong and ask the user how to proceed."
            )
        return None


# --------------------------------------------------------------------------- permissions
PERMISSION_MODES = ("plan", "ask", "accept-edits", "auto")
EDIT_TOOLS = {"write_file", "edit_file", "multi_edit"}

# Irreversible or outward-facing: always ask, even in auto mode.
HIGH_STAKES_PATTERNS = [
    r"\bgit\s+push\b", r"\bgit\s+reset\s+--hard\b", r"\bgit\s+clean\b", r"\bgit\s+push\s+.*--force",
    r"\bschtasks\b", r"register-scheduledtask", r"unregister-scheduledtask",
    r"\bremove-item\b", r"\brm\s", r"\brmdir\b", r"\brd\s", r"\bdel\s", r"\berase\b",
    r"\bformat-volume\b", r"(?<![-\w])format(\.com)?\s+[\"']?[a-z]:", r"\bshutdown\b", r"\brestart-computer\b", r"\bstop-computer\b",
    r"\breg\s+(delete|add)\b", r"\bset-executionpolicy\b",
    r"\b(npm|pnpm|yarn)\s+publish\b", r"\btwine\s+upload\b", r"\bdocker\s+push\b", r"\bgh\s+(pr|release|repo)\s+create\b",
    r"upload", r"\bsend-mailmessage\b", r"invoke-(webrequest|restmethod).*-method\s+(post|put|delete)",
    r"\bcurl\b.*\s-x\s*(post|put|delete)", r"\b(iex|invoke-expression)\b",
]


def is_high_stakes_command(command: str) -> bool:
    low = (command or "").lower()
    return any(re.search(p, low) for p in HIGH_STAKES_PATTERNS)


# Commands that only look at things: these never prompt in the CLI, like in Claude Code.
READ_ONLY_COMMANDS = {
    "ls", "dir", "pwd", "cat", "type", "head", "tail", "wc", "grep", "rg", "findstr", "echo", "whoami", "which",
    "get-childitem", "gci", "get-content", "gc", "get-location", "get-item", "test-path", "resolve-path",
    "get-command", "get-date", "get-process", "get-filehash", "select-string", "select-object",
    "sort-object", "group-object", "measure-object", "format-table", "format-list", "out-string",
    "write-output", "convertto-json",
}
READ_ONLY_GIT = {"status", "log", "diff", "show", "blame", "ls-files", "rev-parse", "describe", "shortlog"}
VERSION_TOOLS = {"python", "py", "node", "npm", "git", "uv", "pip", "docker", "ollama", "ffmpeg", "dotnet", "cargo"}


def is_read_only_command(command: str, shell: str = "powershell") -> bool:
    """True only when every part of the command is a known read-only program. Anything unclear is False.

    Splitting ignores quotes on purpose: a quoted separator can only add parts to check, never hide one.
    """
    cmd = re.sub(r"\s2>(&1|\$null|/dev/null)(?=\s|$|[|;])", "", (command or "").strip())
    if not cmd or re.search(r"[`$(){}<>@\r\n]", cmd) or re.search(r"[\\/]{2}", re.sub("[\"']", "", cmd)):
        return False  # substitution, script blocks, redirection, or a network path
    if (shell or "powershell").lower() == "cmd" and re.search(r"[%^!]", cmd):
        return False
    for part in re.split(r"&&|\|\||[|;]", cmd):
        if "&" in part:
            return False
        # Drop quotes/backslashes so an option can't be disguised as e.g. --out"put"
        words = re.sub(r"[\"'\\]", "", part).lower().split()
        if not words:
            return False
        first, rest = words[0], words[1:]
        if part.split()[0].lower() != first:
            return False  # quoted or path-qualified program name
        first = first.removesuffix(".exe")
        if first in VERSION_TOOLS and rest == ["--version"]:
            continue
        if first == "git":
            # git accepts shortened options, so match prefixes of --output and --ext-diff
            if not rest or rest[0] not in READ_ONLY_GIT or any(w.startswith(("--ou", "--ex")) for w in rest):
                return False
        elif first == "rg":
            if any(w.startswith(("--pre", "--hostname-bin")) for w in rest):
                return False  # these run another program
        elif first not in READ_ONLY_COMMANDS:
            return False
    return True


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


SENSITIVE_EDIT_FILENAMES = {
    "hooks.json",
    "approved_commands.json",
    ".ollama-web-remote-token",
    ".env",
    ".env.local",
    ".env.production",
}


def is_sensitive_edit_path(path: Path) -> bool:
    """Files that can trigger code execution, weaken permissions, or leak secrets."""
    resolved = path.resolve()
    name = resolved.name.lower()
    if name in SENSITIVE_EDIT_FILENAMES or name.startswith(".env."):
        return True
    parts = [p.lower() for p in resolved.parts]
    if ".git" in parts or ".ollama-web" in parts or ".ssh" in parts:
        return True
    return False


def is_secret_read_path(path: Path) -> bool:
    """Sensitive credential files blocked from remote read/grep tools."""
    resolved = path.resolve()
    name = resolved.name.lower()
    if name == ".ollama-web-remote-token":
        return True
    parts = [p.lower() for p in resolved.parts]
    if ".ssh" in parts and (
        name.startswith("id_")
        or name.endswith((".pem", ".key", ".ppk"))
        or name in ("authorized_keys", "administrators_authorized_keys")
    ):
        return True
    return False


class PermissionPolicy:
    def __init__(self, mode: str = "ask") -> None:
        self.mode = mode if mode in PERMISSION_MODES else "ask"
        # "Always for this session" answers; never saved to disk.
        self.edit_roots: set[Path] = set()
        self.session_allow: set[str] = set()

    def decide(self, name: str, args: dict[str, Any], cwd: Path, resolve) -> tuple[str, str]:
        """Return (decision, reason): 'allow' | 'ask' | 'deny'."""
        if self.mode == "plan":
            return "deny", "Plan mode is read-only. Describe the change you would make instead of making it."
        if name in ("ask_claude", "ask_antigravity"):
            return "ask", "uses cloud quota"
        if name == "generate_image" and str(args.get("backend", "auto")).strip().lower() == "agy":
            return "ask", "uses cloud quota (Antigravity image generation)"
        if name == "run_command" and is_high_stakes_command(str(args.get("command", ""))):
            return "ask", "high-stakes command (irreversible or outward-facing)"
        if name in EDIT_TOOLS:
            target = resolve(str(args.get("path", "")), cwd)
            if is_sensitive_edit_path(target):
                return "ask", "modifies sensitive config/hook/git/secret file"
            if any(_inside(target, root) for root in self.edit_roots):
                return "allow", "folder allowed for this session"
            if not _inside(target, cwd):
                return "ask", "writes outside the working folder"
            if self.mode in ("accept-edits", "auto"):
                return "allow", f"{self.mode} mode"
        if self.mode == "auto":
            return "allow", "auto mode"
        return "ask", ""


# --------------------------------------------------------------------------- shells
def shell_argv(command: str, shell: str = "powershell") -> list[str]:
    shell = (shell or "powershell").lower()
    if shell == "cmd":
        return ["cmd.exe", "/d", "/s", "/c", command]
    if shell == "bash":
        bash = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"
        return [bash, "-lc", command]
    # PowerShell: report a real exit code even when only cmdlets ran, and never treat native stderr as fatal.
    wrapped = (
        "$ErrorActionPreference='Continue'; $global:LASTEXITCODE=0; "
        f"{command}\n"
        "if (-not $?) { if ($LASTEXITCODE -eq 0) { exit 1 } }; exit $LASTEXITCODE"
    )
    return ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", wrapped]


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            return
        except Exception:
            pass
    try:
        proc.kill()
    except Exception:
        pass


def run_foreground(
    command: str,
    cwd: Path,
    shell: str = "powershell",
    timeout: int = 60,
    max_output_chars: int = 12000,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    timeout = max(5, min(int(timeout or 60), 600))
    if cancel_event and cancel_event.is_set():
        return {"status": "cancelled", "shell": shell, "command": command, "error": "Cancelled by user."}
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        proc = subprocess.Popen(
            shell_argv(command, shell),
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=flags,
        )
    except FileNotFoundError as exc:
        return {"status": "error", "error": f"Shell not found for '{shell}': {exc}"}
    except Exception as exc:  # pragma: no cover
        return {"status": "error", "error": f"Failed to run command: {exc}"}

    out_buf: list[str] = []
    err_buf: list[str] = []

    def _drain(stream: Any, target: list[str]) -> None:
        try:
            if stream is not None:
                target.append(stream.read())
        except Exception:
            pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_buf), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_buf), daemon=True)
    t_out.start()
    t_err.start()

    deadline = time.monotonic() + timeout
    cancelled = False
    timed_out = False
    while proc.poll() is None:
        if cancel_event and cancel_event.is_set():
            cancelled = True
            _kill_process_tree(proc)
            break
        if time.monotonic() >= deadline:
            timed_out = True
            _kill_process_tree(proc)
            break
        time.sleep(0.1)

    try:
        proc.wait(timeout=5)
    except Exception:
        pass
    t_out.join(timeout=2)
    t_err.join(timeout=2)

    out = "".join(out_buf).strip()
    err = "".join(err_buf).strip()
    if cancelled:
        return {
            "status": "cancelled",
            "shell": shell,
            "command": command,
            "cwd": str(cwd),
            "stdout": out[-max_output_chars:],
            "stderr": err[-max_output_chars:],
            "error": "Command cancelled by user.",
        }
    if timed_out:
        return {
            "status": "timeout",
            "shell": shell,
            "command": command,
            "error": f"Timed out after {timeout}s. For long work use background: true and wait_for_job.",
        }
    return {
        "status": "completed",
        "shell": shell,
        "command": command,
        "cwd": str(cwd),
        "exit_code": proc.returncode,
        "stdout": out[-max_output_chars:],
        "stderr": err[-max_output_chars:],
        "stdout_truncated": len(out) > max_output_chars,
        "stderr_truncated": len(err) > max_output_chars,
    }


# --------------------------------------------------------------------------- background jobs
def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _tail(path: Path, lines: int = 15) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


@dataclass
class Job:
    pid: int
    command: str
    log_file: Path
    started: float = field(default_factory=time.time)
    notified_model: bool = False
    notified_cli: bool = False

    def exit_code(self) -> int | None:
        """Exit code from the log's marker line, or None while still running/unknown."""
        try:
            text = self.log_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        idx = text.rfind(EXIT_MARKER)
        if idx < 0:
            return None
        m = re.match(r"\[\[job-exit:(-?\d*)\]\]", text[idx:])
        return int(m.group(1)) if m and m.group(1) else 0

    def finished(self) -> bool:
        return self.exit_code() is not None or not _pid_alive(self.pid)


class JobManager:
    """Detached background jobs that survive the CLI, with exit markers so completion is detectable."""

    def __init__(self, logs_dir: Path = LOGS_DIR) -> None:
        self.logs_dir = logs_dir
        self.jobs: list[Job] = []

    def start(self, command: str, cwd: Path, shell: str = "powershell", after_pid: int | None = None) -> dict[str, Any]:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        log_file = self.logs_dir / f"job_{stamp}.log"
        shell = (shell or "powershell").lower()
        ext = {"bash": ".sh", "cmd": ".cmd"}.get(shell, ".ps1")
        script = SCRATCH_DIR / f"job_{stamp}{ext}"
        script.write_text(command + "\n", encoding="utf-8")
        if shell == "bash":
            bash = shutil.which("bash") or r"C:\Program Files\Git\bin\bash.exe"
            run_line = f"& '{bash}' '{script.as_posix()}'"
        elif shell == "cmd":
            run_line = f"& cmd.exe /d /c '{script}'"
        else:
            run_line = f"& powershell.exe -NoProfile -ExecutionPolicy Bypass -File '{script}'"
        wait_line = f"Wait-Process -Id {int(after_pid)} -ErrorAction SilentlyContinue; " if after_pid else ""
        launcher = f"{wait_line}{run_line}; Write-Output \"{EXIT_MARKER}$LASTEXITCODE]]\""
        flags = 0
        if os.name == "nt":
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            with log_file.open("w", encoding="utf-8", errors="replace") as fh:
                proc = subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", launcher],
                                        cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT,
                                        creationflags=flags)
        except Exception as exc:
            return {"status": "error", "error": f"Failed to start background job: {exc}"}
        (self.logs_dir / f"job_{stamp}.json").write_text(json.dumps({
            "pid": proc.pid, "command": command, "cwd": str(cwd), "shell": shell, "log_file": str(log_file),
            "after_pid": after_pid, "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }, indent=2) + "\n", encoding="utf-8")
        self.jobs.append(Job(pid=proc.pid, command=command, log_file=log_file))
        return {"status": "started_in_background", "pid": proc.pid, "log_file": str(log_file), "shell": shell,
                "waits_for_pid": after_pid,
                "note": "You will get an automated notice when it finishes. Use wait_for_job to block until "
                        "a log pattern appears or it exits; keep doing other work meanwhile."}

    def find(self, selector: str | int | None) -> Job | None:
        if not self.jobs:
            return None
        if selector in (None, "", "latest", "last"):
            return self.jobs[-1]
        try:
            pid = int(selector)
            return next((j for j in self.jobs if j.pid == pid), None)
        except (TypeError, ValueError):
            return None

    def wait(
        self,
        selector: str | int | None,
        until: str = "",
        timeout: int = 300,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        job = self.find(selector)
        if not job:
            return {"error": "No background job found with that PID in this session."}
        timeout = max(5, min(int(timeout or 300), 1800))
        pattern = re.compile(until) if until else None
        deadline = time.time() + timeout
        while time.time() < deadline:
            if cancel_event and cancel_event.is_set():
                return {"status": "cancelled", "pid": job.pid, "tail": _tail(job.log_file), "error": "Cancelled by user."}
            text = ""
            try:
                text = job.log_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
            if pattern and pattern.search(text):
                return {"status": "pattern_found", "pid": job.pid, "pattern": until, "tail": _tail(job.log_file)}
            if job.finished():
                job.notified_model = True
                return {"status": "finished", "pid": job.pid, "exit_code": job.exit_code(), "tail": _tail(job.log_file)}
            if cancel_event:
                if cancel_event.wait(timeout=2.0):
                    return {"status": "cancelled", "pid": job.pid, "tail": _tail(job.log_file), "error": "Cancelled by user."}
            else:
                time.sleep(2)
        return {"status": "still_running", "pid": job.pid, "waited_seconds": timeout, "tail": _tail(job.log_file)}

    def stop(self, pid: int) -> dict[str, Any]:
        try:
            proc = subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, text=True)
            ok = proc.returncode == 0
            return {"status": "stopped" if ok else "error", "pid": pid,
                    "detail": (proc.stdout or proc.stderr or "").strip()[:400]}
        except Exception as exc:
            return {"status": "error", "error": str(exc)}

    def poll_finished(self, consumer: str = "model") -> list[str]:
        """Return one notice per job that finished since this consumer was last told."""
        notes: list[str] = []
        for job in self.jobs:
            flag = "notified_model" if consumer == "model" else "notified_cli"
            if getattr(job, flag) or not job.finished():
                continue
            setattr(job, flag, True)
            code = job.exit_code()
            mins = (time.time() - job.started) / 60
            notes.append(
                f"Background job PID {job.pid} finished (exit code {code if code is not None else 'unknown'}, "
                f"{mins:.1f} min): {job.command[:120]}\nLast lines:\n{_tail(job.log_file, 8)}"
            )
        return notes


# --------------------------------------------------------------------------- big outputs
def spool_tool_output(name: str, payload: dict[str, Any], limit: int = 12000) -> str:
    """JSON for the model; huge results are saved to scratch/ and replaced by head/tail + a path."""
    text = json.dumps(payload, ensure_ascii=False)
    if len(text) <= limit:
        return text
    out_dir = SCRATCH_DIR / "tool_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{name}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return json.dumps({
        "truncated": True, "full_output_saved_to": str(path), "total_chars": len(text),
        "head": text[: limit // 2], "tail": text[-limit // 4:],
        "note": "Output was large. Read more of it with read_file(path, start_line, end_line) if you need it.",
    }, ensure_ascii=False)


# --------------------------------------------------------------------------- post-edit hooks
DEFAULT_HOOKS = [{"glob": "*.py", "command": "python -m py_compile \"{file}\"", "timeout": 60}]


def _git_root(cwd: Path) -> Path:
    cur = cwd.resolve()
    for p in [cur, *cur.parents]:
        if (p / ".git").exists():
            return p
    return cur


def load_hooks(cwd: Path) -> list[dict[str, Any]]:
    """Hooks from <repo>/.ollama-web/hooks.json, then the agent's own hooks.json, then built-in defaults.

    Format: {"post_edit": [{"glob": "*.ts", "command": "npx tsc --noEmit -p .", "timeout": 180}]}
    `{file}` is replaced with the edited file's path. Commands run in the repo root (PowerShell).
    """
    hooks: list[dict[str, Any]] = []
    for f in (_git_root(cwd) / ".ollama-web" / "hooks.json", PROJECT_ROOT / "hooks.json"):
        if f.exists():
            try:
                hooks.extend(json.loads(f.read_text(encoding="utf-8")).get("post_edit", []))
            except Exception:
                pass
    return hooks or DEFAULT_HOOKS


def run_post_edit_hooks(path: Path, cwd: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if path.suffix.lower() == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
            results.append({"check": "json syntax", "ok": True})
        except Exception as exc:
            results.append({"check": "json syntax", "ok": False, "output": str(exc)[:800]})
    root = _git_root(cwd)
    for h in load_hooks(cwd):
        if not fnmatch.fnmatch(path.name.lower(), str(h.get("glob", "")).lower()):
            continue
        cmd = str(h.get("command", "")).replace("{file}", str(path))
        r = run_foreground(cmd, root, "powershell", int(h.get("timeout", 120)), max_output_chars=3000)
        ok = r.get("exit_code") == 0
        results.append({"check": cmd, "ok": ok, "output": "" if ok else (r.get("stdout", "") + "\n" + r.get("stderr", "")).strip()[-1500:]})
    return results


# --------------------------------------------------------------------------- git
def git_status_summary(cwd: Path) -> dict[str, Any]:
    root = _git_root(cwd)
    if not (root / ".git").exists():
        return {"error": f"{cwd} is not inside a git repository."}

    def git(*a: str) -> str:
        p = subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True, encoding="utf-8", errors="replace")
        return (p.stdout or p.stderr or "").strip()

    return {
        "repo": str(root),
        "branch_status": git("status", "-sb").splitlines()[:1],
        "changes": git("status", "--short").splitlines()[:60],
        "diff_stat": git("diff", "--stat").splitlines()[-15:],
        "last_commits": git("log", "--oneline", "-5").splitlines(),
        "reminder": "Never commit or push unless the user asked for it.",
    }
