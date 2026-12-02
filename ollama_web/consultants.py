"""Headless delegation helpers for enlisting Claude Code (`claude`) and Antigravity (`agy`)."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def find_claude() -> str | None:
    found = shutil.which("claude")
    if found:
        return found
    cand = Path.home() / ".local" / "bin" / "claude.exe"
    return str(cand) if cand.exists() else None


def find_antigravity() -> str | None:
    found = shutil.which("agy")
    if found:
        return found
    cand = Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.exe"
    return str(cand) if cand.exists() else None


def consult_claude(
    prompt: str,
    cwd: Path,
    mode: str = "advisory",
    model: str = "sonnet",
    timeout: int = 180,
    max_chars: int = 16000,
) -> dict[str, Any]:
    """Delegate a question or task to Claude Code CLI in non-interactive print mode."""
    claude_bin = find_claude()
    if not claude_bin:
        return {"error": "Claude Code CLI (`claude`) was not found on this machine."}

    prompt = (prompt or "").strip()
    if not prompt:
        return {"error": "Prompt for Claude Code cannot be empty."}

    mode_clean = (mode or "advisory").strip().lower()
    if mode_clean not in ("advisory", "readonly", "agent"):
        mode_clean = "advisory"

    model_clean = (model or "sonnet").strip()
    timeout = max(15, min(int(timeout or 180), 600))

    cmd = [
        claude_bin,
        "-p",
        "--model",
        model_clean,
        "--no-session-persistence",
        "--output-format",
        "text",
    ]
    if mode_clean == "advisory":
        cmd.extend(["--tools", ""])
    elif mode_clean == "readonly":
        cmd.extend(["--permission-mode", "plan"])
    elif mode_clean == "agent":
        cmd.extend(["--permission-mode", "acceptEdits"])

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0 and not out:
            return {
                "consultant": "claude",
                "mode": mode_clean,
                "model": model_clean,
                "exit_code": proc.returncode,
                "elapsed_s": elapsed,
                "error": err or f"Claude Code exited with code {proc.returncode}.",
            }
        return {
            "status": "completed",
            "consultant": "claude",
            "mode": mode_clean,
            "model": model_clean,
            "exit_code": proc.returncode,
            "elapsed_s": elapsed,
            "response": out[:max_chars],
            "truncated": len(out) > max_chars,
        }
    except subprocess.TimeoutExpired:
        return {
            "consultant": "claude",
            "mode": mode_clean,
            "error": f"Claude Code timed out after {timeout}s.",
        }
    except Exception as exc:
        return {
            "consultant": "claude",
            "mode": mode_clean,
            "error": f"Failed to invoke Claude Code: {exc}",
        }


def consult_antigravity(
    prompt: str,
    cwd: Path,
    mode: str = "plan",
    model: str = "",
    timeout: int = 180,
    max_chars: int = 16000,
) -> dict[str, Any]:
    """Delegate a question or task to Antigravity CLI (`agy`) in print mode."""
    agy_bin = find_antigravity()
    if not agy_bin:
        return {"error": "Antigravity CLI (`agy`) was not found on this machine."}

    prompt = (prompt or "").strip()
    if not prompt:
        return {"error": "Prompt for Antigravity cannot be empty."}

    mode_clean = (mode or "plan").strip().lower()
    if mode_clean not in ("plan", "auto", "accept-edits"):
        mode_clean = "plan"

    timeout = max(15, min(int(timeout or 180), 600))
    cmd = [
        agy_bin,
        "-p",
        prompt,
        "--output-format",
        "text",
        "--mode",
        mode_clean,
        "--print-timeout",
        f"{timeout}s",
    ]
    if (model or "").strip():
        cmd.extend(["--model", model.strip()])

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout + 15,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0 and not out:
            return {
                "consultant": "antigravity",
                "mode": mode_clean,
                "exit_code": proc.returncode,
                "elapsed_s": elapsed,
                "error": err or f"Antigravity exited with code {proc.returncode}.",
            }
        return {
            "status": "completed",
            "consultant": "antigravity",
            "mode": mode_clean,
            "model": model or "default",
            "exit_code": proc.returncode,
            "elapsed_s": elapsed,
            "response": out[:max_chars],
            "truncated": len(out) > max_chars,
        }
    except subprocess.TimeoutExpired:
        return {
            "consultant": "antigravity",
            "mode": mode_clean,
            "error": f"Antigravity timed out after {timeout}s.",
        }
    except Exception as exc:
        return {
            "consultant": "antigravity",
            "mode": mode_clean,
            "error": f"Failed to invoke Antigravity: {exc}",
        }
