"""Workflow extras: clipboard/browser helpers, project bookmarks, multi-repo git check, job tail/kill, and skills."""

from __future__ import annotations

import json
import re
import subprocess
import webbrowser
from pathlib import Path
from typing import Any


def copy_to_clipboard(text: str) -> tuple[bool, str]:
    """Copy UTF-8 text reliably to the Windows clipboard via PowerShell stdin."""
    if not text:
        return False, "Nothing to copy."
    try:
        proc = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-Command",
                "[Console]::InputEncoding = [System.Text.Encoding]::UTF8; $input | Out-String | Set-Clipboard",
            ],
            input=text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        if proc.returncode == 0:
            return True, f"Copied {len(text):,} chars to clipboard."
        return False, proc.stderr.strip() or f"Set-Clipboard exited with code {proc.returncode}"
    except Exception as exc:
        return False, f"Clipboard copy failed: {exc}"


def extract_code_blocks(markdown_text: str) -> list[str]:
    """Extract fenced code blocks from a markdown answer."""
    blocks = re.findall(r"```[^\n]*\n(.*?)```", markdown_text or "", flags=re.DOTALL)
    return [b.strip("\r\n") for b in blocks if b.strip()]


def open_in_browser(url: str) -> tuple[bool, str]:
    """Open URL in the default browser and copy it to the clipboard."""
    clean = (url or "").strip()
    if not clean.startswith(("http://", "https://")):
        return False, f"Invalid URL (must start with http:// or https://): {clean}"
    copy_to_clipboard(clean)
    try:
        webbrowser.open(clean)
        return True, f"Opened in browser (and copied to clipboard): {clean}"
    except Exception as exc:
        return False, f"Copied to clipboard, but failed to launch browser: {exc}"


def load_projects(projects_file: Path) -> dict[str, str]:
    try:
        if projects_file.exists():
            data = json.loads(projects_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k).lower(): str(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def save_projects(projects_file: Path, projects: dict[str, str]) -> None:
    projects_file.parent.mkdir(parents=True, exist_ok=True)
    projects_file.write_text(
        json.dumps(projects, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def git_status_for_repo(alias: str, repo_path: str) -> dict[str, Any]:
    """Inspect branch, ahead/behind, and dirty state for one repo."""
    p = Path(repo_path)
    if not p.exists():
        return {"alias": alias, "path": repo_path, "state": "MISSING", "branch": "-", "details": "Folder not found"}
    if not (p / ".git").exists():
        return {"alias": alias, "path": repo_path, "state": "NOT_GIT", "branch": "-", "details": "Not a git repository"}
    try:
        proc = subprocess.run(
            ["git", "status", "-sb"],
            cwd=str(p),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
        header = lines[0] if lines else ""
        changed = len(lines) - 1 if len(lines) > 1 else 0
        branch = header.replace("## ", "").strip()
        ahead = bool(re.search(r"ahead \d+", header))
        behind = bool(re.search(r"behind \d+", header))
        if changed == 0 and not ahead and not behind:
            state = "CLEAN"
            details = "Up to date & clean"
        else:
            parts: list[str] = []
            if changed:
                parts.append(f"{changed} uncommitted file(s)")
            if ahead:
                parts.append("unpushed commit(s)")
            if behind:
                parts.append("behind remote")
            state = "NEEDS_SYNC"
            details = ", ".join(parts)
        return {
            "alias": alias,
            "path": repo_path,
            "state": state,
            "branch": branch,
            "details": details,
        }
    except Exception as exc:
        return {"alias": alias, "path": repo_path, "state": "ERROR", "branch": "-", "details": str(exc)}


def tail_job_log(logs_dir: Path, selector: str = "", lines: int = 30) -> tuple[bool, str, str]:
    """Return (ok, title, tail_text) for a background job log by latest, 1-based index, or PID."""
    if not logs_dir.exists():
        return False, "", "No background job logs found yet."
    metas = sorted(logs_dir.glob("job_*.json"), reverse=True)
    if not metas:
        return False, "", "No background job logs found yet."

    sel = (selector or "").strip()
    chosen_meta: Path | None = None
    if not sel or sel.lower() == "latest":
        chosen_meta = metas[0]
    elif sel.isdigit():
        num = int(sel)
        # First check exact PID match
        for mf in metas:
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                if int(data.get("pid") or 0) == num:
                    chosen_meta = mf
                    break
            except Exception:
                continue
        # Otherwise treat as 1-based index from `/jobs`
        if chosen_meta is None and 1 <= num <= len(metas):
            chosen_meta = metas[num - 1]
    else:
        for mf in metas:
            if sel.lower() in mf.stem.lower():
                chosen_meta = mf
                break

    if chosen_meta is None:
        return False, "", f"No background job matched '{sel}'."

    try:
        data = json.loads(chosen_meta.read_text(encoding="utf-8"))
        log_path = Path(data.get("log_file", ""))
        pid = data.get("pid", "?")
        cmd = str(data.get("command", ""))[:60]
        if not log_path.exists():
            return False, "", f"Log file not found: {log_path}"
        all_lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        tail = "\n".join(all_lines[-max(1, min(lines, 200)) :])
        return True, f"PID {pid} | {log_path.name} | {cmd}", tail or "(log is empty so far)"
    except Exception as exc:
        return False, "", f"Failed to read job log: {exc}"


def kill_job_pid(pid: int) -> tuple[bool, str]:
    """Terminate a background process tree cleanly on Windows."""
    try:
        proc = subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        out = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode == 0:
            return True, out or f"Terminated PID {pid}."
        return False, out or f"taskkill exited with code {proc.returncode}"
    except Exception as exc:
        return False, f"Failed to stop PID {pid}: {exc}"


def _parse_skill_file(path: Path) -> tuple[str, str]:
    """Return (description, body_text) from a skill markdown file."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    desc = ""
    body = raw
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            frontmatter, body = parts[1], parts[2].strip()
            for line in frontmatter.splitlines():
                if line.strip().lower().startswith("description:"):
                    desc = line.split(":", 1)[1].strip().strip('"').strip("'")
                    break
    if not desc:
        first_line = next((ln.strip("# ").strip() for ln in body.splitlines() if ln.strip()), "")
        desc = first_line[:80]
    return desc, body


def skill_frontmatter(path: Path) -> dict[str, str]:
    """All `key: value` pairs from a skill's front-matter (e.g. description, when_to_use, args)."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    meta: dict[str, str] = {}
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            for line in parts[1].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    return meta


def list_skills(skills_dir: Path) -> list[dict[str, str]]:
    if not skills_dir.exists():
        return []
    items: list[dict[str, str]] = []
    for path in sorted(skills_dir.glob("*.md"), key=lambda p: p.stem.lower()):
        try:
            desc, _ = _parse_skill_file(path)
            meta = skill_frontmatter(path)
            items.append({"name": path.stem, "description": desc, "path": str(path),
                          "when_to_use": meta.get("when_to_use", ""), "args": meta.get("args", "")})
        except Exception:
            continue
    return items


def load_skill(skills_dir: Path, name: str) -> tuple[bool, str, str]:
    """Return (ok, skill_name, body_or_error)."""
    clean = (name or "").strip().lower().removesuffix(".md")
    if not clean or not skills_dir.exists():
        return False, clean, f"Skill '{name}' not found."
    for path in skills_dir.glob("*.md"):
        if path.stem.lower() == clean:
            _, body = _parse_skill_file(path)
            return True, path.stem, body
    return False, clean, f"Skill '{name}' not found in {skills_dir}. Run /skills to see available skills."
