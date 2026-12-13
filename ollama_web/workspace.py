"""Workspace tools: file read/write/edit/grep/list, PDF extraction, project context, and vision images."""

from __future__ import annotations

import base64
import difflib
import io
import os
import re
from pathlib import Path
from typing import Any, Callable

IGNORED_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
    ".next",
    ".qwen_lines",
}

PROJECT_CONTEXT_FILES = ("AGENTS.md", "CLAUDE.md", "GEMINI.md")


def resolve_path(path_str: str, cwd: Path) -> Path:
    p = Path((path_str or ".").strip()).expanduser()
    if not p.is_absolute():
        p = cwd / p
    return p.resolve()


def extract_pdf_text_from_bytes(raw_bytes: bytes, max_chars: int = 16000) -> tuple[str, int, bool]:
    """Extract page-numbered text from PDF bytes. Returns (text, page_count, truncated)."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(raw_bytes))
    num_pages = len(reader.pages)
    chunks: list[str] = []
    total = 0
    truncated = False

    for idx, page in enumerate(reader.pages, 1):
        try:
            txt = (page.extract_text() or "").strip()
        except Exception:
            txt = ""
        if not txt:
            continue
        header = f"--- Page {idx}/{num_pages} ---\n"
        piece = header + txt + "\n\n"
        if total + len(piece) > max_chars:
            remaining = max(0, max_chars - total)
            if remaining > 50:
                chunks.append(piece[:remaining])
            truncated = True
            break
        chunks.append(piece)
        total += len(piece)

    return "".join(chunks).strip(), num_pages, truncated


def read_file_tool(
    path: str,
    cwd: Path,
    start_line: int = 1,
    end_line: int = 250,
    max_chars: int = 16000,
) -> dict[str, Any]:
    """Read a local text file with line numbers, or extract text from a local PDF."""
    target = resolve_path(path, cwd)
    if not target.exists():
        return {"path": str(target), "error": f"File not found: {target}"}
    if target.is_dir():
        return {"path": str(target), "error": f"Path is a directory (use list_files instead): {target}"}

    if target.suffix.lower() == ".pdf":
        try:
            text, pages, truncated = extract_pdf_text_from_bytes(
                target.read_bytes(), max_chars=max_chars
            )
            return {
                "path": str(target),
                "type": "pdf",
                "pages": pages,
                "content": text or "(No selectable text found in PDF; it may be scanned images.)",
                "truncated": truncated,
            }
        except Exception as exc:
            return {"path": str(target), "error": f"Failed to read PDF: {exc}"}

    try:
        raw = target.read_bytes()
        if b"\x00" in raw[:4096]:
            return {
                "path": str(target),
                "error": f"File appears to be binary ({len(raw):,} bytes).",
            }
        lines = raw.decode("utf-8", errors="replace").splitlines()
    except Exception as exc:
        return {"path": str(target), "error": f"Failed to read file: {exc}"}

    total_lines = len(lines)
    s = max(1, int(start_line or 1))
    e = max(s, int(end_line or (s + 249)))
    selected = lines[s - 1 : e]
    numbered = "\n".join(f"{idx}: {line}" for idx, line in enumerate(selected, s))

    truncated = e < total_lines or len(numbered) > max_chars
    if len(numbered) > max_chars:
        numbered = numbered[:max_chars] + "\n... [truncated]"

    return {
        "path": str(target),
        "total_lines": total_lines,
        "showing": f"{s}-{min(e, total_lines)}",
        "truncated": truncated,
        "content": numbered,
    }


def list_files_tool(
    path: str = ".",
    cwd: Path | None = None,
    pattern: str = "*",
    recursive: bool = False,
    max_results: int = 100,
) -> dict[str, Any]:
    """List files and subdirectories in a folder (skipping venv/node_modules/.git)."""
    base_cwd = cwd or Path.cwd()
    target = resolve_path(path, base_cwd)
    if not target.exists():
        return {"path": str(target), "error": f"Directory not found: {target}"}
    if not target.is_dir():
        return {"path": str(target), "error": f"Not a directory: {target}"}

    max_results = max(1, min(int(max_results or 100), 300))
    pat = (pattern or "*").strip()
    entries: list[str] = []
    truncated = False

    if not recursive:
        try:
            for item in sorted(target.glob(pat), key=lambda p: (not p.is_dir(), p.name.lower())):
                if item.name in IGNORED_DIRS:
                    continue
                rel = item.name + ("/" if item.is_dir() else "")
                entries.append(rel)
                if len(entries) >= max_results:
                    truncated = True
                    break
        except Exception as exc:
            return {"path": str(target), "error": f"Failed to list directory: {exc}"}
    else:
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            root_path = Path(root)
            for fname in sorted(files):
                fpath = root_path / fname
                if pat != "*" and not fpath.match(pat):
                    continue
                entries.append(str(fpath.relative_to(target)).replace("\\", "/"))
                if len(entries) >= max_results:
                    truncated = True
                    break
            if truncated:
                break

    return {
        "path": str(target),
        "count": len(entries),
        "truncated": truncated,
        "entries": entries,
    }


def grep_files_tool(
    pattern: str,
    path: str = ".",
    cwd: Path | None = None,
    file_glob: str = "*",
    case_sensitive: bool = False,
    max_matches: int = 60,
    skip_path: Callable[[Path], bool] | None = None,
) -> dict[str, Any]:
    """Search for text/regex across files in a directory."""
    if not (pattern or "").strip():
        return {"error": "Search pattern cannot be empty."}

    base_cwd = cwd or Path.cwd()
    target = resolve_path(path, base_cwd)
    if not target.exists():
        return {"path": str(target), "error": f"Path not found: {target}"}

    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(pattern, flags)
    except re.error:
        regex = re.compile(re.escape(pattern), flags)

    max_matches = max(1, min(int(max_matches or 60), 150))
    matches: list[dict[str, Any]] = []
    truncated = False

    files_to_scan: list[Path] = []
    if target.is_file():
        files_to_scan.append(target)
    else:
        for root, dirs, files in os.walk(target):
            dirs[:] = sorted(d for d in dirs if d not in IGNORED_DIRS)
            root_path = Path(root)
            for fname in sorted(files):
                fpath = root_path / fname
                if file_glob and file_glob != "*" and not fpath.match(file_glob):
                    continue
                files_to_scan.append(fpath)

    for fpath in files_to_scan:
        if skip_path and skip_path(fpath):
            continue
        try:
            if fpath.stat().st_size > 2 * 1024 * 1024:
                continue
            raw = fpath.read_bytes()
            if b"\x00" in raw[:2048]:
                continue
            text = raw.decode("utf-8", errors="replace")
        except Exception:
            continue

        rel = (
            str(fpath.relative_to(target)).replace("\\", "/")
            if target.is_dir()
            else fpath.name
        )
        for line_no, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                matches.append(
                    {
                        "file": rel,
                        "line": line_no,
                        "text": line.strip()[:220],
                    }
                )
                if len(matches) >= max_matches:
                    truncated = True
                    break
        if truncated:
            break

    return {
        "path": str(target),
        "pattern": pattern,
        "match_count": len(matches),
        "truncated": truncated,
        "matches": matches,
    }


def make_unified_diff(old_text: str, new_text: str, label: str, max_lines: int = 80) -> str:
    diff_lines = list(
        difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
            lineterm="",
            n=2,
        )
    )
    if not diff_lines:
        return "(no changes)"
    if max_lines > 0 and len(diff_lines) > max_lines:
        extra = len(diff_lines) - max_lines
        diff_lines = diff_lines[:max_lines] + [f"... (+{extra} more diff lines)"]
    return "\n".join(diff_lines)


def preview_write_file(
    path: str,
    content: str,
    cwd: Path,
    max_lines: int = 80,
) -> tuple[Path, bool, str]:
    """Return (resolved_path, existed, diff_or_preview_text). Pass max_lines=0 for full untruncated preview."""
    target = resolve_path(path, cwd)
    if target.exists() and target.is_file():
        try:
            old = target.read_text(encoding="utf-8", errors="replace")
        except Exception:
            old = ""
        return target, True, make_unified_diff(old, content, target.name, max_lines=max_lines)
    lines = content.splitlines()
    limit = 40 if max_lines == 80 else max_lines
    if limit > 0 and len(lines) > limit:
        preview = "\n".join(f"+{line}" for line in lines[:limit])
        preview += f"\n... (+{len(lines) - limit} more lines)"
    else:
        preview = "\n".join(f"+{line}" for line in lines)
    return target, False, preview


def write_file_tool(path: str, content: str, cwd: Path) -> dict[str, Any]:
    target = resolve_path(path, cwd)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        existed = target.exists()
        target.write_text(content, encoding="utf-8")
        return {
            "status": "overwritten" if existed else "created",
            "path": str(target),
            "bytes": len(content.encode("utf-8")),
            "lines": len(content.splitlines()),
        }
    except Exception as exc:
        return {"path": str(target), "error": f"Failed to write file: {exc}"}


def _apply_edits(old: str, edits: list[dict[str, Any]]) -> tuple[str, int, str]:
    """Apply edits in order. Each target must occur exactly once unless replace_all is set.

    Returns (new_text, total_replacements, error). On any error nothing should be written.
    """
    new = old
    total = 0
    for i, e in enumerate(edits, 1):
        target = str(e.get("target", ""))
        replacement = str(e.get("replacement", ""))
        replace_all = bool(e.get("replace_all", False))
        label = f"Edit {i}: " if len(edits) > 1 else ""
        if not target:
            return old, 0, f"{label}target text cannot be empty."
        if target == replacement:
            return old, 0, f"{label}target and replacement are identical."
        count = new.count(target)
        if count == 0:
            return old, 0, (
                f"{label}target text not found. Copy it exactly from read_file output "
                "(without the line-number prefix), including whitespace."
            )
        if count > 1 and not replace_all:
            return old, 0, (
                f"{label}target text appears {count} times. Include more surrounding lines so it is unique, "
                "or set replace_all: true to change every occurrence."
            )
        new = new.replace(target, replacement) if replace_all else new.replace(target, replacement, 1)
        total += count if replace_all else 1
    return new, total, ""


def preview_edit_file(
    path: str,
    target_text: str,
    replacement: str,
    cwd: Path,
    replace_all: bool = False,
    edits: list[dict[str, Any]] | None = None,
    max_lines: int = 80,
) -> tuple[Path, int, str, str]:
    """Return (resolved_path, replacements, diff_text, error_msg). Pass `edits` for a multi-edit."""
    fpath = resolve_path(path, cwd)
    if not fpath.exists() or not fpath.is_file():
        return fpath, 0, "", f"File not found: {fpath}"
    try:
        old = fpath.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return fpath, 0, "", f"Failed to read file: {exc}"
    plan = edits if edits is not None else [{"target": target_text, "replacement": replacement, "replace_all": replace_all}]
    if not plan:
        return fpath, 0, "", "No edits given."
    new, count, err = _apply_edits(old, plan)
    if err:
        return fpath, 0, "", err
    return fpath, count, make_unified_diff(old, new, fpath.name, max_lines=max_lines), ""


def edit_file_tool(
    path: str,
    target_text: str,
    replacement: str,
    cwd: Path,
    replace_all: bool = False,
    edits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exact-string edit (or an all-or-nothing list of edits). Fails instead of guessing on ambiguity."""
    fpath = resolve_path(path, cwd)
    if not fpath.exists() or not fpath.is_file():
        return {"path": str(fpath), "error": f"File not found: {fpath}"}
    try:
        old = fpath.read_text(encoding="utf-8", errors="replace")
        plan = edits if edits is not None else [{"target": target_text, "replacement": replacement, "replace_all": replace_all}]
        new, count, err = _apply_edits(old, plan)
        if err:
            return {"path": str(fpath), "error": err}
        fpath.write_text(new, encoding="utf-8")
        return {
            "status": "edited",
            "path": str(fpath),
            "replacements": count,
            "edits_applied": len(plan),
        }
    except Exception as exc:
        return {"path": str(fpath), "error": f"Failed to edit file: {exc}"}


def load_project_context(cwd: Path, max_chars: int = 6000) -> tuple[list[Path], str]:
    """Discover AGENTS.md / CLAUDE.md / GEMINI.md in cwd (or git root) and format for system prompt."""
    search_dirs: list[Path] = [cwd.resolve()]
    # Also check nearest git root up to 4 levels up
    cur = cwd.resolve()
    for _ in range(4):
        if (cur / ".git").exists():
            if cur not in search_dirs:
                search_dirs.append(cur)
            break
        if cur.parent == cur:
            break
        cur = cur.parent

    found: list[Path] = []
    seen: set[Path] = set()
    for d in search_dirs:
        for fname in PROJECT_CONTEXT_FILES:
            cand = d / fname
            if cand.exists() and cand.is_file() and cand.resolve() not in seen:
                seen.add(cand.resolve())
                found.append(cand.resolve())

    if not found:
        return [], ""

    parts: list[str] = []
    remaining = max_chars
    for fpath in found:
        try:
            text = fpath.read_text(encoding="utf-8", errors="replace").strip()
        except Exception:
            continue
        if not text:
            continue
        header = f"### Project context ({fpath.name}):\n"
        chunk = header + text
        if len(chunk) > remaining:
            chunk = chunk[: max(200, remaining - 30)] + "\n... [truncated]"
        parts.append(chunk)
        remaining -= len(chunk)
        if remaining <= 200:
            break

    if not parts:
        return [], ""

    block = "\n" + "\n\n".join(parts) + "\n"
    return found, block


def encode_image_file(path: str, cwd: Path, max_dim: int = 1600) -> tuple[str, str]:
    """Load and resize (if needed) an image file into base64 PNG for Ollama vision."""
    from PIL import Image

    target = resolve_path(path, cwd)
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Image not found: {target}")

    with Image.open(target) as img:
        return _pil_to_base64(img, label=target.name, max_dim=max_dim)


def grab_clipboard_image(max_dim: int = 1600) -> tuple[str, str]:
    """Grab an image from the Windows clipboard and return (base64_str, description)."""
    from PIL import Image, ImageGrab

    clip = ImageGrab.grabclipboard()
    if clip is None:
        raise ValueError("No image found in your clipboard. Take a screenshot (Win+Shift+S) or copy an image first.")
    if isinstance(clip, list):
        # User copied an image file in Explorer
        for item in clip:
            p = Path(item)
            if p.exists() and p.is_file():
                with Image.open(p) as img:
                    return _pil_to_base64(img, label=p.name, max_dim=max_dim)
        raise ValueError("Clipboard contains file paths, but none were readable image files.")
    return _pil_to_base64(clip, label="clipboard screenshot", max_dim=max_dim)


def _pil_to_base64(img: Any, label: str, max_dim: int = 1600) -> tuple[str, str]:
    from PIL import Image

    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_dim:
        rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    nw, nh = rgb.size
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    kb = len(buf.getvalue()) / 1024
    return b64, f"{label} ({nw}x{nh}, {kb:.0f} KB)"
