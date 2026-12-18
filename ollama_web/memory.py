"""Persistent conversation sessions and cross-session long-term memory."""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", (text or "").strip().lower()).strip("-_")
    return (slug[:max_len].strip("-_")) or "chat"


def _compact_messages_for_storage(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip ephemeral system prompt and compact huge raw tool outputs before saving."""
    saved: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role")
        if role == "system":
            continue
        if role == "tool":
            # Keep a compact summary of tool output so resumed sessions stay fast & within context
            content = str(msg.get("content") or "")
            if len(content) > 1500:
                try:
                    parsed = json.loads(content)
                    if isinstance(parsed, dict) and "content" in parsed and isinstance(parsed["content"], str):
                        parsed = dict(parsed)
                        parsed["content"] = parsed["content"][:1000] + "\n... [compacted in saved session]"
                        content = json.dumps(parsed, ensure_ascii=False)
                    else:
                        content = content[:1500] + "... [compacted]"
                except Exception:
                    content = content[:1500] + "... [compacted]"
            saved.append(
                {
                    "role": "tool",
                    "tool_name": msg.get("tool_name", ""),
                    "content": content,
                }
            )
            continue

        content_val = msg.get("content") or ""
        if msg.get("images"):
            img_n = len(msg["images"])
            content_val = f"[{img_n} image(s) attached]\n{content_val}".strip()
        entry: dict[str, Any] = {
            "role": role,
            "content": content_val,
        }
        if msg.get("tool_calls"):
            entry["tool_calls"] = msg["tool_calls"]
        saved.append(entry)
    return saved


@dataclass
class SessionInfo:
    session_id: str
    name: str
    model: str
    updated_at: str
    created_at: str
    turns: int
    preview: str
    path: Path


class SessionStore:
    """Saves, lists, loads, renames, and deletes JSON conversation sessions."""

    def __init__(self, sessions_dir: Path) -> None:
        self.sessions_dir = sessions_dir
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _atomic_write_text(self, path: Path, content: str) -> None:
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_text(content, encoding="utf-8")
        try:
            for attempt in range(4):
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 3:
                        raise
                    time.sleep(0.05 * (attempt + 1))
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _path_for(self, session_id: str) -> Path:
        safe = _slugify(session_id, max_len=80)
        return self.sessions_dir / f"{safe}.json"

    def make_new_id(self, first_prompt: str = "") -> str:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug = _slugify(first_prompt, max_len=28) if first_prompt else "chat"
        return f"{stamp}-{slug}"

    def save(
        self,
        session_id: str,
        messages: list[dict[str, Any]],
        model: str,
        think: bool = False,
        name: str = "",
        sources: list[dict[str, str]] | None = None,
        created_at: str = "",
        token_stats: dict[str, Any] | None = None,
        cwd: str = "",
        mode: str = "",
        profile: str = "",
    ) -> Path:
        compact = _compact_messages_for_storage(messages)
        user_msgs = [m.get("content", "") for m in compact if m.get("role") == "user" and m.get("content")]
        preview = re.sub(r"\s+", " ", (user_msgs[0] if user_msgs else "")).strip()[:80]
        now = _now_iso()
        path = self._path_for(session_id)

        with self._lock:
            if not created_at and path.exists():
                try:
                    old = json.loads(path.read_text(encoding="utf-8"))
                    created_at = old.get("created_at", now)
                    if not name:
                        name = old.get("name", "")
                    if not cwd:
                        cwd = str(old.get("cwd") or "")
                    if not mode:
                        mode = str(old.get("mode") or "")
                except Exception:
                    pass

            payload = {
                "session_id": session_id,
                "name": name or session_id,
                "model": model,
                "think": think,
                "cwd": cwd,
                "mode": mode,
                **({"profile": profile} if profile else {}),
                "created_at": created_at or now,
                "updated_at": now,
                "turns": len(user_msgs),
                "preview": preview,
                "last_sources": sources or [],
                "token_stats": token_stats or {},
                "messages": compact,
            }
            self._atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            return path

    def rename_or_save_as(
        self,
        old_session_id: str | None,
        new_name: str,
        messages: list[dict[str, Any]],
        model: str,
        think: bool = False,
        sources: list[dict[str, str]] | None = None,
        token_stats: dict[str, Any] | None = None,
    ) -> tuple[str, Path]:
        new_id = _slugify(new_name, max_len=64)
        created_at = ""
        if old_session_id and old_session_id != new_id:
            old_path = self._path_for(old_session_id)
            if old_path.exists():
                try:
                    old_data = json.loads(old_path.read_text(encoding="utf-8"))
                    created_at = old_data.get("created_at", "")
                except Exception:
                    pass
                try:
                    old_path.unlink()
                except Exception:
                    pass
        path = self.save(
            session_id=new_id,
            messages=messages,
            model=model,
            think=think,
            name=new_name.strip() or new_id,
            sources=sources,
            created_at=created_at,
            token_stats=token_stats,
        )
        return new_id, path

    def list_sessions(self) -> list[SessionInfo]:
        items: list[SessionInfo] = []
        for path in self.sessions_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items.append(
                    SessionInfo(
                        session_id=str(data.get("session_id") or path.stem),
                        name=str(data.get("name") or path.stem),
                        model=str(data.get("model") or ""),
                        updated_at=str(data.get("updated_at") or ""),
                        created_at=str(data.get("created_at") or ""),
                        turns=int(data.get("turns") or 0),
                        preview=str(data.get("preview") or ""),
                        path=path,
                    )
                )
            except Exception:
                continue
        items.sort(key=lambda s: s.updated_at, reverse=True)
        return items

    def resolve(self, selector: str = "") -> SessionInfo | None:
        """Resolve a session by latest (empty), 1-based index, exact name/id, or substring."""
        sessions = self.list_sessions()
        if not sessions:
            return None
        sel = (selector or "").strip()
        if not sel or sel.lower() == "latest":
            return sessions[0]
        if sel.isdigit():
            idx = int(sel)
            if 1 <= idx <= len(sessions):
                return sessions[idx - 1]
        sel_low = sel.lower()
        for s in sessions:
            if s.session_id.lower() == sel_low or s.name.lower() == sel_low:
                return s
        for s in sessions:
            if sel_low in s.session_id.lower() or sel_low in s.name.lower():
                return s
        return None

    def load(self, selector: str = "") -> dict[str, Any] | None:
        info = self.resolve(selector)
        if not info or not info.path.exists():
            return None
        return json.loads(info.path.read_text(encoding="utf-8"))

    def delete(self, selector: str) -> SessionInfo | None:
        info = self.resolve(selector)
        if not info:
            return None
        with self._lock:
            if info.path.exists():
                info.path.unlink()
        return info

    def delete_exact(self, session_id: str) -> SessionInfo | None:
        """Delete only an exact session_id match (never index or substring)."""
        sid = (session_id or "").strip()
        if not sid:
            return None
        with self._lock:
            for s in self.list_sessions():
                if s.session_id == sid:
                    if s.path.exists():
                        s.path.unlink()
                    return s
        return None


class MemoryStore:
    """Cross-session persistent user memory facts saved in memory.json."""

    def __init__(self, memory_file: Path) -> None:
        self.memory_file = memory_file

    def list_items(self) -> list[dict[str, str]]:
        if not self.memory_file.exists():
            return []
        try:
            data = json.loads(self.memory_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [
                    {
                        "fact": str(item.get("fact", "")),
                        "saved_at": str(item.get("saved_at", "")),
                        "type": str(item.get("type", "")),
                        "why": str(item.get("why", "")),
                        "how_to_apply": str(item.get("how_to_apply", "")),
                    }
                    for item in data
                    if isinstance(item, dict) and str(item.get("fact", "")).strip()
                ]
        except Exception:
            pass
        return []

    def _write(self, items: list[dict[str, str]]) -> None:
        self.memory_file.parent.mkdir(parents=True, exist_ok=True)
        self.memory_file.write_text(
            json.dumps(items, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    MEMORY_TYPES = ("user", "feedback", "project", "reference")

    def add(self, fact: str, mtype: str = "", why: str = "", how: str = "") -> tuple[bool, str]:
        """Save a fact; optional type (user/feedback/project/reference), why it matters, how to apply it.

        Re-saving the same fact updates its why/how instead of duplicating it.
        """
        clean = re.sub(r"\s+", " ", (fact or "").strip())
        if not clean:
            return False, "Memory fact cannot be empty."
        mtype = (mtype or "").strip().lower()
        if mtype and mtype not in self.MEMORY_TYPES:
            mtype = ""
        entry = {
            "fact": clean,
            "saved_at": _now_iso(),
            "type": mtype,
            "why": re.sub(r"\s+", " ", (why or "").strip()),
            "how_to_apply": re.sub(r"\s+", " ", (how or "").strip()),
        }
        items = self.list_items()
        for i, item in enumerate(items):
            if item["fact"].lower() == clean.lower():
                if not (entry["why"] or entry["how_to_apply"] or entry["type"]):
                    return False, "Already saved in memory."
                items[i] = {**item, **{k: v for k, v in entry.items() if v}}
                self._write(items)
                return True, f"Updated: {clean}"
        items.append(entry)
        self._write(items)
        return True, clean

    def remove(self, selector: str) -> tuple[bool, str]:
        sel = (selector or "").strip()
        items = self.list_items()
        if not items:
            return False, "Memory is already empty."
        if sel == "--all":
            self._write([])
            return True, f"Cleared all {len(items)} memory item(s)."
        if sel.isdigit():
            idx = int(sel)
            if 1 <= idx <= len(items):
                removed = items.pop(idx - 1)
                self._write(items)
                return True, f"Forgot: {removed['fact']}"
            return False, f"No memory item #{idx}."
        low = sel.lower()
        for i, item in enumerate(items):
            if low in item["fact"].lower():
                removed = items.pop(i)
                self._write(items)
                return True, f"Forgot: {removed['fact']}"
        return False, f"No memory matching '{sel}'."

    def format_for_prompt(self) -> str:
        items = self.list_items()
        if not items:
            return ""
        titles = {"user": "About the user", "feedback": "How the user wants you to work",
                  "project": "Ongoing projects & decisions", "reference": "References", "": "Other notes"}
        sections: list[str] = []
        for key in ("feedback", "user", "project", "reference", ""):
            group = [i for i in items if (i.get("type") or "") == key]
            if not group:
                continue
            lines = []
            for i in group:
                line = f"- {i['fact']}"
                if i.get("why"):
                    line += f"\n  Why: {i['why']}"
                if i.get("how_to_apply"):
                    line += f"\n  How to apply: {i['how_to_apply']}"
                lines.append(line)
            sections.append(f"{titles[key]}:\n" + "\n".join(lines))
        return (
            "\nPersistent memory (remembered across sessions; verify file/flag names still exist before relying on them):\n"
            + "\n".join(sections) + "\n"
        )
