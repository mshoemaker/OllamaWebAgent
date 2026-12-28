"""Command-line interface (interactive REPL & one-shot mode) for Ollama Web Agent."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .agent import OllamaWebAgent, ToolEvent, resolve_backend_urls
from .consultants import consult_antigravity, consult_claude, find_antigravity, find_claude
from .image_gen import generate_image_tool, image_gen_status, resolve_backend, resolve_output_path
from .extras import (
    copy_to_clipboard,
    extract_code_blocks,
    git_status_for_repo,
    kill_job_pid,
    list_skills,
    load_projects,
    load_skill,
    open_in_browser,
    save_projects,
    tail_job_log,
)
from .agentic import (
    PERMISSION_MODES,
    is_high_stakes_command,
    is_read_only_command,
    is_sensitive_edit_path,
)
from .memory import MemoryStore, SessionStore
from . import colibri_profiles
from . import net
from .paths import PROJECT_ROOT
from .router import ModelRouter, RouteDecision
from .search import (
    DEFAULT_ALWAYS_PROMPT_SUBSTRINGS,
    WebToolbox,
    get_gpu_status,
    is_command_preapproved,
    is_gpu_heavy_command,
    is_high_risk_command,
    resolve_download_path,
    suggest_command_prefix,
)
from .workspace import (
    encode_image_file,
    grab_clipboard_image,
    preview_edit_file,
    preview_write_file,
    resolve_path,
)

DEFAULT_MODEL = os.environ.get("OLLAMA_WEB_MODEL", "auto")
DEFAULT_SEARXNG = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888")
DEFAULT_OLLAMA, DEFAULT_FALLBACK = resolve_backend_urls()
DEFAULT_CTX = int(os.environ.get("OLLAMA_WEB_CTX", "32768"))
NOTES_FILE = Path(
    os.environ.get("OLLAMA_WEB_NOTES_FILE", str(PROJECT_ROOT / "model_notes.json"))
)
ALLOWLIST_FILE = Path(
    os.environ.get(
        "OLLAMA_WEB_ALLOWLIST_FILE", str(PROJECT_ROOT / "approved_commands.json")
    )
)
SESSIONS_DIR = Path(
    os.environ.get("OLLAMA_WEB_SESSIONS_DIR", str(PROJECT_ROOT / "sessions"))
)
MEMORY_FILE = Path(
    os.environ.get("OLLAMA_WEB_MEMORY_FILE", str(PROJECT_ROOT / "memory.json"))
)
LOGS_DIR = Path(
    os.environ.get("OLLAMA_WEB_LOGS_DIR", str(PROJECT_ROOT / "logs"))
)
PROJECTS_FILE = Path(
    os.environ.get("OLLAMA_WEB_PROJECTS_FILE", str(PROJECT_ROOT / "projects.json"))
)
SKILLS_DIR = Path(
    os.environ.get("OLLAMA_WEB_SKILLS_DIR", str(PROJECT_ROOT / "skills"))
)
HISTORY_FILE = Path(
    os.environ.get("OLLAMA_WEB_HISTORY_FILE", str(PROJECT_ROOT / ".input_history"))
)

ALL_SLASH_COMMANDS = [
    "/help",
    "/router",
    "/uncensored",
    "/unc",
    "/mode",
    "/todo",
    "/undo",
    "/go",
    "/cd",
    "/git-all",
    "/copy",
    "/open",
    "/skills",
    "/skill",
    "/tail",
    "/kill",
    "/jobs",
    "/gpu",
    "/net",
    "/weather",
    "/cpu",
    "/unload",
    "/claude",
    "/agy",
    "/antigravity",
    "/image",
    "/draw",
    "/paste",
    "/clear-images",
    "/context",
    "/compact",
    "/save",
    "/sessions",
    "/resume",
    "/delete",
    "/remember",
    "/memory",
    "/forget",
    "/model",
    "/models",
    "/backend",
    "/fast",
    "/expert",
    "/profile",
    "/lean",
    "/note",
    "/allow",
    "/actions",
    "/think",
    "/search",
    "/fetch",
    "/download",
    "/sources",
    "/stats",
    "/tokens",
    "/status",
    "/clear",
    "/exit",
]


def _load_allowlist() -> tuple[list[str], list[str]]:
    try:
        if ALLOWLIST_FILE.exists():
            data = json.loads(ALLOWLIST_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                prefixes = [str(p) for p in data.get("allow_prefixes", []) if str(p).strip()]
                blocked = [
                    str(s)
                    for s in data.get("always_prompt_substrings", DEFAULT_ALWAYS_PROMPT_SUBSTRINGS)
                ]
                return prefixes, blocked
    except Exception:
        pass
    return [], list(DEFAULT_ALWAYS_PROMPT_SUBSTRINGS)


def _save_allowlist(prefixes: list[str], blocked: list[str]) -> None:
    ALLOWLIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    clean: list[str] = []
    for p in prefixes:
        key = p.strip().lower()
        if key and key not in seen:
            seen.add(key)
            clean.append(p.strip())
    ALLOWLIST_FILE.write_text(
        json.dumps(
            {
                "allow_prefixes": clean,
                "always_prompt_substrings": blocked,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _load_model_notes() -> dict[str, str]:
    try:
        if NOTES_FILE.exists():
            data = json.loads(NOTES_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _save_model_notes(notes: dict[str, str]) -> None:
    NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    NOTES_FILE.write_text(
        json.dumps(notes, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _describe_model(name: str, size_gb: float, notes: dict[str, str]) -> str:
    if name in notes:
        return notes[name]
    base = name.split(":")[0].lower()
    if base in notes:
        return notes[base]
    if "coder" in base or "codellama" in base or "starcoder" in base:
        role = "Coding & debugging"
    elif "r1" in name.lower() or "deepseek" in base:
        role = "Reasoning & analysis"
    elif "gemma" in base:
        role = "Writing & general chat"
    elif "qwen" in base:
        role = "General research & tools"
    elif "llama" in base or "mistral" in base:
        role = "General chat & Q&A"
    else:
        role = "General purpose"
    speed = "fits in 6 GB GPU" if size_gb <= 5.2 else "partial/CPU offload"
    return f"{role} ({speed})"


def _format_tool_label(name: str, args: dict[str, Any]) -> str:
    if name == "web_search":
        q = args.get("query", "")
        tr = f" ({args['time_range']})" if args.get("time_range") else ""
        return f'Search: "{q}"{tr}'
    if name == "news_search":
        q = args.get("query", "")
        tr = args.get("time_range", "month")
        return f'News: "{q}" ({tr})'
    if name == "fetch_webpage":
        return f"Read URL: {args.get('url', '')}"
    if name == "read_file":
        return f"Read File: {args.get('path', '')}"
    if name == "list_files":
        return f"List Files: {args.get('path', '.')}"
    if name == "grep_files":
        return f"Grep: \"{args.get('pattern', '')}\" in {args.get('path', '.')}"
    if name == "write_file":
        return f"Write File: {args.get('path', '')}"
    if name == "edit_file":
        return f"Edit File: {args.get('path', '')}"
    if name == "download_file":
        dest = args.get("destination") or "(current folder)"
        return f"Download: {args.get('url', '')} -> {dest}"
    if name == "run_command":
        bg = " [BG]" if args.get("background") else ""
        return f"Run{bg}: {args.get('command', '')}"
    if name == "ask_claude":
        mode = args.get("mode", "advisory")
        return f"Consult Claude Code ({mode})"
    if name == "ask_antigravity":
        mode = args.get("mode", "plan")
        return f"Consult Antigravity ({mode})"
    if name == "save_memory":
        return f"Remember: {args.get('fact', '')}"
    return f"{name}({args})"


def _format_diff_text(diff_str: str) -> Text:
    text = Text()
    for line in diff_str.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            text.append(line + "\n", style="bold dim")
        elif line.startswith("@@"):
            text.append(line + "\n", style="cyan")
        elif line.startswith("+"):
            text.append(line + "\n", style="green")
        elif line.startswith("-"):
            text.append(line + "\n", style="red")
        else:
            text.append(line + "\n")
    return text


def _fmt_tok(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def _format_ctx_badge(used: int, limit: int) -> str:
    pct = min(999, int(round(100 * used / max(1, limit))))
    used_k = _fmt_tok(used)
    lim_k = _fmt_tok(limit)
    if pct >= 85:
        return f"[bold red]Ctx: {used_k}/{lim_k} ({pct}% — run /compact)[/bold red]"
    if pct >= 70:
        return f"[yellow]Ctx: {used_k}/{lim_k} ({pct}%)[/yellow]"
    return f"Ctx: {used_k}/{lim_k} ({pct}%)"


def _print_stats(console: Console, agent: OllamaWebAgent) -> None:
    st = agent.get_token_stats()
    used = agent.estimated_ctx_tokens()
    table = Table(title="Session Token Usage", show_header=True)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Model", f"{agent.model} ({'CPU-only' if agent.cpu_only else 'GPU'})")
    table.add_row("Turns", str(st["turns"]))
    table.add_row("Input Tokens", f"{st['in_tokens']:,} ({_fmt_tok(st['in_tokens'])})")
    table.add_row("Output Tokens", f"{st['out_tokens']:,} ({_fmt_tok(st['out_tokens'])})")
    table.add_row("Total Tokens", f"{st['total_tokens']:,} ({_fmt_tok(st['total_tokens'])})")
    table.add_row("Avg Speed", f"{st['avg_tokens_per_sec']:.1f} tok/s")
    table.add_row("Context Window", _format_ctx_badge(used, agent.num_ctx))
    table.add_row("Estimated Cost", "[green]$0.00 (100% local)[/green]")
    console.print(table)


def _print_sessions(console: Console, store: SessionStore, active_id: str = "") -> None:
    sessions = store.list_sessions()
    if not sessions:
        console.print("[dim]No saved sessions yet. Conversations auto-save after each turn or via /save <name>.[/dim]")
        return
    table = Table(title="Saved Sessions", show_header=True)
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("Name", style="bold cyan", no_wrap=True)
    table.add_column("Model", no_wrap=True)
    table.add_column("Turns", justify="right", no_wrap=True)
    table.add_column("Updated", style="dim", no_wrap=True)
    table.add_column("Preview")

    for idx, s in enumerate(sessions, 1):
        marker = " *" if active_id and s.session_id == active_id else ""
        updated_short = s.updated_at.replace("T", " ")[:16]
        table.add_row(
            str(idx),
            f"{s.name}{marker}",
            s.model,
            str(s.turns),
            updated_short,
            s.preview[:55],
        )
    console.print(table)
    console.print("[dim]Resume any session with /resume <name or #> or `ollama-web -r <name>`[/dim]")


def _print_memory(console: Console, memory_store: MemoryStore) -> None:
    items = memory_store.list_items()
    if not items:
        console.print("[dim]Persistent memory is empty. Use /remember <fact> or tell Ollama to remember something.[/dim]")
        return
    table = Table(title=f"Persistent Memory ({len(items)})", show_header=True)
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("Fact")
    table.add_column("Saved", style="dim", no_wrap=True)
    for idx, item in enumerate(items, 1):
        table.add_row(str(idx), item["fact"], item["saved_at"].replace("T", " ")[:16])
    console.print(table)
    console.print(f"[dim]Manage with /remember <fact> or /forget <#> (stored in {memory_store.memory_file})[/dim]")


def _print_context_info(console: Console, agent: OllamaWebAgent, memory_store: MemoryStore) -> None:
    used = agent.estimated_ctx_tokens()
    ctx_files = (
        ", ".join(str(p) for p in agent.project_context_files)
        if agent.project_context_files
        else "(none found — add AGENTS.md, CLAUDE.md, or GEMINI.md)"
    )
    table = Table(title="Current Workspace & Context", show_header=True)
    table.add_column("Field", style="cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("Working Dir", str(agent.cwd))
    table.add_row("Project Docs", ctx_files)
    table.add_row("Memory Facts", str(len(memory_store.list_items())))
    table.add_row("Messages", str(len(agent.messages) - 1))
    table.add_row("Context Window", _format_ctx_badge(used, agent.num_ctx))
    console.print(table)


def _print_resume_recap(console: Console, data: dict[str, Any]) -> None:
    msgs = data.get("messages") or []
    exchanges: list[tuple[str, str]] = []
    for m in msgs:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            exchanges.append((role, content))
    tail = exchanges[-4:]
    if not tail:
        return
    lines: list[str] = []
    for role, content in tail:
        snippet = content.replace("\n", " ")
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        tag = "[bold green]you>[/bold green]" if role == "user" else "[bold cyan]ai>[/bold cyan]"
        lines.append(f"{tag} {snippet}")
    console.print(
        Panel(
            "\n".join(lines),
            title=f"Resumed: {data.get('name', data.get('session_id', ''))} ({data.get('turns', 0)} turn(s))",
            border_style="dim",
        )
    )


def _is_pid_running(pid: int) -> bool:
    import subprocess as _sp

    try:
        out = _sp.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            timeout=4,
        ).stdout
        return str(pid) in out and "No tasks are running" not in out
    except Exception:
        return False


def _print_jobs(console: Console) -> None:
    if not LOGS_DIR.exists():
        console.print("[dim]No background jobs recorded yet.[/dim]")
        return
    metas = sorted(LOGS_DIR.glob("job_*.json"), reverse=True)[:15]
    if not metas:
        console.print("[dim]No background jobs recorded yet.[/dim]")
        return
    table = Table(title="Recent Background Jobs", show_header=True)
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("PID", justify="right", no_wrap=True)
    table.add_column("State", no_wrap=True)
    table.add_column("Started", style="dim", no_wrap=True)
    table.add_column("Command")
    table.add_column("Log File", style="blue")
    for idx, mf in enumerate(metas, 1):
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        pid = int(data.get("pid") or 0)
        alive = _is_pid_running(pid) if pid else False
        table.add_row(
            str(idx),
            str(pid),
            "[green]RUNNING[/green]" if alive else "[dim]DONE[/dim]",
            str(data.get("started_at", "")).replace("T", " ")[:16],
            str(data.get("command", ""))[:50],
            str(data.get("log_file", "")),
        )
    console.print(table)
    console.print("[dim]Use /tail [job# or PID] to inspect logs, or /kill <PID> to stop a running job.[/dim]")


def _print_projects(console: Console, current_cwd: Path) -> None:
    projects = load_projects(PROJECTS_FILE)
    if not projects:
        console.print("[dim]No project bookmarks yet. Add one with: /go --add <alias> <path>[/dim]")
        return
    table = Table(title="Bookmarked Projects", show_header=True)
    table.add_column("Alias", style="bold cyan", no_wrap=True)
    table.add_column("Path")
    cur_str = str(current_cwd.resolve()).lower()
    for alias, path_str in sorted(projects.items()):
        marker = " *" if Path(path_str).resolve().__str__().lower() == cur_str else ""
        table.add_row(f"{alias}{marker}", path_str)
    console.print(table)
    console.print(f"[dim]Jump with /go <alias>, or add via /go --add <alias> <path> (saved in {PROJECTS_FILE})[/dim]")


def _print_git_all(console: Console) -> None:
    projects = load_projects(PROJECTS_FILE)
    if not projects:
        console.print("[dim]No bookmarked projects to check. Add repos via /go --add <alias> <path>.[/dim]")
        return
    table = Table(title="Multi-Repo Git Status", show_header=True)
    table.add_column("Alias", style="bold cyan", no_wrap=True)
    table.add_column("State", no_wrap=True)
    table.add_column("Branch")
    table.add_column("Details")
    for alias, repo_path in sorted(projects.items()):
        info = git_status_for_repo(alias, repo_path)
        st = info["state"]
        badge = (
            "[green]CLEAN[/green]"
            if st == "CLEAN"
            else "[yellow]NEEDS SYNC[/yellow]"
            if st == "NEEDS_SYNC"
            else f"[red]{st}[/red]"
        )
        table.add_row(alias, badge, info["branch"], info["details"])
    console.print(table)


def _print_skills(console: Console) -> None:
    skills = list_skills(SKILLS_DIR)
    if not skills:
        console.print(f"[dim]No skills found in {SKILLS_DIR}. Add any `.md` prompt file there.[/dim]")
        return
    table = Table(title=f"Available Skills ({len(skills)})", show_header=True)
    table.add_column("Skill", style="bold cyan", no_wrap=True)
    table.add_column("Description")
    for s in skills:
        table.add_row(s["name"], s["description"])
    console.print(table)
    console.print(f"[dim]Run with `/skill <name> [extra instructions]` (folder: {SKILLS_DIR})[/dim]")


def _build_prompt_session(agent: OllamaWebAgent) -> Any | None:
    """Create a prompt_toolkit session with persistent history, Tab completion, and multi-line paste."""
    if not sys.stdin.isatty():
        return None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.history import FileHistory
        from prompt_toolkit.key_binding import KeyBindings

        cached_models: list[str] = []
        try:
            cached_models = [m["name"] for m in agent.list_models()]
        except Exception:
            pass

        class _SlashCompleter(Completer):
            def get_completions(self, document, complete_event):
                text = document.text_before_cursor
                if not text.startswith("/"):
                    return
                if " " not in text:
                    low = text.lower()
                    for cmd in ALL_SLASH_COMMANDS:
                        if cmd.startswith(low):
                            yield Completion(cmd, start_position=-len(text))
                    return

                parts = text.split(maxsplit=1)
                cmd = parts[0].lower()
                rest = parts[1]
                if " " in rest:
                    return
                rest_low = rest.lower()
                if cmd == "/model":
                    for m in cached_models:
                        if m.lower().startswith(rest_low):
                            yield Completion(m, start_position=-len(rest))
                elif cmd == "/backend":
                    for opt in ("primary", "fallback", "retry", "colibri", "ollama", "local"):
                        if opt.startswith(rest_low):
                            yield Completion(opt, start_position=-len(rest))
                elif cmd == "/go":
                    for alias in sorted(load_projects(PROJECTS_FILE).keys()):
                        if alias.lower().startswith(rest_low):
                            yield Completion(alias, start_position=-len(rest))
                elif cmd == "/skill":
                    for s in list_skills(SKILLS_DIR):
                        if s["name"].lower().startswith(rest_low):
                            yield Completion(s["name"], start_position=-len(rest))

        keys = KeyBindings()

        @keys.add("s-tab")
        def _next_mode(event) -> None:
            modes = PERMISSION_MODES
            agent.policy.mode = modes[(modes.index(agent.policy.mode) + 1) % len(modes)]
            event.app.invalidate()

        HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        return PromptSession(
            key_bindings=keys,
            bottom_toolbar=lambda: f" mode: {agent.policy.mode}  (Shift+Tab to change)",
            history=FileHistory(str(HISTORY_FILE)),
            completer=_SlashCompleter(),
            complete_while_typing=False,
        )
    except Exception:
        return None


def _print_net(console: Console, agent: OllamaWebAgent) -> None:
    """Explain how this agent reaches the internet and test it."""
    for line in net.describe():
        console.print(line)
    ok_sx, msg_sx = agent.toolbox.check_searxng()
    console.print(f"SearXNG: {'[green]OK[/green]' if ok_sx else '[yellow]unavailable[/yellow]'} - {msg_sx}")
    console.print(f"DuckDuckGo fallback: {'on' if agent.toolbox.allow_ddg_fallback else 'off (--strict-searxng)'}")
    console.print("[dim]Testing direct internet access from this process...[/dim]")
    results = net.probe()
    for url, ok, detail in results:
        console.print(f"  {'[green]OK  [/green]' if ok else '[red]FAIL[/red]'} {url}  [dim]{detail}[/dim]")
    if not any(ok for _, ok, _ in results):
        console.print(
            "[yellow]This agent can't reach the internet.[/yellow] If browsers and Antigravity work on this "
            "network, they go through a proxy: set OLLAMA_WEB_PROXY (README: 'Corporate networks'). "
            "Check with IT before pointing tools at the proxy."
        )


def _print_gpu(console: Console, agent: OllamaWebAgent) -> None:
    gpu_line = get_gpu_status()
    loaded = agent.loaded_models()
    loaded_str = (
        ", ".join(
            f"{m.get('name', '?')} ({(m.get('size_vram') or 0) / (1024**3):.1f} GB VRAM)"
            for m in loaded
        )
        if loaded
        else "(none loaded in VRAM)"
    )
    table = Table(title="GPU & Ollama VRAM Status", show_header=True)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value")
    table.add_row("GPU (nvidia-smi)", gpu_line)
    table.add_row("Ollama Loaded", loaded_str)
    console.print(table)
    console.print("[dim]Use /unload to free Ollama VRAM immediately before running GPU jobs.[/dim]")


def _print_allowlist(console: Console) -> None:
    prefixes, _ = _load_allowlist()
    if not prefixes:
        console.print("[dim]No pre-approved commands configured.[/dim]")
        return
    console.print(
        Panel(
            "\n".join(f"  • {p}" for p in prefixes),
            title=f"Pre-Approved Commands ({len(prefixes)})",
            subtitle=f"[dim]{ALLOWLIST_FILE}[/dim]",
            border_style="green",
        )
    )
    console.print(
        "[dim]Read-only commands (ls, Get-Content, git status, ...) never ask, even when piped together.[/dim]"
    )
    console.print(
        "[dim]Note: Other commands with pipes/chaining (|, ;, &&, >, $() etc.) always ask for approval.[/dim]"
    )


def _print_backend(console: Console, agent: OllamaWebAgent) -> None:
    st = agent.backend_status()
    table = Table(title="Inference Backends", show_header=True)
    table.add_column("Role", style="cyan", no_wrap=True)
    table.add_column("URL", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Details")

    p_active = " *" if st["active_url"] == st["primary_url"] else ""
    table.add_row(
        f"Primary{p_active}",
        st["primary_url"],
        "[green]ONLINE[/green]" if st["primary_ok"] else "[red]UNREACHABLE[/red]",
        st["primary_detail"],
    )
    if st["fallback_url"]:
        fb_active = " *" if st["active_url"] == st["fallback_url"] else ""
        table.add_row(
            f"Fallback{fb_active}",
            st["fallback_url"],
            "[green]ONLINE[/green]" if st["fallback_ok"] else "[red]UNREACHABLE[/red]",
            st["fallback_detail"],
        )
    else:
        table.add_row("Fallback", "(disabled)", "[dim]OFF[/dim]", "Enable with --fallback-url or OLLAMA_FALLBACK_URL")
    if st["active_url"] not in (st["primary_url"], st["fallback_url"]):
        table.add_row("Active *", st["active_url"], "[cyan]CUSTOM[/cyan]", f"{st['active_kind']} ({st['active_model']})")
    console.print(table)
    if st["using_fallback"] and st["failover_reason"]:
        console.print(f"[yellow]Failover active:[/yellow] {st['failover_reason']}")
    console.print(
        "[dim]Commands: /backend primary (retry server) | /backend fallback (use local Ollama) | /backend <url>[/dim]"
    )


def _print_status(console: Console, agent: OllamaWebAgent) -> None:
    ok_ollama, msg_ollama = agent.check_ollama()
    ok_sx, msg_sx = agent.toolbox.check_searxng()

    table = Table(title="Ollama Web Agent Status", show_header=True)
    table.add_column("Component", style="cyan")
    table.add_column("Status")
    table.add_column("Details")

    backend_badge = (
        "[yellow]FAILOVER[/yellow]"
        if (ok_ollama and agent._using_fallback)
        else "[green]OK[/green]"
        if ok_ollama
        else "[red]DOWN[/red]"
    )
    table.add_row(
        "Backend",
        backend_badge,
        msg_ollama,
    )
    if agent.fallback_url and agent.fallback_url != agent.primary_url:
        fb_info = f"primary={agent.primary_url}, fallback={agent.fallback_url}"
        table.add_row("Failover Chain", "[cyan]AUTO[/cyan]", fb_info)
    table.add_row(
        "SearXNG",
        "[green]OK[/green]" if ok_sx else "[yellow]OFFLINE (DDG / curl fallback active)[/yellow]"
        if agent.toolbox.allow_ddg_fallback
        else "[red]DOWN[/red]",
        msg_sx,
    )
    table.add_row(
        "Active Model",
        "[cyan]SELECTED[/cyan]",
        f"{agent.model} (ctx={agent.num_ctx}, think={agent.think}, device={'CPU-only' if agent.cpu_only else 'GPU'})",
    )
    prefixes, _ = _load_allowlist()
    table.add_row(
        "Local Actions",
        "[green]ENABLED[/green]" if agent.allow_actions else "[yellow]READ-ONLY[/yellow]",
        f"write/edit_file, download_file, run_command ({len(prefixes)} pre-approved)"
        if agent.allow_actions
        else "File writes, downloads, and shell commands disabled",
    )
    proj_names = ", ".join(p.name for p in agent.project_context_files) or "none"
    table.add_row("Workspace", "[cyan]CWD[/cyan]", f"{agent.cwd} (context: {proj_names})")
    avail_consultants = []
    if find_claude():
        avail_consultants.append("Claude Code (/claude)")
    if find_antigravity():
        avail_consultants.append("Antigravity (/agy)")
    table.add_row(
        "Consultants",
        "[green]READY[/green]" if avail_consultants else "[dim]NONE[/dim]",
        ", ".join(avail_consultants) if avail_consultants else "Install claude or agy CLI to enable",
    )
    console.print(table)

    if ok_ollama:
        _print_models(console, agent)


def _print_models(console: Console, agent: OllamaWebAgent) -> None:
    models = agent.list_models()
    notes = _load_model_notes()
    title = (
        f"Colibri Models ({agent.ollama_url})"
        if agent._detect_backend() == "colibri"
        else f"Installed Ollama Models ({agent.ollama_url})"
    )
    table = Table(title=title, show_header=True)
    table.add_column("Model", style="bold", no_wrap=True)
    table.add_column("Size", justify="right", no_wrap=True)
    table.add_column("Tools", no_wrap=True)
    table.add_column("Think", no_wrap=True)
    table.add_column("Vision", no_wrap=True)
    table.add_column("Best Used For")

    for m in models:
        marker = " *" if m["name"] == agent.model else ""
        note = _describe_model(m["name"], m["size_gb"], notes)
        table.add_row(
            f"{m['name']}{marker}",
            f"{m['size_gb']:.1f} GB",
            "[green]Yes[/green]" if m["supports_tools"] else "[red]No[/red]",
            "[green]Yes[/green]" if m["supports_thinking"] else "[dim]No[/dim]",
            "[green]Yes[/green]" if m["supports_vision"] else "[dim]No[/dim]",
            note,
        )
    console.print(table)
    console.print(f"[dim]Tip: Use /note <model> <comment> to edit notes (saved in {NOTES_FILE})[/dim]")


def _print_sources(console: Console, sources: list[dict[str, str]]) -> None:
    if not sources:
        console.print("[dim]No web sources used in the last answer.[/dim]")
        return
    table = Table(title="Sources Consulted", show_header=True)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Action", style="cyan")
    table.add_column("Title")
    table.add_column("URL", style="blue")
    for idx, src in enumerate(sources, 1):
        table.add_row(str(idx), src["action"], src["title"][:60], src["url"])
    console.print(table)


def _make_approval_handler(
    console: Console,
    agent: OllamaWebAgent,
    pause_ui: Any,
    resume_ui: Any,
    auto_yes: bool = False,
    non_interactive: bool = False,
):
    """Build a human-in-the-loop approval callback with diff previews and allowlist."""
    policy = agent.policy
    cwd = agent.cwd.resolve()

    def ask_edit(question: str, args: dict[str, Any]) -> bool:
        """y / N, plus 'a' to stop asking about edits in this folder for the session."""
        target = resolve_path(str(args.get("path", "")), agent.cwd)
        root = cwd if target.is_relative_to(cwd) else target.parent
        # Never open up sensitive files, a whole drive, or the home folder and its parents
        offer = not is_sensitive_edit_path(target) and not Path.home().is_relative_to(root) and root != Path(root.anchor)
        extra = rf" / \[a]lways this session in {escape(str(root))}" if offer else ""
        ans = console.input(
            f"[bold yellow]{question} \\[y]es{extra} / \\[N]o: [/bold yellow]"
        ).strip().lower()
        if offer and ans in ("a", "always"):
            policy.edit_roots.add(root)
            return True
        return ans in ("y", "yes")

    def ask_session(question: str, key: str, label: str) -> bool:
        """y / N, plus 'a' to stop asking about this kind of action for the session."""
        ans = console.input(
            f"[bold yellow]{question} \\[y]es / \\[a]lways this session ({label}) / \\[N]o: [/bold yellow]"
        ).strip().lower()
        if ans in ("a", "always"):
            policy.session_allow.add(key)
            return True
        return ans in ("y", "yes")

    def on_approval_needed(name: str, args: dict[str, Any]) -> bool:
        if name == "run_command":
            command = str(args.get("command", "")).strip()
            is_bg = bool(args.get("background", False))
            is_gpu = bool(args.get("free_gpu", False)) or is_gpu_heavy_command(command)
            if (
                not is_bg
                and not args.get("free_gpu")
                and is_read_only_command(command, str(args.get("shell") or "powershell"))
            ):
                return True
            if not is_bg and not is_gpu:
                prefixes, blocked = _load_allowlist()
                matched = is_command_preapproved(command, prefixes, blocked)
                # A broad prefix ("gh", "powershell") doesn't cover high-stakes use; one naming it ("git push") does
                if matched and (not is_high_stakes_command(command) or is_high_stakes_command(matched)):
                    if not non_interactive:
                        console.print(
                            f"  [dim]>[/dim] [green]Auto-approved[/green] [dim](allowlist '{matched}'): {command}[/dim]"
                        )
                    return True

        if auto_yes:
            return True

        # Downloads are remembered per site, and only while they create a new file in the working folder
        download_key = ""
        if name == "download_file":
            url = str(args.get("url", ""))
            host = (urlparse(url).hostname or "").lower()
            dest = resolve_download_path(url, str(args.get("destination", "")), agent.cwd)
            if host and dest.is_relative_to(cwd) and not dest.exists() and not is_sensitive_edit_path(dest):
                download_key = f"download:{host}"
        if name == "generate_image" and "generate_image" in policy.session_allow:
            if resolve_backend(str(args.get("backend") or "auto")) != "agy":
                return True
        if download_key and download_key in policy.session_allow:
            return True

        if non_interactive or not sys.stdin.isatty():
            return False

        pause_ui()
        try:
            if name == "write_file":
                fpath, existed, diff_str = preview_write_file(
                    str(args.get("path", "")),
                    str(args.get("content", "")),
                    agent.cwd,
                )
                header = Text()
                header.append("File: ", style="bold")
                header.append(f"{fpath}\n")
                header.append(
                    "Action: OVERWRITE existing file\n\n" if existed else "Action: CREATE new file\n\n",
                    style="bold yellow" if existed else "bold green",
                )
                header.append_text(_format_diff_text(diff_str))
                console.print(
                    Panel(
                        header,
                        title="[bold yellow]Approval Required: Write File[/bold yellow]",
                        border_style="yellow",
                    )
                )
                return ask_edit("Write this file?", args)

            if name == "edit_file":
                fpath, count, diff_str, err = preview_edit_file(
                    str(args.get("path", "")),
                    str(args.get("target", "")),
                    str(args.get("replacement", "")),
                    agent.cwd,
                    replace_all=bool(args.get("replace_all", False)),
                )
                if err:
                    # Let the tool return the structured error cleanly without prompting
                    return True
                header = Text()
                header.append("File: ", style="bold")
                header.append(f"{fpath} ({count} replacement(s))\n\n")
                header.append_text(_format_diff_text(diff_str))
                console.print(
                    Panel(
                        header,
                        title="[bold yellow]Approval Required: Edit File[/bold yellow]",
                        border_style="yellow",
                    )
                )
                return ask_edit("Apply this edit?", args)

            if name == "multi_edit":
                edits = args.get("edits") or []
                fpath, count, diff_str, err = preview_edit_file(
                    str(args.get("path", "")), "", "", agent.cwd, edits=list(edits) if isinstance(edits, list) else []
                )
                if err:
                    return True  # the tool reports the error to the model without prompting
                header = Text()
                header.append("File: ", style="bold")
                header.append(f"{fpath} ({len(edits)} edit(s), {count} replacement(s))\n\n")
                header.append_text(_format_diff_text(diff_str))
                console.print(Panel(header, title="[bold yellow]Approval Required: Multi-Edit[/bold yellow]",
                                    border_style="yellow"))
                return ask_edit("Apply all edits?", args)

            if name == "stop_job":
                console.print(Panel(f"[bold]Stop PID:[/bold] {args.get('pid')} (and its child processes)",
                                    title="[bold yellow]Approval Required: Stop Job[/bold yellow]", border_style="yellow"))
                ans = console.input("[bold yellow]Stop this job? \\[y/N]: [/bold yellow]").strip().lower()
                return ans in ("y", "yes")

            if name == "download_file":
                url = str(args.get("url", ""))
                target = resolve_download_path(url, str(args.get("destination", "")), agent.cwd)
                overwrite_warn = (
                    "\n[bold red]WARNING: Destination file already exists and will be overwritten![/bold red]"
                    if target.exists()
                    else ""
                )
                console.print(
                    Panel(
                        f"[bold]URL:[/bold]  {url}\n"
                        f"[bold]Save:[/bold] {target}{overwrite_warn}",
                        title="[bold yellow]Approval Required: Download File[/bold yellow]",
                        border_style="yellow",
                    )
                )
                if download_key:
                    return ask_session("Allow download?", download_key, f"from {host}")
                ans = console.input("[bold yellow]Allow download? \\[y/N]: [/bold yellow]").strip().lower()
                return ans in ("y", "yes")

            if name == "run_command":
                command = str(args.get("command", ""))
                cwd_show = str(args.get("cwd", "") or agent.cwd)
                timeout = int(args.get("timeout", 60) or 60)
                is_bg = bool(args.get("background", False))
                is_gpu = bool(args.get("free_gpu", False)) or is_gpu_heavy_command(command)
                high_risk = is_high_risk_command(command) or is_high_stakes_command(command)
                mode_line = (
                    "\n[bold cyan]Mode:[/bold cyan]    BACKGROUND (detached process with log file in logs/)"
                    if is_bg
                    else f"\n[bold]Timeout:[/bold] {timeout}s"
                )
                gpu_line = (
                    "\n[bold green]GPU:[/bold green]     Will unload Ollama from VRAM first so job gets full 6 GB GPU"
                    if is_gpu
                    else ""
                )
                risk_banner = (
                    "\n[bold red]HIGH RISK: This command may delete, publish or send something, or run remote code![/bold red]"
                    if high_risk
                    else ""
                )
                suggested = suggest_command_prefix(command)
                # Only offer "always" when the saved prefix would really match this command next time
                if suggested and not is_command_preapproved(command, [suggested], _load_allowlist()[1]):
                    suggested = ""
                console.print(
                    Panel(
                        f"[bold]Command:[/bold] {command}\n"
                        f"[bold]Folder:[/bold]  {cwd_show}{mode_line}{gpu_line}{risk_banner}",
                        title="[bold red]Approval Required: Run Command[/bold red]"
                        if high_risk
                        else "[bold yellow]Approval Required: Run Command[/bold yellow]",
                        border_style="red" if high_risk else "yellow",
                    )
                )
                if high_risk or is_bg or is_gpu or not suggested:
                    ans = console.input("[bold yellow]Run this command? \\[y/N]: [/bold yellow]").strip().lower()
                    return ans in ("y", "yes")

                ans = console.input(
                    f"[bold yellow]Run? \\[y]es once / \\[a]lways allow '{suggested}' / \\[N]o: [/bold yellow]"
                ).strip().lower()
                if ans in ("a", "always"):
                    prefixes, blocked = _load_allowlist()
                    prefixes.append(suggested)
                    _save_allowlist(prefixes, blocked)
                    console.print(f"[green]Added '{suggested}' to pre-approved commands.[/green]")
                    return True
                return ans in ("y", "yes")

            if name == "generate_image":
                req_b = str(args.get("backend") or "auto")
                chosen_b = resolve_backend(req_b)
                target_out = resolve_output_path(agent.cwd, str(args.get("output_path") or ""), backend=chosen_b)
                w_show = int(args.get("width") or (768 if chosen_b == "comfyui" else 1024))
                h_show = int(args.get("height") or (512 if chosen_b == "comfyui" else 1024))
                prompt_text = str(args.get("prompt", "")).strip()
                preview = prompt_text[:800] + ("\n... [truncated]" if len(prompt_text) > 800 else "")
                note_line = (
                    "Uses cloud quota (Antigravity)."
                    if chosen_b == "agy"
                    else "Runs locally — Ollama VRAM will be unloaded first for your GPU."
                )
                body = Text()
                body.append("Backend: ", style="bold")
                body.append(f"{chosen_b}" + (f" (requested: {req_b})" if req_b != chosen_b else "") + "\n")
                body.append("Size:    ", style="bold")
                body.append(f"{w_show}x{h_show}\n")
                body.append("Save:    ", style="bold")
                body.append(f"{target_out}\n")
                body.append("Note:    ", style="bold green" if chosen_b != "agy" else "bold yellow")
                body.append(note_line + "\n\n", style="green" if chosen_b != "agy" else "yellow")
                body.append("Prompt:\n", style="bold")
                body.append(preview)
                console.print(
                    Panel(
                        body,
                        title="[bold cyan]Approval Required: Generate Image[/bold cyan]",
                        border_style="cyan",
                    )
                )
                if chosen_b != "agy":
                    return ask_session(f"Generate image with {chosen_b}?", "generate_image", "local images")
                ans = console.input(f"[bold yellow]Generate image with {chosen_b}? \\[y/N]: [/bold yellow]").strip().lower()
                return ans in ("y", "yes")

            if name in ("ask_claude", "ask_antigravity"):
                label = "Claude Code" if name == "ask_claude" else "Antigravity"
                mode = str(args.get("mode") or ("advisory" if name == "ask_claude" else "plan"))
                model_hint = f" | model: {args.get('model', 'sonnet')}" if name == "ask_claude" else ""
                prompt_text = str(args.get("prompt", "")).strip()
                preview = prompt_text[:1000] + ("\n... [truncated]" if len(prompt_text) > 1000 else "")
                body = Text()
                body.append("Agent:  ", style="bold")
                body.append(f"{label} (mode: {mode}{model_hint})\n")
                body.append("Folder: ", style="bold")
                body.append(f"{agent.cwd}\n")
                body.append("Note:   ", style="bold yellow")
                body.append("Uses your cloud quota for this agent.\n\n", style="yellow")
                body.append("Prompt:\n", style="bold")
                body.append(preview)
                console.print(
                    Panel(
                        body,
                        title=f"[bold magenta]Approval Required: Enlist {label}[/bold magenta]",
                        border_style="magenta",
                    )
                )
                ans = console.input(f"[bold yellow]Send this to {label}? \\[y/N]: [/bold yellow]").strip().lower()
                return ans in ("y", "yes")

            return False
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Action denied.[/dim]")
            return False
        finally:
            resume_ui()

    return on_approval_needed


def _print_profiles(console: Console, agent: OllamaWebAgent) -> None:
    cfg = colibri_profiles.load_config()
    for name, p in cfg["profiles"].items():
        url = str(p.get("url", "")).rstrip("/")
        up, mid = colibri_profiles.probe(url)
        mark = "[bold green]*[/bold green]" if url == agent.ollama_url else " "
        status = f"[green]{mid or 'up'}[/green]" if up else "[red]not running[/red]"
        default = " [dim](default)[/dim]" if name == cfg.get("default") else ""
        console.print(f" {mark} [bold]{name}[/bold]{default}  {url}  {status}  [dim]{p.get('description', '')}[/dim]")
    console.print("[dim]Switch with /fast, /expert or /profile <name>. Profiles live in colibri_models.json.[/dim]")


def _switch_profile(console: Console, agent: OllamaWebAgent, name: str) -> bool:
    url = colibri_profiles.profile_url(name)
    if not url:
        console.print(f"[red]Unknown profile '{name}'.[/red] Known: {', '.join(colibri_profiles.profile_names())}")
        return False
    up, mid = colibri_profiles.probe(url)
    if not up:
        console.print(f"[red]The '{name}' Colibri server at {url} is not running.[/red] "
                      "Start it with G:\\colibri-data\\start-colibri.ps1")
        return False
    agent.use_server(url, profile=name)
    router = getattr(agent, "router", None)
    if router is not None:
        router.pinned = True
    console.print(f"[green]Switched to {name}:[/green] {mid} at {url} "
                  f"[dim](conversation kept; lean mode {'on' if agent.lean_active() else 'off'})[/dim]")
    return True


def _route_before_turn(console: Console, agent: OllamaWebAgent, prompt: str, has_images: bool,
                       interactive: bool) -> None:
    """Auto-switch on clear signals, or ask the user when a different model might do better."""
    router: ModelRouter | None = getattr(agent, "router", None)
    if router is None:
        return
    mid_task = any(i["status"] != "completed" for i in agent.todos.items)
    d = router.decide(prompt, has_images, agent.cwd, mid_task=mid_task)
    _apply_route(console, agent, router, d, interactive)


def _apply_route(console: Console, agent: OllamaWebAgent, router: ModelRouter, d: RouteDecision,
                 interactive: bool, after_turn: bool = False) -> None:
    if d.action == "stay" or not d.target:
        return
    if d.action == "switch":
        old = agent.model
        agent.set_model(d.target)
        console.print(f"[dim cyan]Switching model {old} -> {d.target} ({d.reason}). "
                      "/model <name> pins a model, /router off disables auto-routing.[/dim cyan]")
        return
    # suggestion: only a tip, unless the user chose `/router suggest`
    if not interactive or not sys.stdin.isatty():
        console.print(f"[dim]Tip: {d.target} may handle this better ({d.reason}). Use -m {d.target}.[/dim]")
        return
    if router.mode != "suggest":
        console.print(f"[dim]Tip: {d.target} may handle this better ({d.reason}). /model {d.target} switches.[/dim]")
        router.record_answer(d, "n")  # keeps the tip quiet for the next few turns
        return
    note = "Loading it takes a moment (large models also run partly on CPU)."
    if after_turn:
        q = (f"[bold yellow]{d.reason}. Load {d.target} for the next try? "
             "[y]es / [N]o / [a]lways for this kind of task: [/bold yellow]")
    else:
        q = (f"[bold yellow]{d.target} might be better here ({d.reason}). {note}\n"
             f"Switch from {agent.model}? [y]es / [N]o / [a]lways for {d.category} tasks: [/bold yellow]")
    try:
        ans = console.input(q)
    except (KeyboardInterrupt, EOFError):
        ans = "n"
    if router.record_answer(d, ans):
        old = agent.model
        agent.set_model(d.target)
        console.print(f"[green]Switched {old} -> {d.target}.[/green]"
                      + (" Say 'try again' (or re-ask) to retry with it." if after_turn else ""))
    else:
        console.print(f"[dim]Staying on {agent.model}.[/dim]")


def _route_after_turn(console: Console, agent: OllamaWebAgent, interactive: bool) -> None:
    router: ModelRouter | None = getattr(agent, "router", None)
    if router is None or not agent.last_turn_struggled:
        return
    d = router.after_turn(True, agent.cwd)
    _apply_route(console, agent, router, d, interactive, after_turn=True)


def _refusal_fallback(console: Console, agent: OllamaWebAgent, answer: str, interactive: bool) -> bool:
    """After a turn: if the model refused, switch to an uncensored model (auto, or after asking).
    Returns True when the caller should roll the turn back and re-run it on the new model."""
    router: ModelRouter | None = getattr(agent, "router", None)
    if router is None:
        return False
    d = router.on_refusal(answer)
    if d.action == "stay":
        if d.reason and interactive:
            console.print(f"[dim yellow]{d.reason}. Install one with: ollama pull huihui_ai/qwen3-abliterated:8b[/dim yellow]")
        return False
    if d.action == "suggest":
        if not interactive or not sys.stdin.isatty():
            return False
        try:
            ans = console.input(f"[bold yellow]{d.reason}. Retry on {d.target}? "
                                "[y]es / [N]o / [a]lways retry refusals: [/bold yellow]")
        except (KeyboardInterrupt, EOFError):
            ans = "n"
        if not router.record_answer(d, ans):
            return False
    old = agent.model
    if not agent.rollback_last_turn():
        if interactive:
            console.print("[dim yellow]Refusal detected, but the turn was compacted away - re-ask to retry.[/dim yellow]")
        return False
    agent.set_model(d.target)
    router.note_fallback()
    msg = f"Refusal detected - retrying on {d.target} (was {old}). /uncensored off returns to normal routing."
    if interactive:
        console.print(f"[dim cyan]{msg}[/dim cyan]")
    else:
        print(msg, file=sys.stderr)
    return True


def _run_turn(
    console: Console,
    agent: OllamaWebAgent,
    prompt: str,
    images: list[str] | None = None,
    plain: bool = False,
    as_json: bool = False,
    show_thinking: bool = False,
    auto_yes: bool = False,
    _retried: bool = False,
) -> int:
    if plain or as_json:
        approval_cb = _make_approval_handler(
            console=console,
            agent=agent,
            pause_ui=lambda: None,
            resume_ui=lambda: None,
            auto_yes=auto_yes,
            non_interactive=True,
        )
        try:
            res = agent.ask(prompt, images=images, on_approval_needed=approval_cb)
        except Exception as exc:
            if as_json:
                print(json.dumps({"error": str(exc)}))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return 1

        if not _retried and _refusal_fallback(console, agent, res.answer, interactive=False):
            return _run_turn(console, agent, prompt, images=images, plain=plain, as_json=as_json,
                             show_thinking=show_thinking, auto_yes=auto_yes, _retried=True)

        if as_json:
            print(
                json.dumps(
                    {
                        "model": res.model,
                        "elapsed_s": res.elapsed_s,
                        "prompt_tokens": res.prompt_tokens,
                        "eval_tokens": res.eval_tokens,
                        "total_in_tokens": res.total_in_tokens,
                        "total_out_tokens": res.total_out_tokens,
                        "tokens_per_sec": res.tokens_per_sec,
                        "session_tokens": agent.get_token_stats(),
                        "answer": res.answer,
                        "sources": res.sources,
                        "tool_calls": [
                            {
                                "step": e.step,
                                "name": e.name,
                                "arguments": e.arguments,
                                "summary": e.summary,
                                "elapsed_s": e.elapsed_s,
                            }
                            for e in res.tool_events
                        ],
                    },
                    indent=2,
                    ensure_ascii=False,
                )
            )
        else:
            print(res.answer)
        return 0

    status = console.status(f"[cyan]{agent.model}[/cyan] thinking...", spinner="dots")
    live_box: dict[str, Any] = {"live": None, "buf": "", "status_active": False}

    def start_spinner(msg: str) -> None:
        if live_box["live"] is not None:
            live_box["live"].stop()
            live_box["live"] = None
            live_box["buf"] = ""
        status.update(msg)
        if not live_box["status_active"]:
            status.start()
            live_box["status_active"] = True

    def pause_ui() -> None:
        if live_box["live"] is not None:
            live_box["live"].stop()
            live_box["live"] = None
        if live_box["status_active"]:
            status.stop()
            live_box["status_active"] = False

    def resume_ui() -> None:
        if not live_box["status_active"]:
            status.start()
            live_box["status_active"] = True

    approval_cb = _make_approval_handler(
        console=console,
        agent=agent,
        pause_ui=pause_ui,
        resume_ui=resume_ui,
        auto_yes=auto_yes,
        non_interactive=False,
    )

    def on_thinking_start(step: int) -> None:
        if step == 1:
            start_spinner(f"[cyan]{agent.model}[/cyan] planning...")
        else:
            start_spinner(f"[cyan]{agent.model}[/cyan] synthesizing (step {step})...")

    def on_tool_start(step: int, name: str, args: dict[str, Any]) -> None:
        label = _format_tool_label(name, args)
        start_spinner(f"[yellow]{label}[/yellow]")

    def on_tool_done(ev: ToolEvent) -> None:
        label = _format_tool_label(ev.name, ev.arguments)
        console.print(f"  [dim]>[/dim] [yellow]{label}[/yellow] [dim]-> {ev.summary} ({ev.elapsed_s}s)[/dim]")

    def on_token(token: str) -> None:
        if not live_box["buf"] and not token.strip():
            return
        if live_box["status_active"]:
            status.stop()
            live_box["status_active"] = False
            console.print()
        live_box["buf"] += token
        if live_box["live"] is None:
            live_box["live"] = Live(
                Markdown(live_box["buf"]),
                console=console,
                refresh_per_second=12,
                vertical_overflow="visible",
            )
            live_box["live"].start()
        else:
            live_box["live"].update(Markdown(live_box["buf"]))

    try:
        res = agent.ask(
            prompt,
            images=images,
            on_tool_start=on_tool_start,
            on_tool_done=on_tool_done,
            on_thinking_start=on_thinking_start,
            on_approval_needed=approval_cb,
            on_token=on_token,
        )
    except Exception as exc:
        pause_ui()
        console.print(f"[red]Error:[/red] {exc}")
        return 1
    finally:
        if live_box["live"] is not None:
            live_box["live"].stop()
            live_box["live"] = None
        if live_box["status_active"]:
            status.stop()
            live_box["status_active"] = False

    if show_thinking and res.thinking:
        console.print(Panel(res.thinking, title="Thinking", border_style="dim"))

    # If nothing streamed (e.g., empty response), print cleanly
    if not live_box["buf"]:
        console.print()
        console.print(Markdown(res.answer or "_(empty response)_"))

    ctx_badge = _format_ctx_badge(agent.estimated_ctx_tokens(), agent.num_ctx)
    tps_part = f" @ {res.tokens_per_sec:.1f} tok/s" if res.tokens_per_sec > 0 else ""
    tok_turn = f"{_fmt_tok(res.total_in_tokens)} in / {_fmt_tok(res.total_out_tokens)} out{tps_part}"
    tok_sess = f"{_fmt_tok(agent.session_in_tokens)} in / {_fmt_tok(agent.session_out_tokens)} out"
    console.print(
        f"\n[dim]Model: {res.model} | Steps: {len(res.tool_events)} | "
        f"Tokens: {tok_turn} | Session: {tok_sess} | {ctx_badge} | Time: {res.elapsed_s}s[/dim]\n"
    )
    if not _retried and _refusal_fallback(console, agent, res.answer, interactive=True):
        return _run_turn(console, agent, prompt, images=images, show_thinking=show_thinking,
                         auto_yes=auto_yes, _retried=True)
    return 0


def _repl(
    console: Console,
    agent: OllamaWebAgent,
    session_store: SessionStore,
    memory_store: MemoryStore,
    show_thinking: bool = False,
    auto_yes: bool = False,
    resume_selector: str | None = None,
    explicit_model: bool = False,
) -> int:
    ok_ollama, msg_ollama = agent.check_ollama()
    ok_sx, _ = agent.toolbox.check_searxng()

    current_session_id: str | None = None
    current_session_name: str = ""
    resumed_data: dict[str, Any] | None = None
    pending_images: list[tuple[str, str]] = []  # (base64, label)

    if resume_selector is not None:
        loaded = session_store.load(resume_selector)
        if loaded:
            resumed_data = loaded
            current_session_id = str(loaded.get("session_id") or "")
            current_session_name = str(loaded.get("name") or current_session_id)
            if not explicit_model and loaded.get("model"):
                agent.model = str(loaded["model"])
            agent.load_session_messages(
                loaded.get("messages") or [],
                loaded.get("last_sources") or [],
                loaded.get("token_stats") or {},
            )
        else:
            console.print(
                f"[yellow]No saved session matched '{resume_selector}'. Starting a fresh session.[/yellow]"
            )

    backend_badge = (
        "[green]SearXNG (local)[/green]"
        if ok_sx
        else "[yellow]DDG / curl fallback (SearXNG offline)[/yellow]"
        if agent.toolbox.allow_ddg_fallback
        else "[red]SearXNG OFFLINE[/red]"
    )
    actions_badge = (
        f"[green]{agent.policy.mode}[/green]"
        if agent.allow_actions
        else "[yellow]read-only[/yellow]"
    )
    mem_count = len(memory_store.list_items())
    session_count = len(session_store.list_sessions())
    proj_badge = (
        ", ".join(p.name for p in agent.project_context_files)
        if agent.project_context_files
        else "none"
    )

    device_badge = "[yellow]CPU-only[/yellow]" if agent.cpu_only else "[green]GPU[/green]"
    llm_badge = (
        f"[yellow]{agent.backend_label()}[/yellow]"
        if agent._using_fallback
        else f"[green]{agent.backend_label()}[/green]"
        if ok_ollama
        else f"[red]{agent.backend_label()} (DOWN)[/red]"
    )
    if agent._detect_backend() == "colibri":
        lean_txt = "lean" if agent.lean_active() else "full tools"
        device_badge = (f"Colibri [bold]{agent.profile}[/bold], {lean_txt}" if agent.profile
                        else f"Colibri, {lean_txt}") + " [dim]- /fast /expert /lean[/dim]"
    console.print(
        Panel.fit(
            f"[bold cyan]Ollama Web & Workspace Agent[/bold cyan]\n"
            f"Backend: {llm_badge} | Model: [bold]{agent.model}[/bold] ({device_badge}) | Search: {backend_badge}\n"
            f"Think: [bold]{'on' if agent.think else 'off'}[/bold] | Actions: {actions_badge} | "
            f"Dir: [bold]{agent.cwd}[/bold] (context: {proj_badge})\n"
            f"Memory: [bold]{mem_count}[/bold] | Sessions: [bold]{session_count}[/bold]\n"
            f"[dim]Type your question, or /help (/backend, /cd, /image, /paste, /compact, /cpu, /save, /resume, /exit)[/dim]",
            border_style="cyan",
        )
    )

    if resumed_data:
        _print_resume_recap(console, resumed_data)

    if not ok_ollama:
        console.print("[red]Warning:[/red] " + msg_ollama)
    elif agent._using_fallback:
        console.print(
            f"[yellow]Failover:[/yellow] Primary server ({agent.primary_url}) unreachable — "
            f"using local {agent.backend_label()}. Run [bold]/backend primary[/bold] to retry the server."
        )

    def _warn_if_no_vision() -> None:
        caps = agent.model_capabilities(agent.model)
        if caps and "vision" not in caps:
            console.print(
                f"[yellow]Note:[/yellow] '{agent.model}' does not advertise vision support. "
                "Switch to a vision model with `/model qwen3.5:4b` or `/model gemma4:12b`."
            )

    prompt_session = _build_prompt_session(agent)
    try:
        from prompt_toolkit.formatted_text import HTML as _PT_HTML
    except Exception:
        _PT_HTML = None

    while True:
        try:
            for note in agent.jobs.poll_finished("cli"):
                console.print(f"[bold cyan]Job finished:[/bold cyan] [dim]{note}[/dim]")
            if pending_images:
                labels = ", ".join(lbl for _, lbl in pending_images)
                console.print(f"[magenta]Attached ({len(pending_images)}): {labels}[/magenta] [dim](/clear-images to drop)[/dim]")
            if prompt_session is not None and _PT_HTML is not None:
                prompt = prompt_session.prompt(_PT_HTML("<ansigreen><b>you&gt;</b></ansigreen> ")).strip()
            else:
                prompt = console.input("[bold green]you>[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Bye![/dim]")
            return 0

        if not prompt:
            continue

        skip_route_once = False
        if prompt.startswith("/"):
            parts = prompt.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/exit", "/quit", "/q"):
                if current_session_id:
                    console.print(
                        f"[dim]Session saved as '{current_session_name or current_session_id}'. "
                        f"Resume anytime with: ollama-web -r {current_session_id}[/dim]"
                    )
                console.print("[dim]Bye![/dim]")
                return 0
            if cmd == "/help":
                console.print(
                    "[bold]Workspace, Bookmarks & Vision:[/bold]\n"
                    "  /go [alias]              Jump to a bookmarked project (/go video|whatif|agent, --add, --remove)\n"
                    "  /cd <folder>             Switch working directory & auto-load CLAUDE.md/GEMINI.md/AGENTS.md\n"
                    "  /git-all                 Check git branch/sync status across all bookmarked repos\n"
                    "  /skills                  List reusable prompt skills in skills/\n"
                    "  /skill <name> [notes]    Run a reusable skill prompt with optional extra instructions\n"
                    "  /copy [code|#]           Copy last answer, last code block ('code'), or source # to clipboard\n"
                    "  /open <# or url>         Open source # or URL in your browser (and copy URL to clipboard)\n"
                    "  /context                 Show working directory, loaded project docs & context token usage\n"
                    "  /compact                 Summarize conversation history to free up context window\n"
                    "  /image <path> [question] Attach a local image (or immediately ask about it)\n"
                    "  /draw [flags] <prompt>   Generate an image (--sdxl|--comfyui|--agy, --size WxH, --steps N, --out path)\n"
                    "  /paste [question]        Attach a Windows clipboard screenshot (or immediately ask about it)\n"
                    "  /clear-images            Remove any queued image attachments\n"
                    "\n[bold]Sessions & Memory:[/bold]\n"
                    "  /save [name]             Save/rename this conversation so you can resume it later\n"
                    "  /sessions                List saved conversations\n"
                    "  /resume [name or #]      Resume latest or chosen saved conversation\n"
                    "  /delete <name or #>      Delete a saved conversation\n"
                    "  /remember <fact>         Save a persistent fact across all future sessions\n"
                    "  /memory                  View persistent cross-session memory\n"
                    "  /forget <# or keyword>   Remove a persistent memory item (--all to clear)\n"
                    "\n[bold]Consult Cloud Agents:[/bold]\n"
                    "  /claude [flags] <prompt> Ask Claude Code directly (--readonly or --agent; default advisory)\n"
                    "  /agy [flags] <prompt>    Ask Antigravity directly (--auto for edits; default plan)\n"
                    "\n[bold]Models, Search & Safety:[/bold]\n"
                    "  /fast                    Colibri: switch to the fast model (default)\n"
                    "  /expert                  Colibri: switch to the expert model (bigger, slower; history kept)\n"
                    "  /profile [name]          Colibri: list profiles, or switch to one (colibri_models.json)\n"
                    "  /lean [on|off|auto]      Lean mode: short prompt + file tools only (auto = on for Colibri)\n"
                    "  /model <name>            Switch Ollama model\n"
                    "  /models                  List installed models, capabilities & notes\n"
                    "  /backend [primary|fallback|<url>]  Check or switch backend (Colibri server <-> local Ollama)\n"
                    "  /note <model> <comment>  Set/update the 'Best Used For' note for a model\n"
                    "  /allow [prefix]          View/add pre-approved commands (/allow --remove <prefix>)\n"
                    "  /actions                 Toggle file writes, downloads & command execution on/off\n"
                    "  /gpu                     Show GPU VRAM usage & loaded Ollama models\n"
                    "  /net                     Diagnose internet access (proxy, TLS, reachability, SearXNG)\n"
                    "  /weather <place>         Quick forecast, e.g. /weather Brighton, IL\n"
                    "  /cpu                     Toggle CPU-only mode (0 MiB VRAM so GPU jobs like Qwen3-TTS run full speed)\n"
                    "  /unload                  Evict Ollama models from GPU VRAM immediately\n"
                    "  /mode [plan|ask|accept-edits|auto]  Show or switch permission mode\n"
                    "  /undo                    Undo the file edits from the last turn that made any (repeat to go further)\n"
                    "  /todo                    Show the agent's current task list\n"
                    "  /router [auto|suggest|off]  Show or set automatic model routing (/model auto resumes it)\n"
                    "  /uncensored [on|off|retry|auto|ask|never]  Uncensored model: pin it, retry the last\n"
                    "                           prompt on it, or set what happens when a model refuses (alias /unc)\n"
                    "  /jobs                    List recent background jobs & their log files\n"
                    "  /tail [job#|PID] [lines] Show latest output lines of a background job log\n"
                    "  /kill <PID>              Stop a running background job process tree\n"
                    "  /think                   Toggle model thinking mode on/off\n"
                    "  /search <query>          Run a direct SearXNG search (no LLM)\n"
                    "  /fetch <url>             Fetch & preview cleaned text from a URL or online PDF\n"
                    "  /download <url> [dest]   Directly download a file to disk\n"
                    "  /sources                 Show sources from the last answer\n"
                    "  /stats                   Show detailed session token usage & tok/s (alias: /tokens)\n"
                    "  /status                  Check Ollama, SearXNG & workspace health\n"
                    "  /clear                   Start a fresh new conversation\n"
                    "  /exit                    Quit"
                )
                continue
            if cmd == "/cd":
                if not arg:
                    console.print(f"Current directory: [bold]{agent.cwd}[/bold]. Usage: /cd <folder>")
                    continue
                ok, info = agent.set_cwd(arg.strip('"').strip("'"))
                if not ok:
                    console.print(f"[red]{info}[/red]")
                else:
                    ctx_list = ", ".join(p.name for p in agent.project_context_files) or "none"
                    console.print(
                        f"[green]Changed directory to:[/green] [bold]{info}[/bold] "
                        f"[dim](project context: {ctx_list})[/dim]"
                    )
                continue
            if cmd == "/context":
                _print_context_info(console, agent, memory_store)
                continue
            if cmd == "/compact":
                with console.status(f"[cyan]{agent.model}[/cyan] compacting conversation...", spinner="dots"):
                    ok, summary, before_n, after_n = agent.compact_history()
                if not ok:
                    console.print(f"[yellow]{summary}[/yellow]")
                else:
                    console.print(
                        Panel(
                            Markdown(summary),
                            title=f"Compacted ({before_n} messages -> {after_n})",
                            border_style="cyan",
                        )
                    )
                    if current_session_id:
                        session_store.save(
                            session_id=current_session_id,
                            messages=agent.messages,
                            model=agent.model,
                            think=agent.think,
                            name=current_session_name,
                            sources=agent.last_sources,
                        )
                continue
            if cmd == "/clear-images":
                pending_images.clear()
                console.print("[dim]Cleared queued images.[/dim]")
                continue
            if cmd == "/image":
                if not arg:
                    console.print("Usage: /image <path_to_image> [optional question]")
                    continue
                try:
                    tokens = shlex.split(arg, posix=False)
                except ValueError:
                    tokens = arg.split(maxsplit=1)
                img_path = tokens[0].strip('"').strip("'")
                follow_q = " ".join(tokens[1:]).strip() if len(tokens) > 1 else ""
                try:
                    b64, label = encode_image_file(img_path, agent.cwd)
                except Exception as exc:
                    console.print(f"[red]{exc}[/red]")
                    continue
                pending_images.append((b64, label))
                _warn_if_no_vision()
                if follow_q:
                    prompt = follow_q
                else:
                    console.print(f"[green]Attached image:[/green] {label}. Type your question next.")
                    continue
            elif cmd == "/paste":
                try:
                    b64, label = grab_clipboard_image()
                except Exception as exc:
                    console.print(f"[red]{exc}[/red]")
                    continue
                pending_images.append((b64, label))
                _warn_if_no_vision()
                if arg:
                    prompt = arg
                else:
                    console.print(f"[green]Attached clipboard image:[/green] {label}. Type your question next.")
                    continue
            elif cmd == "/save":
                if len(agent.messages) <= 1:
                    console.print("[yellow]Nothing to save yet — ask a question first.[/yellow]")
                    continue
                if arg:
                    current_session_id, _ = session_store.rename_or_save_as(
                        old_session_id=current_session_id,
                        new_name=arg,
                        messages=agent.messages,
                        model=agent.model,
                        think=agent.think,
                        sources=agent.last_sources,
                        token_stats=agent.get_token_stats(),
                    )
                    current_session_name = arg
                else:
                    if not current_session_id:
                        first_user = next(
                            (m.get("content", "") for m in agent.messages if m.get("role") == "user"),
                            "",
                        )
                        current_session_id = session_store.make_new_id(first_user)
                        current_session_name = current_session_id
                    session_store.save(
                        session_id=current_session_id,
                        messages=agent.messages,
                        model=agent.model,
                        think=agent.think,
                        name=current_session_name,
                        sources=agent.last_sources,
                        token_stats=agent.get_token_stats(),
                    )
                console.print(
                    f"[green]Saved session:[/green] [bold]{current_session_name}[/bold] "
                    f"[dim](resume with: ollama-web -r {current_session_id})[/dim]"
                )
                continue
            elif cmd == "/sessions":
                _print_sessions(console, session_store, active_id=current_session_id or "")
                continue
            elif cmd == "/resume":
                loaded = session_store.load(arg or "latest")
                if not loaded:
                    console.print(
                        f"[yellow]No saved session found matching '{arg or 'latest'}'.[/yellow]"
                    )
                    continue
                current_session_id = str(loaded.get("session_id") or "")
                current_session_name = str(loaded.get("name") or current_session_id)
                if loaded.get("model"):
                    agent.model = str(loaded["model"])
                agent.load_session_messages(
                    loaded.get("messages") or [],
                    loaded.get("last_sources") or [],
                )
                _print_resume_recap(console, loaded)
                continue
            elif cmd == "/delete":
                if not arg:
                    console.print("Usage: /delete <session name or #>")
                    continue
                removed = session_store.delete(arg)
                if not removed:
                    console.print(f"[yellow]No saved session matched '{arg}'.[/yellow]")
                else:
                    if current_session_id == removed.session_id:
                        current_session_id = None
                        current_session_name = ""
                    console.print(f"[dim]Deleted session: {removed.name}[/dim]")
                continue
            elif cmd == "/remember":
                if not arg:
                    console.print("Usage: /remember <fact to remember across sessions>")
                    continue
                ok, msg = memory_store.add(arg)
                console.print(f"[green]Remembered:[/green] {msg}" if ok else f"[yellow]{msg}[/yellow]")
                continue
            elif cmd == "/memory":
                _print_memory(console, memory_store)
                continue
            elif cmd == "/forget":
                if not arg:
                    console.print("Usage: /forget <# or keyword>  (or /forget --all)")
                    continue
                ok, msg = memory_store.remove(arg)
                console.print(f"[dim]{msg}[/dim]" if ok else f"[yellow]{msg}[/yellow]")
                continue
            elif cmd == "/actions":
                agent.allow_actions = not agent.allow_actions
                state = "enabled (prompt + allowlist)" if agent.allow_actions else "disabled (read-only)"
                console.print(f"[cyan]Local actions (write/edit, download, run_command):[/cyan] {state}")
                continue
            elif cmd == "/allow":
                if not arg:
                    _print_allowlist(console)
                    continue
                prefixes, blocked = _load_allowlist()
                if arg.startswith("--remove "):
                    target = arg[len("--remove "):].strip()
                    new_prefixes = [p for p in prefixes if p.lower() != target.lower()]
                    if len(new_prefixes) == len(prefixes):
                        console.print(f"[yellow]Prefix not found in allowlist:[/yellow] {target}")
                    else:
                        _save_allowlist(new_prefixes, blocked)
                        console.print(f"[dim]Removed '{target}' from pre-approved commands.[/dim]")
                else:
                    prefixes.append(arg)
                    _save_allowlist(prefixes, blocked)
                    console.print(f"[green]Added '{arg}' to pre-approved commands.[/green]")
                continue
            elif cmd == "/note":
                note_parts = arg.split(maxsplit=1)
                if len(note_parts) < 2:
                    console.print(
                        "Usage: /note <model> <comment>  (or /note <model> --clear to remove)"
                    )
                    continue
                target_model, comment = note_parts[0].strip(), note_parts[1].strip()
                notes = _load_model_notes()
                if comment == "--clear":
                    notes.pop(target_model, None)
                    _save_model_notes(notes)
                    console.print(f"[dim]Cleared custom note for {target_model}.[/dim]")
                else:
                    notes[target_model] = comment
                    _save_model_notes(notes)
                    console.print(f"[green]Saved note for {target_model}:[/green] {comment}")
                continue
            elif cmd == "/clear":
                agent.reset()
                current_session_id = None
                current_session_name = ""
                pending_images.clear()
                console.print("[dim]Started a fresh conversation (previous saved sessions are untouched).[/dim]")
                continue
            elif cmd == "/gpu":
                _print_gpu(console, agent)
                continue
            elif cmd == "/net":
                _print_net(console, agent)
                continue
            elif cmd == "/weather":
                agent.toolbox.reset_turn()
                res = agent.toolbox.get_weather(arg)
                if res.get("error"):
                    console.print(f"[red]{res['error']}[/red]")
                    if res.get("similar_places_found"):
                        console.print("[dim]Found: " + "; ".join(res["similar_places_found"]) + "[/dim]")
                else:
                    cur = res["current"]
                    console.print(f"[bold]{res['place']}[/bold] - {cur['conditions']}, {cur['temperature']} "
                                  f"(feels {cur['feels_like']}), wind {cur['wind']}, humidity {cur['humidity']}")
                    for d in res["forecast"]:
                        console.print(f"  {d['date']}: {d['conditions']}, {d['low']} to {d['high']}, "
                                      f"{d['precip_chance']} chance of precipitation")
                continue
            elif cmd == "/cpu":
                agent.set_cpu_only(not agent.cpu_only)
                if agent.cpu_only:
                    console.print(
                        "[yellow]CPU-only mode: ON[/yellow] (0 MiB VRAM — safe to chat while Qwen3-TTS uses your GPU).\n"
                        "[dim]Tip: `/model qwen3.5:2b` is the fastest model on CPU.[/dim]"
                    )
                else:
                    console.print("[green]CPU-only mode: OFF[/green] (GPU acceleration restored on next turn).")
                continue
            elif cmd == "/draw":
                if not arg.strip():
                    st = image_gen_status()
                    table = Table(title="Image Generation Backends (/draw)", show_header=True)
                    table.add_column("Backend", style="bold cyan", no_wrap=True)
                    table.add_column("Status", no_wrap=True)
                    table.add_column("Details")
                    table.add_row(
                        "sdxl",
                        "[green]READY[/green]" if st["sdxl"]["available"] else "[red]MISSING[/red]",
                        f"Local SDXL (auto fp32 on GTX 16xx) — {st['sdxl']['script']}",
                    )
                    table.add_row(
                        "comfyui",
                        "[green]RUNNING[/green]" if st["comfyui"]["available"] else "[yellow]STOPPED[/yellow]",
                        f"{st['comfyui']['url']} (start: {st['comfyui']['start_script']})",
                    )
                    table.add_row(
                        "agy",
                        "[green]READY[/green]" if st["agy"]["available"] else "[red]MISSING[/red]",
                        "Cloud Antigravity image generator (uses cloud quota)",
                    )
                    console.print(table)
                    console.print(
                        "[dim]Usage: /draw [--sdxl|--comfyui|--agy] [--size WxH] [--steps N] [--out file.png] <prompt>[/dim]"
                    )
                    continue
                try:
                    tokens = shlex.split(arg)
                except ValueError:
                    tokens = arg.split()
                d_backend = "auto"
                d_w = 0
                d_h = 0
                d_steps = 0
                d_out = ""
                prompt_tokens: list[str] = []
                i = 0
                while i < len(tokens):
                    tok = tokens[i]
                    if tok in ("--sdxl", "--comfyui", "--agy"):
                        d_backend = tok[2:]
                    elif tok == "--size" and i + 1 < len(tokens):
                        i += 1
                        parts_sz = tokens[i].lower().split("x")
                        if len(parts_sz) == 2 and parts_sz[0].isdigit() and parts_sz[1].isdigit():
                            d_w, d_h = int(parts_sz[0]), int(parts_sz[1])
                    elif tok == "--steps" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
                        i += 1
                        d_steps = int(tokens[i])
                    elif tok == "--out" and i + 1 < len(tokens):
                        i += 1
                        d_out = tokens[i]
                    else:
                        prompt_tokens.append(tok)
                    i += 1
                d_prompt = " ".join(prompt_tokens).strip()
                if not d_prompt:
                    console.print("[yellow]Please provide a prompt after /draw.[/yellow]")
                    continue
                chosen_b = resolve_backend(d_backend)
                if chosen_b in ("sdxl", "comfyui"):
                    unloaded = agent.unload_vram()
                    if unloaded:
                        console.print(f"[dim]Unloaded Ollama VRAM first: {', '.join(unloaded)}[/dim]")
                console.print(f"[cyan]Generating image with {chosen_b}...[/cyan]")
                res = generate_image_tool(
                    prompt=d_prompt,
                    cwd=agent.cwd,
                    backend=chosen_b,
                    output_path=d_out,
                    width=d_w,
                    height=d_h,
                    steps=d_steps,
                )
                if res.get("error"):
                    console.print(f"[red]Image generation failed ({chosen_b}):[/red] {res['error']}")
                else:
                    kb = (res.get("size_bytes") or 0) / 1024
                    console.print(
                        f"[green]Saved[/green] {res['path']} ({kb:.0f} KB, {res.get('elapsed_s', '?')}s via {chosen_b})"
                    )
                continue
            elif cmd == "/unload":
                unloaded = agent.unload_vram()
                gpu_now = get_gpu_status()
                if unloaded:
                    console.print(f"[green]Unloaded from VRAM:[/green] {', '.join(unloaded)}")
                else:
                    console.print("[dim]No Ollama models needed unloading.[/dim]")
                console.print(f"[dim]GPU now: {gpu_now}[/dim]")
                continue
            elif cmd == "/mode":
                if arg and arg.strip() in ("plan", "ask", "accept-edits", "auto"):
                    agent.policy.mode = arg.strip()
                    agent.messages[0] = {"role": "system", "content": agent._system_prompt()}
                    console.print(f"[green]Permission mode: {agent.policy.mode}[/green]")
                else:
                    console.print(
                        f"Mode: [bold]{agent.policy.mode}[/bold]  (plan = read-only planning, ask = approve edits and commands, "
                        "accept-edits = auto-approve file edits in the working folder, auto = approve all except "
                        "high-stakes: deletes, git push, scheduled tasks, uploads, cloud consults)"
                    )
                continue
            elif cmd == "/router":
                if arg.strip() in ("auto", "suggest", "off"):
                    agent.router.mode = arg.strip()
                    agent.router.pinned = False
                console.print(agent.router.status())
                continue
            elif cmd in ("/uncensored", "/unc"):
                r = agent.router
                sub = arg.strip().lower()
                target = r.uncensored_model()
                if sub in ("auto", "ask", "off", "never"):
                    r.refusal_mode = "off" if sub == "never" else sub
                    console.print(f"[green]Refusal fallback: {r.refusal_mode}[/green] "
                                  "(auto = retry refusals on the uncensored model, ask = ask first, off = never)")
                    continue
                if sub in ("on", "retry") and not target:
                    console.print("[yellow]No uncensored model installed. Try: ollama pull huihui_ai/qwen3-abliterated:8b "
                                  "(or edit the \"uncensored\" list in routing.json).[/yellow]")
                    continue
                if sub == "on":
                    agent.set_model(target)
                    r.pinned = True
                    console.print(f"[green]Uncensored mode on: {target} (pinned).[/green] /uncensored off to leave.")
                    continue
                if sub == "off":
                    # "/uncensored off" leaves uncensored mode; "/uncensored never" disables the fallback
                    r.pinned = False
                    r.uncensored_until_turn = 0
                    if r.is_uncensored() and r.default_model in r.installed():
                        agent.set_model(r.default_model)
                    console.print(f"[green]Uncensored mode off - back on {agent.model}, auto-routing resumed.[/green] "
                                  "(/uncensored never disables the automatic refusal fallback.)")
                    continue
                if sub == "retry":
                    last = getattr(agent, "_turn_user_msg", None)
                    if not last or not agent.rollback_last_turn():
                        console.print("[yellow]Nothing to retry (no previous turn in this session, or it was compacted).[/yellow]")
                        continue
                    old = agent.model
                    agent.set_model(target)
                    r.note_fallback()
                    console.print(f"[dim cyan]Retrying the last prompt on {target} (was {old})...[/dim cyan]")
                    prompt = str(last.get("content") or "")
                    for b64 in last.get("images") or []:
                        pending_images.append((b64, "retried image"))
                    skip_route_once = True
                    # fall through to run the turn
                else:
                    state = "on (pinned)" if r.pinned and r.is_uncensored() else "off"
                    console.print(
                        f"Uncensored mode: [bold]{state}[/bold] | refusal fallback: [bold]{r.refusal_mode}[/bold] | "
                        f"model: [bold]{target or '(none installed)'}[/bold]\n"
                        "  /uncensored on|off        pin / unpin the uncensored model\n"
                        "  /uncensored retry         re-run your last prompt on it\n"
                        "  /uncensored auto|ask|never  what to do when a model refuses"
                    )
                    continue
            elif cmd == "/todo":
                console.print(agent.todos.render() or "[dim]No task list yet.[/dim]")
                continue
            elif cmd == "/undo":
                restored, skipped = agent.undo_last_edits()
                for path in restored:
                    if path not in skipped:
                        done = "Restored" if path.exists() else "Removed (it was new)"
                        console.print(f"[green]{done}:[/green] {escape(str(path))}")
                for path, why in skipped.items():
                    part = "Only partly undone" if path in restored else "Left alone"
                    console.print(f"[yellow]{part}:[/yellow] {escape(str(path))} ({escape(why)})")
                if not restored and not skipped:
                    console.print("[dim]No file edits to undo in this session.[/dim]")
                else:
                    console.print("[dim]Only the agent's file edits are undone, not changes made by commands.[/dim]")
                continue
            elif cmd == "/jobs":
                _print_jobs(console)
                continue
            elif cmd == "/tail":
                t_parts = arg.split()
                selector = t_parts[0] if len(t_parts) >= 1 else "latest"
                n_lines = int(t_parts[1]) if len(t_parts) >= 2 and t_parts[1].isdigit() else 30
                ok, title, body = tail_job_log(LOGS_DIR, selector=selector, lines=n_lines)
                if not ok:
                    console.print(f"[yellow]{body}[/yellow]")
                else:
                    console.print(Panel(Text(body), title=title, border_style="blue"))
                continue
            elif cmd == "/kill":
                if not arg or not arg.strip().isdigit():
                    console.print("Usage: /kill <PID>  (run /jobs to see PIDs)")
                    continue
                target_pid = int(arg.strip())
                ans = console.input(f"[bold yellow]Stop background job PID {target_pid}? \\[y/N]: [/bold yellow]").strip().lower()
                if ans not in ("y", "yes"):
                    console.print("[dim]Cancelled.[/dim]")
                    continue
                ok, msg = kill_job_pid(target_pid)
                console.print(f"[green]{msg}[/green]" if ok else f"[red]{msg}[/red]")
                continue
            elif cmd == "/go":
                if not arg:
                    _print_projects(console, agent.cwd)
                    continue
                projects = load_projects(PROJECTS_FILE)
                if arg.startswith("--add "):
                    add_parts = arg[len("--add "):].strip().split(maxsplit=1)
                    if len(add_parts) < 2:
                        console.print("Usage: /go --add <alias> <folder_path>")
                        continue
                    alias, folder = add_parts[0].lower(), add_parts[1].strip('"').strip("'")
                    projects[alias] = folder
                    save_projects(PROJECTS_FILE, projects)
                    console.print(f"[green]Bookmarked:[/green] {alias} -> {folder}")
                    continue
                if arg.startswith("--remove "):
                    alias = arg[len("--remove "):].strip().lower()
                    if alias in projects:
                        projects.pop(alias)
                        save_projects(PROJECTS_FILE, projects)
                        console.print(f"[dim]Removed bookmark '{alias}'.[/dim]")
                    else:
                        console.print(f"[yellow]Bookmark not found:[/yellow] {alias}")
                    continue
                alias = arg.strip().lower()
                if alias not in projects:
                    console.print(f"[yellow]Unknown project alias '{alias}'. Run /go to list bookmarks.[/yellow]")
                    continue
                ok, info = agent.set_cwd(projects[alias])
                if not ok:
                    console.print(f"[red]{info}[/red]")
                else:
                    ctx_list = ", ".join(p.name for p in agent.project_context_files) or "none"
                    console.print(
                        f"[green]Switched to [{alias}]:[/green] [bold]{info}[/bold] "
                        f"[dim](project context: {ctx_list})[/dim]"
                    )
                continue
            elif cmd == "/git-all":
                _print_git_all(console)
                continue
            elif cmd == "/copy":
                last_asst = next(
                    (m.get("content", "") for m in reversed(agent.messages) if m.get("role") == "assistant" and m.get("content")),
                    "",
                )
                target_arg = arg.strip().lower()
                if target_arg == "code":
                    blocks = extract_code_blocks(last_asst)
                    if not blocks:
                        console.print("[yellow]No fenced code block found in the last answer.[/yellow]")
                        continue
                    ok, msg = copy_to_clipboard(blocks[-1])
                elif target_arg.isdigit():
                    idx = int(target_arg)
                    if 1 <= idx <= len(agent.last_sources):
                        url = agent.last_sources[idx - 1]["url"]
                        ok, msg = copy_to_clipboard(url)
                        if ok:
                            msg = f"Copied source #{idx}: {url}"
                    else:
                        console.print(f"[yellow]No source #{idx}. Run /sources to list sources.[/yellow]")
                        continue
                else:
                    ok, msg = copy_to_clipboard(last_asst)
                console.print(f"[green]{msg}[/green]" if ok else f"[red]{msg}[/red]")
                continue
            elif cmd == "/open":
                if not arg:
                    console.print("Usage: /open <source # or https://url>  (run /sources to see numbers)")
                    continue
                target_url = arg.strip()
                if target_url.isdigit():
                    idx = int(target_url)
                    if 1 <= idx <= len(agent.last_sources):
                        target_url = agent.last_sources[idx - 1]["url"]
                    else:
                        console.print(f"[yellow]No source #{idx}. Run /sources to see available sources.[/yellow]")
                        continue
                ok, msg = open_in_browser(target_url)
                console.print(f"[green]{msg}[/green]" if ok else f"[red]{msg}[/red]")
                continue
            elif cmd == "/skills":
                _print_skills(console)
                continue
            elif cmd == "/skill":
                if not arg:
                    _print_skills(console)
                    continue
                sk_parts = arg.split(maxsplit=1)
                sk_name = sk_parts[0].strip()
                sk_extra = sk_parts[1].strip() if len(sk_parts) > 1 else ""
                ok, resolved_name, body = load_skill(SKILLS_DIR, sk_name)
                if not ok:
                    console.print(f"[yellow]{body}[/yellow]")
                    continue
                console.print(f"[cyan]Running skill:[/cyan] [bold]{resolved_name}[/bold]")
                prompt = f"{body}\n\nUser request:\n{sk_extra}" if sk_extra else body
                # Fall through to execute the skill prompt in the normal turn loop!
            elif cmd in ("/stats", "/tokens"):
                _print_stats(console, agent)
                continue
            elif cmd == "/status":
                _print_status(console, agent)
                continue
            elif cmd == "/models":
                _print_models(console, agent)
                continue
            elif cmd == "/backend":
                sub = arg.strip()
                sub_low = sub.lower()
                if not sub:
                    _print_backend(console, agent)
                elif sub_low in ("primary", "colibri", "retry", "server"):
                    ok_sw, msg_sw = agent.switch_to_primary()
                    console.print(f"[green]{msg_sw}[/green]" if ok_sw else f"[yellow]{msg_sw}[/yellow]")
                elif sub_low in ("fallback", "ollama", "local"):
                    ok_sw, msg_sw = agent.switch_to_fallback()
                    console.print(f"[green]{msg_sw}[/green]" if ok_sw else f"[yellow]{msg_sw}[/yellow]")
                else:
                    ok_sw, msg_sw = agent.switch_backend_url(sub)
                    console.print(f"[green]{msg_sw}[/green]" if ok_sw else f"[red]{msg_sw}[/red]")
                continue
            elif cmd == "/sources":
                _print_sources(console, agent.last_sources)
                continue
            elif cmd in ("/fast", "/expert", "/profile"):
                name = cmd[1:] if cmd != "/profile" else arg.strip().lower()
                if not name:
                    _print_profiles(console, agent)
                    continue
                _switch_profile(console, agent, name)
                continue
            elif cmd == "/lean":
                choice = arg.strip().lower()
                if choice in ("on", "off", "auto"):
                    agent.lean = {"on": True, "off": False, "auto": None}[choice]
                    agent.messages[0] = {"role": "system", "content": agent._system_prompt()}
                state = "on" if agent.lean_active() else "off"
                setting = "auto" if agent.lean is None else ("on" if agent.lean else "off")
                tools = ", ".join(t["function"]["name"] for t in agent.tool_specs())
                console.print(f"[cyan]Lean mode:[/cyan] {state} (setting: {setting}). "
                              f"[dim]Tools offered: {tools}[/dim]")
                if not choice:
                    console.print("[dim]Usage: /lean on|off|auto (off = full tool set: web search, images, jobs...; "
                                  "much slower on a CPU model)[/dim]")
                continue
            elif cmd == "/think":
                agent.think = not agent.think
                console.print(f"[cyan]Thinking mode:[/cyan] {'on' if agent.think else 'off'}")
                continue
            elif cmd == "/model":
                if not arg:
                    console.print(f"Current model: [bold]{agent.model}[/bold]. Usage: /model <name>")
                    continue
                if arg.strip().lower() == "auto":
                    agent.router.pinned = False
                    console.print("[green]Auto model routing resumed.[/green]\n" + agent.router.status())
                    continue
                caps = agent.set_model(arg)
                agent.router.pinned = True
                console.print("[dim](Model pinned - auto-routing paused. /model auto resumes it.)[/dim]")
                if caps and "tools" not in caps:
                    console.print(
                        f"[yellow]Warning:[/yellow] '{arg}' does not advertise native tool calling (capabilities: {caps})."
                    )
                else:
                    console.print(f"[green]Switched model to:[/green] {arg}")
                continue
            elif cmd == "/search":
                if not arg:
                    console.print("Usage: /search <query>")
                    continue
                res = agent.toolbox.search(arg)
                if res.get("error"):
                    console.print(f"[red]{res['error']}[/red]")
                else:
                    for idx, item in enumerate(res.get("results", []), 1):
                        console.print(f"[bold]{idx}. {item['title']}[/bold]")
                        console.print(f"   [blue]{item['url']}[/blue]")
                        if item.get("snippet"):
                            console.print(f"   [dim]{item['snippet']}[/dim]")
                continue
            elif cmd == "/fetch":
                if not arg:
                    console.print("Usage: /fetch <url>")
                    continue
                res = agent.toolbox.fetch_webpage(arg, max_chars=4000)
                if res.get("error"):
                    console.print(f"[red]{res['error']}[/red]")
                else:
                    console.print(Panel(res["content"][:2000], title=res.get("title", arg)))
                continue
            elif cmd == "/claude":
                if not arg:
                    console.print("Usage: /claude [--readonly|--agent] <question for Claude Code>")
                    continue
                c_mode = "advisory"
                c_prompt = arg
                if c_prompt.startswith("--readonly "):
                    c_mode = "readonly"
                    c_prompt = c_prompt[len("--readonly "):].strip()
                elif c_prompt.startswith("--agent "):
                    c_mode = "agent"
                    c_prompt = c_prompt[len("--agent "):].strip()
                with console.status(f"[magenta]Consulting Claude Code ({c_mode})...[/magenta]", spinner="dots"):
                    res = consult_claude(c_prompt, cwd=agent.cwd, mode=c_mode)
                if res.get("error"):
                    console.print(f"[red]Claude Code error:[/red] {res['error']}")
                else:
                    reply = res.get("response", "")
                    console.print(
                        Panel(
                            Markdown(reply or "_(empty)_"),
                            title=f"Claude Code ({res['mode']}/{res['model']}, {res['elapsed_s']}s)",
                            border_style="magenta",
                        )
                    )
                    agent.messages.append({"role": "user", "content": f"[Consulted Claude Code ({c_mode})]: {c_prompt}"})
                    agent.messages.append({"role": "assistant", "content": f"[Claude Code reply]:\n{reply}"})
                    if not current_session_id:
                        current_session_id = session_store.make_new_id(c_prompt)
                        current_session_name = current_session_id
                    session_store.save(
                        session_id=current_session_id,
                        messages=agent.messages,
                        model=agent.model,
                        think=agent.think,
                        name=current_session_name,
                        sources=agent.last_sources,
                        token_stats=agent.get_token_stats(),
                    )
                continue
            elif cmd in ("/agy", "/antigravity"):
                if not arg:
                    console.print("Usage: /agy [--auto] <question for Antigravity>")
                    continue
                a_mode = "plan"
                a_prompt = arg
                if a_prompt.startswith("--auto "):
                    a_mode = "auto"
                    a_prompt = a_prompt[len("--auto "):].strip()
                elif a_prompt.startswith("--accept-edits "):
                    a_mode = "accept-edits"
                    a_prompt = a_prompt[len("--accept-edits "):].strip()
                with console.status(f"[magenta]Consulting Antigravity ({a_mode})...[/magenta]", spinner="dots"):
                    res = consult_antigravity(a_prompt, cwd=agent.cwd, mode=a_mode)
                if res.get("error"):
                    console.print(f"[red]Antigravity error:[/red] {res['error']}")
                else:
                    reply = res.get("response", "")
                    console.print(
                        Panel(
                            Markdown(reply or "_(empty)_"),
                            title=f"Antigravity ({res['mode']}, {res['elapsed_s']}s)",
                            border_style="cyan",
                        )
                    )
                    agent.messages.append({"role": "user", "content": f"[Consulted Antigravity ({a_mode})]: {a_prompt}"})
                    agent.messages.append({"role": "assistant", "content": f"[Antigravity reply]:\n{reply}"})
                    if not current_session_id:
                        current_session_id = session_store.make_new_id(a_prompt)
                        current_session_name = current_session_id
                    session_store.save(
                        session_id=current_session_id,
                        messages=agent.messages,
                        model=agent.model,
                        think=agent.think,
                        name=current_session_name,
                        sources=agent.last_sources,
                        token_stats=agent.get_token_stats(),
                    )
                continue
            elif cmd == "/download":
                dl_parts = arg.split(maxsplit=1)
                if not dl_parts or not dl_parts[0]:
                    console.print("Usage: /download <url> [destination_path]")
                    continue
                dl_url = dl_parts[0].strip()
                dl_dest = dl_parts[1].strip() if len(dl_parts) > 1 else ""
                with console.status(f"[yellow]Downloading {dl_url}...[/yellow]", spinner="dots"):
                    res = agent.toolbox.download_file(dl_url, dl_dest)
                if res.get("error"):
                    console.print(f"[red]{res['error']}[/red]")
                else:
                    kb = res["bytes"] / 1024
                    size_s = f"{kb / 1024:.2f} MB" if kb >= 1024 else f"{kb:.1f} KB"
                    console.print(
                        f"[green]Downloaded[/green] ({size_s}) -> [bold]{res['path']}[/bold]\n"
                        f"[dim]SHA-256: {res['sha256']}[/dim]"
                    )
                continue
            else:
                console.print(f"[yellow]Unknown command: {cmd}. Type /help for options.[/yellow]")
                continue

        turn_images = [b64 for b64, _ in pending_images] if pending_images else None
        pending_images.clear()

        if not skip_route_once:
            _route_before_turn(console, agent, prompt, bool(turn_images), interactive=True)
        rc = _run_turn(
            console,
            agent,
            prompt,
            images=turn_images,
            show_thinking=show_thinking,
            auto_yes=auto_yes,
            _retried=skip_route_once,
        )
        _route_after_turn(console, agent, interactive=True)
        if rc == 0:
            if not current_session_id:
                current_session_id = session_store.make_new_id(prompt)
                current_session_name = current_session_id
            session_store.save(
                session_id=current_session_id,
                messages=agent.messages,
                model=agent.model,
                think=agent.think,
                name=current_session_name,
                sources=agent.last_sources,
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ollama-web",
        description="Local agentic web-research & workspace CLI for Ollama powered by SearXNG.",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional one-shot question. Omit to launch interactive chat.",
    )
    parser.add_argument(
        "-m", "--model",
        default=None,
        help=f"Ollama model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "-r", "--resume",
        nargs="?",
        const="latest",
        default=None,
        help="Resume the latest saved conversation, or pass a session name/number.",
    )
    parser.add_argument(
        "--sessions",
        action="store_true",
        help="List all saved conversation sessions and exit.",
    )
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Attach one or more local image files for vision models (repeatable).",
    )
    parser.add_argument(
        "--think",
        action="store_true",
        help="Enable model thinking/reasoning tokens (slower, deeper reasoning).",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="Display the model's reasoning block above the answer.",
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=DEFAULT_CTX,
        help=f"Context window size num_ctx (default: {DEFAULT_CTX})",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=40,
        help="Maximum tool steps per turn (default: 40; a loop guard stops repeated/failing calls).",
    )
    parser.add_argument(
        "--searxng-url",
        default=DEFAULT_SEARXNG,
        help=f"SearXNG base URL (default: {DEFAULT_SEARXNG})",
    )
    parser.add_argument(
        "--ollama-url",
        default=None,
        help=f"Primary backend URL (Colibri or Ollama; default: {DEFAULT_OLLAMA})",
    )
    parser.add_argument(
        "--fallback-url",
        default=None,
        help=f"Fallback backend URL if primary is unreachable (default: {DEFAULT_FALLBACK or 'none'})",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable automatic failover to local Ollama if the primary backend is unreachable.",
    )
    profile_group = parser.add_mutually_exclusive_group()
    profile_group.add_argument(
        "--fast",
        dest="profile",
        action="store_const",
        const="fast",
        help="Use the fast Colibri model (the default; see colibri_models.json).",
    )
    profile_group.add_argument(
        "--expert",
        dest="profile",
        action="store_const",
        const="expert",
        help="Use the expert Colibri model (bigger and slower). Switch any time with /expert and /fast.",
    )
    profile_group.add_argument(
        "--profile",
        dest="profile",
        default=None,
        help="Use a named Colibri profile from colibri_models.json.",
    )
    lean_group = parser.add_mutually_exclusive_group()
    lean_group.add_argument(
        "--lean",
        dest="lean",
        action="store_const",
        const=True,
        default=None,
        help="Lean mode: short prompt and only the file tools (automatic on Colibri).",
    )
    lean_group.add_argument(
        "--full",
        dest="lean",
        action="store_const",
        const=False,
        help="Full tool set (web search, images, jobs...) even on Colibri. Much slower on a CPU model.",
    )
    parser.add_argument(
        "--strict-searxng",
        action="store_true",
        help="Disable DuckDuckGo fallback if SearXNG is offline.",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Run Ollama on CPU only (num_gpu=0, uses 0 MiB VRAM so GPU jobs run undisturbed).",
    )
    parser.add_argument(
        "--router",
        choices=["auto", "suggest", "off"],
        default=None,
        help="Model routing: auto (switch on clear signals, ask on weaker ones; default), suggest (always ask), off. "
        "Passing -m pins that model.",
    )
    parser.add_argument(
        "--uncensored",
        action="store_true",
        help="Start on the uncensored (abliterated) model from routing.json and pin it.",
    )
    parser.add_argument(
        "--mode",
        choices=["plan", "ask", "accept-edits", "auto"],
        default=os.environ.get("OLLAMA_WEB_MODE", "accept-edits"),
        help="Permission mode: plan (read-only, propose a plan), ask (approve edits and commands), "
        "accept-edits (default: file edits inside the working folder auto-approved), auto (everything except high-stakes actions).",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Disable write/edit, download_file, and run_command tools.",
    )
    parser.add_argument(
        "-y", "--yes",
        action="store_true",
        help="Auto-approve file writes, downloads, and commands without prompting (use with care).",
    )
    parser.add_argument(
        "--plain",
        action="store_true",
        help="Plain markdown output (great for piping/scripting).",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Output structured JSON with answer, tool calls, and sources.",
    )
    parser.add_argument(
        "--git-all",
        action="store_true",
        help="Check git branch & sync status across all bookmarked projects and exit.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show health status of Ollama, SearXNG, workspace, and installed models.",
    )
    parser.add_argument(
        "--remote",
        action="store_true",
        help="Start the Remote Control web/PWA server bound to 127.0.0.1 (for Tailscale Serve or Cloudflare Access).",
    )
    parser.add_argument(
        "--remote-port",
        type=int,
        default=8765,
        help="Port for --remote server (default: 8765).",
    )
    parser.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Allowed Host header for --remote behind a tunnel (repeatable, e.g. *.ts.net).",
    )
    parser.add_argument(
        "--rotate-token",
        action="store_true",
        help="Rotate the remote access token before starting --remote.",
    )
    parser.add_argument(
        "--secure-cookies",
        action="store_true",
        help="Force Secure cookies on --remote (recommended behind HTTPS tunnels).",
    )

    args = parser.parse_args(argv)
    raw_argv = list(argv if argv is not None else sys.argv[1:])
    url_flag_given = any(a == "--ollama-url" or a.startswith("--ollama-url=") for a in raw_argv)
    effective_fallback = "" if args.no_fallback else args.fallback_url
    if args.remote:
        from .remote import run_remote_server

        remote_mode = args.mode if "--mode" in (argv or sys.argv[1:]) else "plan"
        return run_remote_server(
            port=args.remote_port,
            model=args.model or DEFAULT_MODEL,
            # None lets the remote server use the environment or the default Colibri profile.
            ollama_url=args.ollama_url if url_flag_given else None,
            fallback_url=effective_fallback,
            searxng_url=args.searxng_url,
            strict_searxng=args.strict_searxng,
            num_ctx=args.ctx,
            cpu_only=args.cpu,
            mode=remote_mode,
            rotate_token=args.rotate_token,
            allowed_hosts=args.allowed_host,
            force_secure_cookies=args.secure_cookies,
        )
    console = Console()

    session_store = SessionStore(SESSIONS_DIR)
    memory_store = MemoryStore(MEMORY_FILE)

    if args.sessions:
        _print_sessions(console, session_store)
        return 0

    if args.git_all:
        _print_git_all(console)
        return 0

    explicit_model = args.model is not None
    selected_model = args.model or DEFAULT_MODEL

    # Colibri profiles (fast / expert): used unless a backend URL was given explicitly.
    explicit_url = url_flag_given or bool(
        os.environ.get("COLIBRI_URL") or os.environ.get("OLLAMA_HOST")
    )
    profile_name = ""
    backend_url = args.ollama_url
    profile_notice = ""
    if args.profile and args.profile not in colibri_profiles.profile_names():
        console.print(f"[red]Unknown profile '{args.profile}'.[/red] "
                      f"Known: {', '.join(colibri_profiles.profile_names())}")
        return 2
    if args.profile or not explicit_url:
        profile_name, p_url, profile_notice = colibri_profiles.resolve(args.profile)
        if p_url:
            backend_url = p_url

    toolbox = WebToolbox(
        searxng_url=args.searxng_url,
        allow_ddg_fallback=not args.strict_searxng,
    )
    agent = OllamaWebAgent(
        model=selected_model,
        ollama_url=backend_url,
        fallback_url=effective_fallback,
        toolbox=toolbox,
        num_ctx=args.ctx,
        think=args.think or args.show_thinking,
        max_steps=args.max_steps,
        allow_actions=not args.read_only,
        memory_store=memory_store,
        cpu_only=args.cpu,
        permission_mode=args.mode,
        lean=args.lean,
        profile=profile_name,
    )
    if args.plain or args.as_json:
        agent.on_notice = lambda text: print(f"[notice] {text}", file=sys.stderr)
    else:
        agent.on_notice = lambda text: console.print(f"[dim cyan]{text}[/dim cyan]")
    if profile_notice and not (args.plain or args.as_json):
        console.print(f"[yellow]{profile_notice}[/yellow]")
    # Routing picks between Ollama models; a Colibri server serves one model, so it stays off there
    # (use /fast and /expert instead).
    router_mode = args.router
    if router_mode is None and agent._detect_backend() == "colibri":
        router_mode = "off"
    agent.router = ModelRouter(agent, default_model=selected_model, pinned=args.model is not None, mode=router_mode)
    if args.uncensored:
        agent.ensure_backend()
        unc = agent.router.uncensored_model()
        if unc:
            agent.set_model(unc)
            agent.router.pinned = True
        else:
            console.print("[yellow]--uncensored: no uncensored model installed "
                          "(ollama pull huihui_ai/qwen3-abliterated:8b).[/yellow]")

    if args.status:
        _print_status(console, agent)
        return 0

    cli_images: list[str] | None = None
    if args.image:
        encoded: list[str] = []
        for img_path in args.image:
            try:
                b64, _ = encode_image_file(img_path, agent.cwd)
                encoded.append(b64)
            except Exception as exc:
                console.print(f"[red]Failed to load image '{img_path}':[/red] {exc}")
                return 1
        cli_images = encoded

    if args.prompt:
        agent.ensure_backend()
        if args.resume is not None:
            loaded = session_store.load(args.resume)
            if loaded:
                if not explicit_model and loaded.get("model"):
                    agent.model = str(loaded["model"])
                agent.load_session_messages(
                    loaded.get("messages") or [],
                    loaded.get("last_sources") or [],
                )
        question = " ".join(args.prompt).strip()
        if not (args.plain or args.as_json):
            _route_before_turn(console, agent, question, bool(cli_images), interactive=False)
        elif agent.router.mode != "off" and not agent.router.pinned:
            d = agent.router.decide(question, bool(cli_images), agent.cwd)
            if d.action == "switch":
                agent.set_model(d.target)
        rc = _run_turn(
            console,
            agent,
            question,
            images=cli_images,
            plain=args.plain,
            as_json=args.as_json,
            show_thinking=args.show_thinking,
            auto_yes=args.yes,
        )
        if rc == 0 and args.resume is not None:
            loaded = session_store.load(args.resume)
            sid = str((loaded or {}).get("session_id") or args.resume)
            sname = str((loaded or {}).get("name") or sid)
            session_store.save(
                session_id=sid,
                messages=agent.messages,
                model=agent.model,
                think=agent.think,
                name=sname,
                sources=agent.last_sources,
            )
        return rc

    return _repl(
        console,
        agent,
        session_store=session_store,
        memory_store=memory_store,
        show_thinking=args.show_thinking,
        auto_yes=args.yes,
        resume_selector=args.resume,
        explicit_model=explicit_model,
    )


if __name__ == "__main__":
    raise SystemExit(main())
