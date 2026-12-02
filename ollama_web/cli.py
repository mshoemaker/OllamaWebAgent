"""Command-line interface (interactive REPL & one-shot mode) for Ollama Web Agent."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .agent import OllamaWebAgent, ToolEvent
from .memory import MemoryStore, SessionStore
from .search import (
    DEFAULT_ALWAYS_PROMPT_SUBSTRINGS,
    WebToolbox,
    is_command_preapproved,
    is_high_risk_command,
    resolve_download_path,
    suggest_command_prefix,
)

DEFAULT_MODEL = os.environ.get("OLLAMA_WEB_MODEL", "qwen3.5:4b")
DEFAULT_SEARXNG = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8888")
DEFAULT_OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_CTX = int(os.environ.get("OLLAMA_WEB_CTX", "32768"))
PROJECT_ROOT = Path(__file__).resolve().parent.parent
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
    # Deduplicate preserving order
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
    # Sensible auto-hint for newly pulled models without a custom note yet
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
        return f"Read: {args.get('url', '')}"
    if name == "download_file":
        dest = args.get("destination") or "(current folder)"
        return f"Download: {args.get('url', '')} -> {dest}"
    if name == "run_command":
        return f"Run: {args.get('command', '')}"
    if name == "save_memory":
        return f"Remember: {args.get('fact', '')}"
    return f"{name}({args})"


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


def _print_resume_recap(console: Console, data: dict[str, Any]) -> None:
    """Show the last 2 user/assistant exchanges so the user sees where they left off."""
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
        "[dim]Note: Commands with pipes/chaining (|, ;, &&, >, $() etc.) always ask for approval.[/dim]"
    )


def _print_status(console: Console, agent: OllamaWebAgent) -> None:
    ok_ollama, msg_ollama = agent.check_ollama()
    ok_sx, msg_sx = agent.toolbox.check_searxng()

    table = Table(title="Ollama Web Agent Status", show_header=True)
    table.add_column("Component", style="cyan")
    table.add_column("Status")
    table.add_column("Details")

    table.add_row(
        "Ollama",
        "[green]OK[/green]" if ok_ollama else "[red]DOWN[/red]",
        msg_ollama,
    )
    table.add_row(
        "SearXNG",
        "[green]OK[/green]" if ok_sx else "[yellow]OFFLINE (DDG fallback active)[/yellow]"
        if agent.toolbox.allow_ddg_fallback
        else "[red]DOWN[/red]",
        msg_sx,
    )
    table.add_row(
        "Active Model",
        "[cyan]SELECTED[/cyan]",
        f"{agent.model} (ctx={agent.num_ctx}, think={agent.think})",
    )
    prefixes, _ = _load_allowlist()
    table.add_row(
        "Local Actions",
        "[green]ENABLED[/green]" if agent.allow_actions else "[yellow]READ-ONLY[/yellow]",
        f"download_file + run_command ({len(prefixes)} pre-approved command prefixes)"
        if agent.allow_actions
        else "Downloads and shell commands disabled",
    )
    console.print(table)

    if ok_ollama:
        _print_models(console, agent)


def _print_models(console: Console, agent: OllamaWebAgent) -> None:
    models = agent.list_models()
    notes = _load_model_notes()
    table = Table(title="Installed Ollama Models", show_header=True)
    table.add_column("Model", style="bold", no_wrap=True)
    table.add_column("Size", justify="right", no_wrap=True)
    table.add_column("Tools", no_wrap=True)
    table.add_column("Think", no_wrap=True)
    table.add_column("Best Used For")

    for m in models:
        marker = " *" if m["name"] == agent.model else ""
        note = _describe_model(m["name"], m["size_gb"], notes)
        table.add_row(
            f"{m['name']}{marker}",
            f"{m['size_gb']:.1f} GB",
            "[green]Yes[/green]" if m["supports_tools"] else "[red]No[/red]",
            "[green]Yes[/green]" if m["supports_thinking"] else "[dim]No[/dim]",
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
    status: Any | None,
    auto_yes: bool = False,
    non_interactive: bool = False,
):
    """Build a human-in-the-loop approval callback with pre-approved command allowlist."""

    def on_approval_needed(name: str, args: dict[str, Any]) -> bool:
        if name == "run_command":
            command = str(args.get("command", "")).strip()
            prefixes, blocked = _load_allowlist()
            matched = is_command_preapproved(command, prefixes, blocked)
            if matched:
                if not non_interactive:
                    console.print(
                        f"  [dim]>[/dim] [green]Auto-approved[/green] [dim](allowlist '{matched}'): {command}[/dim]"
                    )
                return True

        if auto_yes:
            return True

        if non_interactive or not sys.stdin.isatty():
            return False

        if status is not None:
            status.stop()

        try:
            if name == "download_file":
                url = str(args.get("url", ""))
                target = resolve_download_path(url, str(args.get("destination", "")))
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
                ans = console.input("[bold yellow]Allow download? [y/N]: [/bold yellow]").strip().lower()
                return ans in ("y", "yes")

            if name == "run_command":
                command = str(args.get("command", ""))
                cwd = str(args.get("cwd", "") or Path.cwd())
                timeout = int(args.get("timeout", 60) or 60)
                high_risk = is_high_risk_command(command)
                risk_banner = (
                    "\n[bold red]HIGH RISK: This command matches a destructive or remote-execution pattern![/bold red]"
                    if high_risk
                    else ""
                )
                suggested = suggest_command_prefix(command)
                console.print(
                    Panel(
                        f"[bold]Command:[/bold] {command}\n"
                        f"[bold]Folder:[/bold]  {cwd}   [dim](timeout: {timeout}s)[/dim]{risk_banner}",
                        title="[bold red]Approval Required: Run Command[/bold red]"
                        if high_risk
                        else "[bold yellow]Approval Required: Run Command[/bold yellow]",
                        border_style="red" if high_risk else "yellow",
                    )
                )
                if high_risk or not suggested:
                    ans = console.input("[bold yellow]Run this command? [y/N]: [/bold yellow]").strip().lower()
                    return ans in ("y", "yes")

                ans = console.input(
                    f"[bold yellow]Run? [y]es once / [a]lways allow '{suggested}' / [N]o: [/bold yellow]"
                ).strip().lower()
                if ans in ("a", "always"):
                    prefixes, blocked = _load_allowlist()
                    prefixes.append(suggested)
                    _save_allowlist(prefixes, blocked)
                    console.print(f"[green]Added '{suggested}' to pre-approved commands.[/green]")
                    return True
                return ans in ("y", "yes")

            return False
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Action denied.[/dim]")
            return False
        finally:
            if status is not None:
                status.start()

    return on_approval_needed


def _run_turn(
    console: Console,
    agent: OllamaWebAgent,
    prompt: str,
    plain: bool = False,
    as_json: bool = False,
    show_thinking: bool = False,
    auto_yes: bool = False,
) -> int:
    if plain or as_json:
        approval_cb = _make_approval_handler(
            console=console,
            status=None,
            auto_yes=auto_yes,
            non_interactive=True,
        )
        try:
            res = agent.ask(prompt, on_approval_needed=approval_cb)
        except Exception as exc:
            if as_json:
                print(json.dumps({"error": str(exc)}))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return 1

        if as_json:
            print(
                json.dumps(
                    {
                        "model": res.model,
                        "elapsed_s": res.elapsed_s,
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
    approval_cb = _make_approval_handler(
        console=console,
        status=status,
        auto_yes=auto_yes,
        non_interactive=False,
    )

    def on_thinking_start(step: int) -> None:
        if step == 1:
            status.update(f"[cyan]{agent.model}[/cyan] planning research...")
        else:
            status.update(f"[cyan]{agent.model}[/cyan] synthesizing (step {step})...")

    def on_tool_start(step: int, name: str, args: dict[str, Any]) -> None:
        label = _format_tool_label(name, args)
        status.update(f"[yellow]{label}[/yellow]")

    def on_tool_done(ev: ToolEvent) -> None:
        label = _format_tool_label(ev.name, ev.arguments)
        console.print(f"  [dim]>[/dim] [yellow]{label}[/yellow] [dim]-> {ev.summary} ({ev.elapsed_s}s)[/dim]")

    try:
        with status:
            res = agent.ask(
                prompt,
                on_tool_start=on_tool_start,
                on_tool_done=on_tool_done,
                on_thinking_start=on_thinking_start,
                on_approval_needed=approval_cb,
            )
    except Exception as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1

    if show_thinking and res.thinking:
        console.print(Panel(res.thinking, title="Thinking", border_style="dim"))

    console.print()
    console.print(Markdown(res.answer or "_(empty response)_"))
    console.print(
        f"\n[dim]Model: {res.model} | Steps: {len(res.tool_events)} tool call(s) | "
        f"Sources: {len(res.sources)} | Time: {res.elapsed_s}s[/dim]\n"
    )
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
    ok_ollama, _ = agent.check_ollama()
    ok_sx, _ = agent.toolbox.check_searxng()

    current_session_id: str | None = None
    current_session_name: str = ""
    resumed_data: dict[str, Any] | None = None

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
            )
        else:
            console.print(
                f"[yellow]No saved session matched '{resume_selector}'. Starting a fresh session.[/yellow]"
            )

    backend_badge = (
        "[green]SearXNG (local)[/green]"
        if ok_sx
        else "[yellow]DuckDuckGo fallback (SearXNG offline)[/yellow]"
        if agent.toolbox.allow_ddg_fallback
        else "[red]SearXNG OFFLINE[/red]"
    )
    actions_badge = (
        "[green]prompt + allowlist[/green]"
        if agent.allow_actions
        else "[yellow]read-only[/yellow]"
    )
    mem_count = len(memory_store.list_items())
    session_count = len(session_store.list_sessions())

    console.print(
        Panel.fit(
            f"[bold cyan]Ollama Web Research Agent[/bold cyan]\n"
            f"Model: [bold]{agent.model}[/bold] | Search: {backend_badge} | "
            f"Think: [bold]{'on' if agent.think else 'off'}[/bold] | Actions: {actions_badge}\n"
            f"Memory: [bold]{mem_count}[/bold] fact(s) | Saved sessions: [bold]{session_count}[/bold]\n"
            f"[dim]Type your question, or /help for commands (/save, /sessions, /resume, /remember, /models, /exit)[/dim]",
            border_style="cyan",
        )
    )

    if resumed_data:
        _print_resume_recap(console, resumed_data)

    if not ok_ollama:
        console.print("[red]Warning:[/red] Ollama does not appear to be running at " + agent.ollama_url)

    while True:
        try:
            prompt = console.input("[bold green]you>[/bold green] ").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Bye![/dim]")
            return 0

        if not prompt:
            continue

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
                    "[bold]Commands:[/bold]\n"
                    "  /save [name]             Save/rename this conversation so you can resume it later\n"
                    "  /sessions                List saved conversations\n"
                    "  /resume [name or #]      Resume latest or chosen saved conversation\n"
                    "  /delete <name or #>      Delete a saved conversation\n"
                    "  /remember <fact>         Save a persistent fact across all future sessions\n"
                    "  /memory                  View persistent cross-session memory\n"
                    "  /forget <# or keyword>   Remove a persistent memory item (--all to clear)\n"
                    "  /model <name>            Switch Ollama model\n"
                    "  /models                  List installed models, capabilities & notes\n"
                    "  /note <model> <comment>  Set/update the 'Best Used For' note for a model\n"
                    "  /allow [prefix]          View/add pre-approved commands (/allow --remove <prefix>)\n"
                    "  /actions                 Toggle downloads & command execution on/off\n"
                    "  /think                   Toggle model thinking mode on/off\n"
                    "  /search <query>          Run a direct SearXNG search (no LLM)\n"
                    "  /fetch <url>             Fetch & preview cleaned text from a URL\n"
                    "  /download <url> [dest]   Directly download a file to disk\n"
                    "  /sources                 Show sources from the last answer\n"
                    "  /status                  Check Ollama & SearXNG health\n"
                    "  /clear                   Start a fresh new conversation\n"
                    "  /exit                    Quit"
                )
                continue
            if cmd == "/save":
                if len(agent.messages) <= 1:
                    console.print("[yellow]Nothing to save yet — ask a question first.[/yellow]")
                    continue
                if arg:
                    current_session_id, path = session_store.rename_or_save_as(
                        old_session_id=current_session_id,
                        new_name=arg,
                        messages=agent.messages,
                        model=agent.model,
                        think=agent.think,
                        sources=agent.last_sources,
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
                    path = session_store.save(
                        session_id=current_session_id,
                        messages=agent.messages,
                        model=agent.model,
                        think=agent.think,
                        name=current_session_name,
                        sources=agent.last_sources,
                    )
                console.print(
                    f"[green]Saved session:[/green] [bold]{current_session_name}[/bold] "
                    f"[dim](resume with: ollama-web -r {current_session_id})[/dim]"
                )
                continue
            if cmd == "/sessions":
                _print_sessions(console, session_store, active_id=current_session_id or "")
                continue
            if cmd == "/resume":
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
            if cmd == "/delete":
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
            if cmd == "/remember":
                if not arg:
                    console.print("Usage: /remember <fact to remember across sessions>")
                    continue
                ok, msg = memory_store.add(arg)
                if ok:
                    console.print(f"[green]Remembered:[/green] {msg}")
                else:
                    console.print(f"[yellow]{msg}[/yellow]")
                continue
            if cmd == "/memory":
                _print_memory(console, memory_store)
                continue
            if cmd == "/forget":
                if not arg:
                    console.print("Usage: /forget <# or keyword>  (or /forget --all)")
                    continue
                ok, msg = memory_store.remove(arg)
                console.print(f"[dim]{msg}[/dim]" if ok else f"[yellow]{msg}[/yellow]")
                continue
            if cmd == "/actions":
                agent.allow_actions = not agent.allow_actions
                state = "enabled (prompt + allowlist)" if agent.allow_actions else "disabled (read-only)"
                console.print(f"[cyan]Local actions (download_file & run_command):[/cyan] {state}")
                continue
            if cmd == "/allow":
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
            if cmd == "/note":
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
            if cmd == "/clear":
                agent.reset()
                current_session_id = None
                current_session_name = ""
                console.print("[dim]Started a fresh conversation (previous saved sessions are untouched).[/dim]")
                continue
            if cmd == "/status":
                _print_status(console, agent)
                continue
            if cmd == "/models":
                _print_models(console, agent)
                continue
            if cmd == "/sources":
                _print_sources(console, agent.last_sources)
                continue
            if cmd == "/think":
                agent.think = not agent.think
                console.print(f"[cyan]Thinking mode:[/cyan] {'on' if agent.think else 'off'}")
                continue
            if cmd == "/model":
                if not arg:
                    console.print(f"Current model: [bold]{agent.model}[/bold]. Usage: /model <name>")
                    continue
                caps = agent.model_capabilities(arg)
                agent.model = arg
                if caps and "tools" not in caps:
                    console.print(
                        f"[yellow]Warning:[/yellow] '{arg}' does not advertise native tool calling (capabilities: {caps})."
                    )
                else:
                    console.print(f"[green]Switched model to:[/green] {arg}")
                continue
            if cmd == "/search":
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
            if cmd == "/fetch":
                if not arg:
                    console.print("Usage: /fetch <url>")
                    continue
                res = agent.toolbox.fetch_webpage(arg, max_chars=4000)
                if res.get("error"):
                    console.print(f"[red]{res['error']}[/red]")
                else:
                    console.print(Panel(res["content"][:2000], title=res.get("title", arg)))
                continue
            if cmd == "/download":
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

            console.print(f"[yellow]Unknown command: {cmd}. Type /help for options.[/yellow]")
            continue

        rc = _run_turn(console, agent, prompt, show_thinking=show_thinking, auto_yes=auto_yes)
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
        description="Local agentic web-research CLI for Ollama powered by SearXNG.",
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
        default=8,
        help="Maximum search/fetch tool steps per turn (default: 8).",
    )
    parser.add_argument(
        "--searxng-url",
        default=DEFAULT_SEARXNG,
        help=f"SearXNG base URL (default: {DEFAULT_SEARXNG})",
    )
    parser.add_argument(
        "--ollama-url",
        default=DEFAULT_OLLAMA,
        help=f"Ollama base URL (default: {DEFAULT_OLLAMA})",
    )
    parser.add_argument(
        "--strict-searxng",
        action="store_true",
        help="Disable DuckDuckGo fallback if SearXNG is offline.",
    )
    parser.add_argument(
        "--read-only",
        action="store_true",
        help="Disable download_file and run_command tools (web research only).",
    )
    parser.add_argument(
        "-y", "--yes",
        action="store_true",
        help="Auto-approve downloads and commands without prompting (use with care).",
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
        "--status",
        action="store_true",
        help="Show health status of Ollama, SearXNG, and installed models.",
    )

    args = parser.parse_args(argv)
    console = Console()

    session_store = SessionStore(SESSIONS_DIR)
    memory_store = MemoryStore(MEMORY_FILE)

    if args.sessions:
        _print_sessions(console, session_store)
        return 0

    explicit_model = args.model is not None
    selected_model = args.model or DEFAULT_MODEL

    toolbox = WebToolbox(
        searxng_url=args.searxng_url,
        allow_ddg_fallback=not args.strict_searxng,
    )
    agent = OllamaWebAgent(
        model=selected_model,
        ollama_url=args.ollama_url,
        toolbox=toolbox,
        num_ctx=args.ctx,
        think=args.think or args.show_thinking,
        max_steps=args.max_steps,
        allow_actions=not args.read_only,
        memory_store=memory_store,
    )

    if args.status:
        _print_status(console, agent)
        return 0

    if args.prompt:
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
        rc = _run_turn(
            console,
            agent,
            question,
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
