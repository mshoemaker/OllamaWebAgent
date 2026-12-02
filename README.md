# Ollama Web & Workspace Agent (Local SearXNG + Codebase + Vision + Memory)

Gives your local **Ollama** models a Claude Code / Antigravity-style terminal experience:
- **Multi-Step Web Research & PDF Reading:** Native tool calling (`web_search`, `news_search`, `fetch_webpage`) powered by local **SearXNG** (`http://127.0.0.1:8888`, with automatic DuckDuckGo fallback), including `download_links` extraction and online/local **PDF reading**.
- **Workspace & Codebase Tools:** Native `read_file` (text + PDF), `list_files`, `grep_files`, plus `write_file` and `edit_file` with **colorized unified diff previews** and `[y/N]` approval.
- **Project Auto-Context:** Automatically loads `AGENTS.md`, `CLAUDE.md`, or `GEMINI.md` from your current folder (or git root), with `/cd` to jump between projects.
- **Vision & Screenshots:** Analyze local images (`/image <path>`, `--image <path>`) or Windows clipboard screenshots (`/paste`) with vision-capable models like `qwen3.5:4b` and `gemma4:12b`.
- **Live Streaming & Context Management:** Streams rendered Markdown live as tokens generate, tracks context window usage (`Ctx: X / 32.8k`), and includes `/compact` to summarize long sessions.
- **Safe Downloads & Pre-Approved Commands:** `download_file` and `run_command` with `[y/N/a]` approval, a Gemini-style `approved_commands.json` allowlist, and anti-chaining guards.
- **Resumable Sessions & Persistent Memory:** Auto-saved sessions (`ollama-web -r`, `/save`, `/sessions`, `/resume`) plus cross-session memory (`/remember`, `/memory`, `save_memory`).
- **Enlist Claude Code or Antigravity:** Ask Ollama to consult Claude Code (`ask_claude`) or Antigravity (`ask_antigravity`) with `[y/N]` quota-safe approval, or call them directly via `/claude <prompt>` and `/agy <prompt>`.

## Quick Start

```powershell
# Interactive chat (default model: qwen3.5:4b)
ollama-web
# (alias: ask-web)

# Resume your most recent conversation (or a named one)
ollama-web -r
ollama-web -r my-topic
ollama-web --sessions

# One-shot web or vision query
ollama-web "What is the latest stable release of Python?"
ollama-web --image screenshot.png "What error is shown here?"

# Use a larger model or enable deeper reasoning
ollama-web -m gemma4:12b --think "Review this architecture"

# Scriptable output (plain markdown or JSON)
ollama-web --plain "Latest Remotion release notes"
ollama-web --json "Current gold spot price"

# Check Ollama, SearXNG, workspace, and installed models
ollama-web --status
```

## Interactive Commands

### Workspace, Bookmarks & Vision
- `/go [alias]` — jump to a bookmarked repo (`video`, `whatif`, `agent`; manage with `--add` / `--remove` in [projects.json](file:///D:/Sandbox/OllamaWebAgent/projects.json))
- `/cd <folder>` — switch working directory and auto-load `CLAUDE.md`/`GEMINI.md`/`AGENTS.md`
- `/git-all` (or `ollama-web --git-all`) — check branch & push/commit sync status across all bookmarked repos
- `/skills` / `/skill <name> [notes]` — list and run reusable `.md` prompt skills in `skills/`
- `/copy [code|#]` — copy last answer, last fenced code block, or source URL `#` straight to Windows clipboard
- `/open <# or url>` — open source `#` or any URL in your browser (and copy it to clipboard)
- `/context` — show working directory, loaded project docs, and context token usage
- `/compact` — summarize conversation history to free up context window
- `/image <path> [question]` — attach a local image (or immediately ask about it)
- `/paste [question]` — grab a screenshot from your Windows clipboard
- `/clear-images` — clear queued image attachments
- **Terminal input (`prompt_toolkit`):** persistent Up/Down history across restarts, Tab completion for `/commands`, `/model`, `/go`, and `/skill`, plus multi-line paste.

### Sessions & Memory
- `/save [name]` — save/rename the current conversation
- `/sessions` — list saved conversations
- `/resume [name or #]` — resume latest or specific conversation
- `/delete <name or #>` — delete a saved conversation
- `/remember <fact>` — save a persistent cross-session fact (`memory.json`)
- `/memory` / `/forget <# or keyword>` — view or remove persistent memory

### Consult Cloud Agents
- `/claude [--readonly|--agent] <prompt>` — consult Claude Code directly (default `advisory`) and inject the reply into your chat
- `/agy [--auto] <prompt>` (alias `/antigravity`) — consult Antigravity directly (default `plan`) and inject the reply into your chat
- Or ask Ollama in plain English (*"Ask Claude to review this"* / *"Ask Antigravity how to fix this"*) — Ollama will prompt `[y/N]` before calling them.

### Models, Search & Safety
- `/model <name>` / `/models` / `/note <model> <comment>` — switch models and edit "Best Used For" notes
- `/allow [prefix]` / `/allow --remove <prefix>` — manage pre-approved commands ([approved_commands.json](file:///D:/Sandbox/OllamaWebAgent/approved_commands.json))
- `/actions` — toggle file writes, downloads, and shell commands on/off
- `/gpu` / `/cpu` / `/unload` / `/jobs` / `/tail` / `/kill` — check GPU VRAM, toggle CPU-only mode (`num_gpu=0`, 0 MiB VRAM), evict Ollama VRAM on demand, and monitor/stop background GPU/render jobs
- `/stats` (alias `/tokens`) — show per-turn & cumulative session token usage and `tok/s`
- `/think` — toggle model reasoning mode on/off
- `/search <query>` / `/fetch <url>` / `/download <url> [dest]` / `/sources` — direct web tools
- `/status` / `/clear` / `/exit`

## Managing SearXNG

```powershell
D:\Sandbox\OllamaWebAgent\start-searxng.ps1
D:\Sandbox\OllamaWebAgent\stop-searxng.ps1
```
