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

### Workspace & Vision
- `/cd <folder>` — switch working directory and auto-load `CLAUDE.md`/`GEMINI.md`/`AGENTS.md`
- `/context` — show working directory, loaded project docs, and context token usage
- `/compact` — summarize conversation history to free up context window
- `/image <path> [question]` — attach a local image (or immediately ask about it)
- `/paste [question]` — grab a screenshot from your Windows clipboard
- `/clear-images` — clear queued image attachments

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
- `/gpu` / `/unload` / `/jobs` — check GPU VRAM, evict Ollama from VRAM on demand, and track background GPU/render jobs (GPU-heavy jobs like Qwen3-TTS auto-unload Ollama VRAM before starting and stay unloaded while running)
- `/think` — toggle model reasoning mode on/off
- `/search <query>` / `/fetch <url>` / `/download <url> [dest]` / `/sources` — direct web tools
- `/status` / `/clear` / `/exit`

## Managing SearXNG

```powershell
D:\Sandbox\OllamaWebAgent\start-searxng.ps1
D:\Sandbox\OllamaWebAgent\stop-searxng.ps1
```
