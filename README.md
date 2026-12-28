# Ollama Web & Workspace Agent (Local SearXNG + Codebase + Vision + Memory)

Gives your local **Ollama** models a Claude Code / Antigravity-style terminal experience:
- **Multi-Step Web Research & PDF Reading:** Native tool calling (`web_search`, `news_search`, `fetch_webpage`) powered by local **SearXNG** (`http://127.0.0.1:8888`, with automatic DuckDuckGo fallback), including `download_links` extraction and online/local **PDF reading**.
- **Workspace & Codebase Tools:** Native `read_file` (text + PDF), `list_files`, `grep_files`, plus `write_file` and `edit_file` with **colorized unified diff previews** whenever approval is needed.
- **Project Auto-Context:** Automatically loads `AGENTS.md`, `CLAUDE.md`, or `GEMINI.md` from your current folder (or git root), with `/cd` to jump between projects.
- **Vision, Screenshots & Image Generation:** Analyze local images (`/image <path>`, `--image <path>`) or Windows clipboard screenshots (`/paste`), and generate images with `generate_image` or `/draw [--sdxl|--comfyui|--agy]` (auto-unloading Ollama VRAM before local SDXL or ComfyUI runs).
- **Live Streaming & Context Management:** Streams rendered Markdown live as tokens generate, tracks context window usage (`Ctx: X / 32.8k`), and includes `/compact` to summarize long sessions.
- **Safe Downloads & Pre-Approved Commands:** `download_file` and `run_command` with yes / always / no approval (read-only commands never ask), a Gemini-style `approved_commands.json` allowlist, and anti-chaining guards.
- **Resumable Sessions & Persistent Memory:** Auto-saved sessions (`ollama-web -r`, `/save`, `/sessions`, `/resume`) plus cross-session memory (`/remember`, `/memory`, `save_memory`).
- **Enlist Claude Code or Antigravity:** Ask Ollama to consult Claude Code (`ask_claude`) or Antigravity (`ask_antigravity`) with `[y/N]` quota-safe approval, or call them directly via `/claude <prompt>` and `/agy <prompt>`.

## Working Like Claude Code / Antigravity

These behaviours make a small local model work carefully on real, multi-step tasks:

| Feature | What it does |
|---|---|
| **Safe edits** | `edit_file` targets must be **unique** (or pass `replace_all: true`); `multi_edit` applies several edits to one file all-or-nothing. A file must be **read before it is edited**, and an edit is refused if the file **changed on disk** since it was read. |
| **Self-verification** | `view_image` lets the model look at images it produced (rendered frames, charts, thumbnails); non-vision models get a description from a local vision model. **Post-edit checks** run after every edit (Python `py_compile` and JSON syntax by default; add your own in `.ollama-web/hooks.json`, see `hooks.example.json`) and failures go straight back to the model. |
| **Plans & loop guard** | `todo_write` keeps a visible task list (shown to the model every step, `/todo` for you). Step budget is 40 per turn; a **loop guard** blocks the 3rd identical call and stops after 4 failing calls in a row. |
| **Background jobs** | `run_command background:true` runs detached with an **exit-code marker**; the model gets an **automated notice when a job finishes**, can `wait_for_job` until a log line matches a regex, chain jobs with `after_pid`, and `stop_job` (whole process tree). Finished jobs are also announced at your prompt. |
| **Permission modes** | `--mode` / `/mode`: `plan` (read-only, proposes a plan), `ask` (approve edits and commands), `accept-edits` (**default**; file edits inside the working folder auto-approved), `auto` (everything auto-approved **except high-stakes actions**: deletes, `git push/reset/clean`, scheduled tasks, uploads/publishing, outward network writes, cloud consults, and writes outside the working folder). |
| **Context management** | Auto-compacts at ~80% of `num_ctx`, keeping the **last turns verbatim**. Huge tool outputs are saved to `scratch/tool_outputs/` and the model sees head/tail + a path it can `read_file`. |
| **Reliable shells** | `run_command` takes `shell: powershell | cmd | bash` and always returns the **real exit code** (PowerShell native-stderr is never fatal). The model is told to write multi-line work into `scratch/` scripts instead of fragile inline commands. |
| **Local expert first** | `ask_local_expert` consults a bigger local model (`qwen3-coder:30b`, `gemma4:26b`, ... or `OLLAMA_WEB_EXPERT_MODEL`) before spending cloud quota on Claude/Antigravity. |
| **Typed memory** | `save_memory` stores a type (`user`, `feedback`, `project`, `reference`) plus **Why** and **How to apply**; memory is grouped by type in the prompt. |
| **Git & skills** | `git_status` tool + "never commit/push unless asked" rule. Skills can declare `when_to_use:` and `args:` in front-matter; the model sees the skill list and can `load_skill` itself. |

### When it asks

- **Never asks:** reading and searching, read-only commands (`ls`, `Get-Content`, `git status`, `git log | Select-Object -First 5`, ...), and in the default `accept-edits` mode, file edits inside the working folder.
- **Asks, with an "always" answer:** other commands (saved to `approved_commands.json`), edits elsewhere (that folder, this session), new downloads into the working folder (that site, this session), and local image generation (this session).
- **Always asks** (unless started with `-y`): high-stakes commands, unless you pre-approved that exact action (`/allow git push`; a broad `/allow git` doesn't count); sensitive files (`.env`, `.git`, hooks); and cloud consults.

`/undo` rolls back the file edits from the last turn that made any; repeat it to go further back. It covers this session's `write_file` / `edit_file` / `multi_edit` changes, not files changed by commands, and it leaves a file alone if it has changed since. It is a terminal command, not available in remote sessions.

Press **Shift+Tab** at the prompt to change mode, or set `OLLAMA_WEB_MODE` (for example `auto`) to change the default. Remote sessions keep their own, stricter default (`plan`).

### Automatic model routing

Before each prompt the agent picks the most suitable installed model with fast keyword/folder rules (no extra model call), configured in [`routing.json`](routing.json):

| Signal | Behaviour |
|---|---|
| Image attached and the current model can't see | switches to a vision model (even if pinned) |
| Clear coding task (stack trace, failing tests, code fences, file names; or code words inside a code repo) | **switches** to the code model and says so in one line |
| Weaker coding hint, or a planning/analysis question | prints a one-line **tip** and carries on (then stays quiet for 4 turns); `/router suggest` **asks** instead |
| Two everyday prompts in a row on a big model | switches back to the fast default model |
| The model struggled (loop guard or 3+ failed tool calls) | tips a bigger model for the next try (`/router suggest` asks) |

### Refusal fallback (uncensored model)

If the model answers with a refusal ("I can't help with that", "against my guidelines", "helpful and harmless"...), the agent drops that turn from history and **re-runs your prompt on an abliterated (refusal-removed) model**, then stays on it for a few turns so follow-ups don't refuse again. Configure in `routing.json`:

| Key | Meaning |
|---|---|
| `uncensored` | preference list (default `huihui_ai/qwen3-abliterated:4b` - fully on a 6 GB GPU at ~27 tok/s - then the `:8b`, ~6 tok/s at 32k context) |
| `refusal_fallback` | `auto` (retry at once), `ask`, or `off` |
| `stay_uncensored_turns` | turns to stay before routing may return to the default model |

Commands: `/uncensored` (alias `/unc`) shows status; `/uncensored on|off` pins/unpins the uncensored model; `/uncensored retry` re-runs your last prompt on it; `/uncensored auto|ask|never` sets the fallback. Start pinned with `ollama-web --uncensored`. A model you pinned with `-m`/`/model` is never swapped silently - you're asked first.

It never switches in the middle of a task (an open task list turns a switch into a question). `-m <model>` or `/model <name>` pins a model and pauses routing; `/model auto` resumes; `/router auto|suggest|off` changes the behaviour; `/router` shows what's installed per category. In `--plain/--json` one-shots only automatic switches happen (no prompts).

Tests: `.venv\Scripts\python.exe tests\test_agentic.py` and `tests\test_router.py`

## Install

```powershell
irm https://raw.githubusercontent.com/mshoemaker/OllamaWebAgent/main/install.ps1 | iex
```

This installs `ollama-web`, `ask-web` and `ollama-web-remote` for your user, in their own environment (via
[uv](https://docs.astral.sh/uv/), which is installed if missing). No Python, git or admin rights needed. You also
need [Ollama](https://ollama.com/download) and a model: `ollama pull qwen3.5:4b`. Run the command again to upgrade.

From a clone, the script installs that copy and takes options:

```powershell
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Model qwen3.5:4b -SearXNG   # pull a model, start local search (Docker)
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Uninstall                   # -Purge also deletes your data
```

An installed copy keeps its settings, skills, sessions and memory in `%LOCALAPPDATA%\OllamaWebAgent` (move it with
`OLLAMA_WEB_HOME`), including `start-searxng.ps1` / `stop-searxng.ps1`. When run from a clone, the repo folder is used as before.

Ollama has no plugin system: the apps in `ollama launch` are built into Ollama itself, so this can't be added there
without a change to Ollama.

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
- `/skills` / `/skill <name> [notes]` — list and run reusable `.md` prompt skills in `skills/` (`debug`, `init-project`, `commit`, `code-review`, ...)
- `/copy [code|#]` — copy last answer, last fenced code block, or source URL `#` straight to Windows clipboard
- `/open <# or url>` — open source `#` or any URL in your browser (and copy it to clipboard)
- `/context` — show working directory, loaded project docs, and context token usage
- `/compact` — summarize conversation history to free up context window
- `/image <path> [question]` — attach a local image (or immediately ask about it)
- `/draw [--sdxl|--comfyui|--agy] [--size WxH] [--steps N] [--out path] <prompt>` — generate an image via local SDXL, local ComfyUI, or Antigravity (run `/draw` with no args to check backend status)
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
- `/backend [primary|fallback|<url>]` — inspect or switch inference backends (auto-fails over from `COLIBRI_URL` to local Ollama `http://127.0.0.1:11434` at startup or mid-session; override with `--fallback-url` / `--no-fallback` or `OLLAMA_FALLBACK_URL`)
- `/allow [prefix]` / `/allow --remove <prefix>` — manage pre-approved commands ([approved_commands.json](file:///D:/Sandbox/OllamaWebAgent/approved_commands.json))
- `/actions` — toggle file writes, downloads, and shell commands on/off
- `/gpu` / `/cpu` / `/unload` / `/jobs` / `/tail` / `/kill` — check GPU VRAM, toggle CPU-only mode (`num_gpu=0`, 0 MiB VRAM), evict Ollama VRAM on demand, and monitor/stop background GPU/render jobs
- `/net` — diagnose internet access (proxy, certificates, reachability, SearXNG); `/weather <place>` — quick forecast
- `/stats` (alias `/tokens`) — show per-turn & cumulative session token usage and `tok/s`
- `/think` — toggle model reasoning mode on/off
- `/search <query>` / `/fetch <url>` / `/download <url> [dest]` / `/sources` — direct web tools
- `/status` / `/clear` / `/exit`

## Corporate networks (proxy / firewall)

Browsers and Electron apps such as Antigravity reach the internet at work because they use the Windows
system proxy, its auto-config (PAC) script, your Windows login for proxy authentication, and the Windows
certificate store. Plain Python does none of that, so without setup every lookup times out.

**Ask IT before routing this tool through the company proxy.** Automated traffic from an unfamiliar
program (especially retries against blocked sites) can trip security monitoring.

1. Run `/net`. It shows which proxy and certificate store the agent uses, whether Windows uses a PAC script,
   and whether a few public sites are reachable.
2. Point the agent at the proxy, in priority order:
   - `OLLAMA_WEB_PROXY=http://proxy.company.com:8080` (use `direct` to force no proxy), or
   - the usual `HTTPS_PROXY` / `HTTP_PROXY`, or
   - nothing: a static proxy set in Windows Internet Options is picked up automatically.
3. If the proxy needs your Windows login (NTLM/Kerberos, HTTP 407), nothing more is needed. Once a
   proxy is configured, the agent falls back to Windows' built-in `curl.exe`, which signs in with your
   Windows account (SSPI), for searches (Bing/Google News RSS), page fetches and downloads. If Windows
   only has an auto-config (PAC) script and no proxy address, find the address (ask IT, or read it from
   the PAC file) and set `OLLAMA_WEB_PROXY`. You can also run
   [px](https://github.com/genotrance/px) and set `OLLAMA_WEB_PROXY=http://127.0.0.1:3128`.
4. HTTPS inspection: the agent trusts the Windows certificate store (via `truststore`), which includes
   the company root CA. To use a specific PEM file instead, set `OLLAMA_WEB_CA_BUNDLE`.
5. SearXNG runs in Docker and needs the proxy too. Uncomment `outgoing.proxies` in
   `searxng/settings.yml` (see `settings.example.yml`). If you don't, leave `--strict-searxng` off so
   search falls back to DuckDuckGo through the agent's own proxy settings.

Local traffic (Ollama, SearXNG on 127.0.0.1) never goes through the proxy.

When the internet can't be reached, the first failure stops all web tools for the rest of that turn.
The agent then tells you it couldn't connect and why, instead of retrying or guessing. Weather questions
use the built-in `get_weather` tool (Open-Meteo, no key; also `/weather Brighton, IL`), which matches
the state so the right Brighton is found.

## Limiting CPU threads

On a machine without a usable GPU, Ollama runs the model on the CPU with every core. If the PC becomes unstable under that load, cap it with the user environment variable `OLLAMA_WEB_NUM_THREAD` (for example `4`); it is sent to Ollama as `num_thread` on every request. Unset, Ollama picks.

## Managing SearXNG

```powershell
D:\Sandbox\OllamaWebAgent\start-searxng.ps1
D:\Sandbox\OllamaWebAgent\stop-searxng.ps1
```

## Remote Control (Web & Mobile PWA)

Drive `OllamaWebAgent` from your phone or another browser over **Tailscale (`tailscale serve`)** or **Cloudflare Tunnel + Access**:

```powershell
# Local web UI only (http://127.0.0.1:8765, defaults to read-only `plan` mode)
ollama-web --remote
# or: ollama-web-remote --mode ask --allowed-host server.your-tailnet.ts.net --secure-cookies

# Background server + tunnel helpers:
.\start-remote.ps1 -Tunnel tailscale
.\start-remote.ps1 -Tunnel cloudflare   # quick test tunnel (forced to plan mode)
.\stop-remote.ps1
```

Key security & mobile features:
- **Private by default:** binds strictly to `127.0.0.1`, requires a persisted 32-byte access token (`%USERPROFILE%\.ollama-web-remote-token`, rotatable via `--rotate-token`), exchanges it for an `HttpOnly; SameSite=Strict` session cookie with login rate-limiting and `Host`/`Origin` validation.
- **Safe remote policy:** defaults to read-only `plan` mode (`ask` and `accept-edits` available; `auto` disabled unless `--allow-remote-auto` is passed), ignores `approved_commands.json`, blocks reading secret files (`.ollama-web-remote-token`, `.ssh/id_*`), and always requires approval for sensitive edits (`hooks.json`, `.git/`, `.env`).
- **Mobile-first PWA:** live streaming, Stop button (cancels in-flight streams and kills foreground command trees), WebSocket replay/resync across disconnects, image uploads, and full untruncated unified-diff Approve/Deny cards with auto-deny countdowns.
- **XSS-hardened Markdown:** HTML-escapes all model/web output first, blocks remote Markdown images, and enforces `script-src 'self'` CSP.

Tests: `.venv\Scripts\python.exe tests\test_remote.py`
