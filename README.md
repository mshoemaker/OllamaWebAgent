# Ollama Web Agent (Local SearXNG + Multi-Step Research CLI)

Gives your local **Ollama** models Claude / Antigravity-style agentic internet research:
- **Multi-step search & page reading:** Uses Ollama's native tool calling (`web_search`, `news_search`, `fetch_webpage`) so the model decides when to search, reads full web pages via `trafilatura`, refines queries if needed, and cites sources.
- **100% Free & Private Search Backend:** Runs a local **SearXNG** Docker container (`http://127.0.0.1:8888`) aggregating Google, Bing, DuckDuckGo, Brave, Wikipedia, GitHub, Reddit, and StackOverflow (with automatic DuckDuckGo fallback if Docker isn't running).
- **Both Interactive & Scriptable:** Launch an interactive chat REPL or run one-shot / `--plain` / `--json` commands from PowerShell or other scripts.

## Quick Start

```powershell
# Interactive web-research chat (default model: qwen3.5:4b)
ollama-web
# (alias: ask-web)

# One-shot question
ollama-web "What is the latest stable release of Python and its main new features?"

# Use a larger model or enable deeper reasoning
ollama-web -m gemma4:12b "Compare RTX 5070 vs RX 9070 XT"
ollama-web --think "Summarize today's top AI news"

# Scriptable output (plain markdown or JSON)
ollama-web --plain "Latest Remotion v4 release notes"
ollama-web --json "Current USD to EUR exchange rate"

# Resume your most recent conversation (or a named one)
ollama-web -r
ollama-web -r my-topic
ollama-web --sessions

# Check Ollama, SearXNG, and tool-capable models
ollama-web --status
```

## Interactive Commands

Inside `ollama-web`:
- `/save [name]` — save or rename the current conversation so you can resume it later
- `/sessions` — list all saved conversations (`sessions/` auto-saves after every turn)
- `/resume [name or #]` — resume the latest or a specific saved conversation
- `/delete <name or #>` — delete a saved conversation
- `/remember <fact>` — save a persistent fact across all future conversations (`memory.json`)
- `/memory` — list all saved persistent memory facts
- `/forget <# or keyword>` — remove a memory item (`--all` to clear)
- `/model <name>` — switch models on the fly (e.g., `/model gemma4:12b`)
- `/models` — list installed Ollama models, tool support, and "Best Used For" notes
- `/note <model> <comment>` — set or update a model's note (saved in `model_notes.json`)
- `/allow [prefix]` — view or add pre-approved command prefixes (`/allow --remove <prefix>` to remove)
- `/actions` — toggle `download_file` and `run_command` on/off for the session

## Local Actions & Safety (`download_file` & `run_command`)

- **Pre-approved commands ([approved_commands.json](file:///D:/Sandbox/OllamaWebAgent/approved_commands.json)):** Safe read-only commands (`dir`, `ls`, `Get-ChildItem`, `git status`, `git log`, `ollama list`, `docker ps`, `nvidia-smi`, etc.) auto-run without interrupting you.
- **Anti-chaining guard:** Any command containing pipes, redirection, subshells, or chaining (`|`, `;`, `&&`, `||`, `>`, `<`, `$(`, backticks, newlines) or high-risk patterns **always** prompts you before running, even if it starts with a pre-approved prefix.
- **Interactive approval:** For any other command, you can choose **`y`** (run once), **`a`** (always allow this prefix and save it to `approved_commands.json`), or **`N`** (deny). Downloads (`download_file`) always prompt `[y/N]` and warn before overwriting existing files.
- **Read-only mode:** Pass `--read-only` or type `/actions` inside chat to disable downloads and shell commands completely.
- `/think` — toggle reasoning mode on/off
- `/search <query>` — direct SearXNG search without calling the LLM
- `/fetch <url>` — extract clean text from any webpage
- `/sources` — list all URLs consulted in the last answer
- `/status` — check Ollama & SearXNG health
- `/clear` — reset conversation history
- `/exit` — quit

## Managing SearXNG

```powershell
# Start SearXNG (auto-starts Docker Desktop if needed)
D:\Sandbox\OllamaWebAgent\start-searxng.ps1

# Stop SearXNG
D:\Sandbox\OllamaWebAgent\stop-searxng.ps1
```

SearXNG is bound strictly to `127.0.0.1:8888` (`restart: unless-stopped`), so it stays ready whenever Docker Desktop is running.

## Environment Variables

- `OLLAMA_WEB_MODEL` — default model (default: `qwen3.5:4b`)
- `SEARXNG_URL` — SearXNG URL (default: `http://127.0.0.1:8888`)
- `OLLAMA_HOST` — Ollama server URL (default: `http://127.0.0.1:11434`)
- `OLLAMA_WEB_CTX` — context window size (default: `32768`)
