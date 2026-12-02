"""Web search (SearXNG + optional DuckDuckGo fallback) and clean webpage fetching."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import subprocess
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urljoin, urlparse

import httpx

warnings.filterwarnings("ignore", message=".*SOCKS support in urllib3.*")
import trafilatura
from bs4 import BeautifulSoup

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)

VALID_TIME_RANGES = {"day", "week", "month", "year"}

HIGH_RISK_PATTERNS = [
    r"\brm\s+-[rf]{1,2}",
    r"\bremove-item\b.*-(recurse|force)",
    r"\bdel\b.*/[sqf]",
    r"\bformat-volume\b",
    r"\bclear-disk\b",
    r"\bshutdown\b",
    r"\brestart-computer\b",
    r"\b(iex|invoke-expression)\b",
    r"\breg\s+delete\b",
    r"\bset-executionpolicy\b",
    r"\bcurl\b.*\|\s*(sh|bash|powershell|pwsh|iex)",
    r"\biwr\b.*\|\s*(iex|invoke-expression)",
]


def is_high_risk_command(command: str) -> bool:
    """Return True if a shell command matches potentially destructive or remote-exec patterns."""
    low = (command or "").lower()
    return any(re.search(pat, low) for pat in HIGH_RISK_PATTERNS)


GPU_HEAVY_PATTERNS = [
    r"qwen.*tts|generate_qwen_voiceover|generate_audio|run_factory",
    r"\b(whisper|comfyui|stable.?diffusion|diffusers|vllm)\b",
    r"\b(nvenc|cuda|torch)\b",
]


def is_gpu_heavy_command(command: str) -> bool:
    """Return True if a command looks like a heavy GPU/CUDA job (e.g. Qwen3-TTS)."""
    low = (command or "").lower()
    return any(re.search(pat, low) for pat in GPU_HEAVY_PATTERNS)


def get_gpu_status() -> str:
    """Return a concise nvidia-smi summary or fallback message."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "nvidia-smi unavailable"


DEFAULT_ALWAYS_PROMPT_SUBSTRINGS = ["|", ";", "&&", "||", ">", "<", "$(", "`", "\n", "\r"]


def is_command_preapproved(
    command: str,
    allow_prefixes: list[str],
    always_prompt_substrings: list[str] | None = None,
) -> str | None:
    """Return the matched allowlist prefix if command is safe to auto-approve, else None."""
    cmd = (command or "").strip()
    if not cmd or is_high_risk_command(cmd):
        return None

    blocked = (
        always_prompt_substrings
        if always_prompt_substrings is not None
        else DEFAULT_ALWAYS_PROMPT_SUBSTRINGS
    )
    if any(tok in cmd for tok in blocked):
        return None

    cmd_low = cmd.lower()
    # Match longest prefix first, enforcing a clean word/space boundary
    for prefix in sorted((p.strip() for p in allow_prefixes if p.strip()), key=len, reverse=True):
        pref_low = prefix.lower()
        if cmd_low == pref_low or cmd_low.startswith(pref_low + " "):
            return prefix
    return None


def suggest_command_prefix(command: str) -> str:
    """Suggest a safe prefix to save when the user chooses 'Always allow'."""
    parts = (command or "").strip().split()
    if not parts:
        return ""
    # For multi-word CLIs like `git status`, `ollama list`, `docker ps`, keep 2 tokens
    if len(parts) >= 2 and parts[0].lower() in (
        "git", "ollama", "docker", "uv", "npm", "npx", "pip", "python", "py", "gh", "gcloud", "bq", "winget"
    ) and not parts[1].startswith("-"):
        return f"{parts[0]} {parts[1]}"
    return parts[0]


def resolve_download_path(url: str, destination: str = "") -> Path:
    """Resolve destination file path cleanly for a URL download."""
    dest = (destination or "").strip()
    parsed = urlparse(url)
    url_filename = Path(unquote(parsed.path)).name or "downloaded_file"
    # Sanitize illegal Windows filename chars
    url_filename = re.sub(r'[<>:"/\\|?*]', "_", url_filename) or "downloaded_file"

    if not dest:
        return (Path.cwd() / url_filename).resolve()

    target = Path(dest).expanduser()
    if not target.is_absolute():
        target = Path.cwd() / target

    # If user gave an existing directory or trailing slash, place file inside it
    if dest.endswith(("/", "\\")) or (target.exists() and target.is_dir()):
        target = target / url_filename

    return target.resolve()


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    engines: list[str]
    published_date: str = ""

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "engines": self.engines,
        }
        if self.published_date:
            data["published_date"] = self.published_date
        return data


def _is_safe_public_url(url: str) -> tuple[bool, str]:
    """Allow only public http/https URLs; block localhost/private IPs."""
    try:
        parsed = urlparse(url)
    except Exception as exc:
        return False, f"Invalid URL: {exc}"

    if parsed.scheme not in ("http", "https"):
        return False, f"Blocked URL scheme '{parsed.scheme}'. Only http/https allowed."

    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "URL has no hostname."

    if host in ("localhost", "localhost.localdomain") or host.endswith(".local"):
        return False, "Blocked local hostname."

    try:
        ip = ipaddress.ip_address(host)
        if not ip.is_global:
            return False, f"Blocked non-public IP address: {host}"
        return True, ""
    except ValueError:
        pass

    try:
        infos = socket.getaddrinfo(host, None)
        for info in infos:
            addr = info[4][0]
            ip = ipaddress.ip_address(addr)
            if not ip.is_global:
                return False, f"Blocked host resolving to non-public IP ({addr})."
    except socket.gaierror:
        # Let httpx surface DNS errors cleanly
        return True, ""
    except Exception:
        return True, ""

    return True, ""


class WebToolbox:
    """Provides web_search, news_search, and fetch_webpage backed by local SearXNG."""

    def __init__(
        self,
        searxng_url: str = "http://127.0.0.1:8888",
        allow_ddg_fallback: bool = True,
        timeout: float = 15.0,
    ) -> None:
        self.searxng_url = searxng_url.rstrip("/")
        self.allow_ddg_fallback = allow_ddg_fallback
        self.timeout = timeout

    def check_searxng(self) -> tuple[bool, str]:
        """Return (is_healthy, detail_message) for the local SearXNG instance."""
        try:
            with httpx.Client(timeout=4.0) as client:
                resp = client.get(
                    f"{self.searxng_url}/search",
                    params={"q": "test", "format": "json"},
                )
            if resp.status_code == 200:
                data = resp.json()
                if "results" in data:
                    return True, f"SearXNG ready at {self.searxng_url}"
                return False, f"Unexpected JSON from {self.searxng_url}"
            if resp.status_code == 403:
                return (
                    False,
                    f"SearXNG at {self.searxng_url} returned 403 (ensure 'json' is enabled in searxng/settings.yml)",
                )
            return False, f"SearXNG returned HTTP {resp.status_code}"
        except Exception as exc:
            return False, f"SearXNG unreachable at {self.searxng_url}: {exc}"

    def _search_searxng(
        self,
        query: str,
        categories: str = "general",
        time_range: str = "",
        max_results: int = 8,
    ) -> list[SearchResult]:
        params: dict[str, Any] = {
            "q": query,
            "format": "json",
            "language": "en-US",
        }
        if categories:
            params["categories"] = categories
        if time_range and time_range.lower() in VALID_TIME_RANGES:
            params["time_range"] = time_range.lower()

        with httpx.Client(timeout=self.timeout, follow_redirects=True) as client:
            resp = client.get(f"{self.searxng_url}/search", params=params)
            resp.raise_for_status()
            payload = resp.json()

        results: list[SearchResult] = []
        seen_urls: set[str] = set()
        for item in payload.get("results", []):
            url = (item.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            title = (item.get("title") or url).strip()
            snippet = re.sub(r"\s+", " ", (item.get("content") or "").strip())
            engines = item.get("engines") or ([item["engine"]] if item.get("engine") else [])
            published = str(item.get("publishedDate") or "").strip()
            results.append(
                SearchResult(
                    title=title,
                    url=url,
                    snippet=snippet[:500],
                    engines=[str(e) for e in engines],
                    published_date=published,
                )
            )
            if len(results) >= max_results:
                break
        return results

    def _search_ddg(
        self,
        query: str,
        news: bool = False,
        time_range: str = "",
        max_results: int = 8,
    ) -> list[SearchResult]:
        from ddgs import DDGS

        timelimit_map = {"day": "d", "week": "w", "month": "m", "year": "y"}
        timelimit = timelimit_map.get(time_range.lower()) if time_range else None

        results: list[SearchResult] = []
        with DDGS() as ddgs:
            raw = (
                ddgs.news(query, timelimit=timelimit, max_results=max_results)
                if news
                else ddgs.text(query, timelimit=timelimit, max_results=max_results)
            )
            for item in raw or []:
                url = (item.get("href") or item.get("url") or "").strip()
                if not url:
                    continue
                results.append(
                    SearchResult(
                        title=(item.get("title") or url).strip(),
                        url=url,
                        snippet=re.sub(r"\s+", " ", (item.get("body") or "").strip())[:500],
                        engines=["duckduckgo-fallback"],
                        published_date=str(item.get("date") or "").strip(),
                    )
                )
        return results

    def search(
        self,
        query: str,
        categories: str = "general",
        time_range: str = "",
        max_results: int = 8,
    ) -> dict[str, Any]:
        """Run a web search via SearXNG (with optional DDG fallback)."""
        query = (query or "").strip()
        if not query:
            return {"error": "Search query cannot be empty.", "results": []}

        max_results = max(1, min(int(max_results or 8), 15))
        backend = "searxng"
        note = ""

        try:
            results = self._search_searxng(
                query=query,
                categories=categories,
                time_range=time_range,
                max_results=max_results,
            )
            # If SearXNG is reachable but returned 0 results (e.g. upstream hiccup), try fallback if enabled
            if not results and self.allow_ddg_fallback:
                fallback = self._search_ddg(
                    query=query,
                    news=("news" in categories),
                    time_range=time_range,
                    max_results=max_results,
                )
                if fallback:
                    results = fallback
                    backend = "duckduckgo-fallback"
                    note = "SearXNG returned 0 results; used DuckDuckGo fallback."
        except Exception as exc:
            if not self.allow_ddg_fallback:
                return {
                    "error": f"SearXNG search failed: {exc}. Start SearXNG with start-searxng.ps1.",
                    "backend": "searxng",
                    "results": [],
                }
            try:
                results = self._search_ddg(
                    query=query,
                    news=("news" in categories),
                    time_range=time_range,
                    max_results=max_results,
                )
                backend = "duckduckgo-fallback"
                note = f"SearXNG unreachable ({exc}); used DuckDuckGo fallback."
            except Exception as ddg_exc:
                return {
                    "error": f"Both SearXNG ({exc}) and DuckDuckGo fallback ({ddg_exc}) failed.",
                    "results": [],
                }

        payload: dict[str, Any] = {
            "query": query,
            "backend": backend,
            "result_count": len(results),
            "results": [r.to_dict() for r in results],
        }
        if note:
            payload["note"] = note
        return payload

    def fetch_webpage(self, url: str, max_chars: int = 12000) -> dict[str, Any]:
        """Fetch a webpage and extract clean readable text/markdown."""
        url = (url or "").strip()
        ok, reason = _is_safe_public_url(url)
        if not ok:
            return {"url": url, "error": reason}

        max_chars = max(1000, min(int(max_chars or 12000), 30000))
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        try:
            with httpx.Client(
                timeout=httpx.Timeout(30.0, connect=15.0),
                follow_redirects=True,
                headers=headers,
            ) as client:
                resp = client.get(url)
                resp.raise_for_status()
                final_url = str(resp.url)
                content_type = (resp.headers.get("content-type") or "").lower()
                raw_bytes = resp.content
        except Exception as exc:
            return {"url": url, "error": f"Failed to fetch page: {exc}"}

        # Online PDF extraction
        if "application/pdf" in content_type or final_url.lower().split("?")[0].endswith(".pdf"):
            if len(raw_bytes) > 25 * 1024 * 1024:
                return {
                    "url": final_url,
                    "error": "PDF exceeds 25 MB inline reading limit; use download_file to save it locally.",
                }
            try:
                from .workspace import extract_pdf_text_from_bytes

                pdf_text, pages, truncated = extract_pdf_text_from_bytes(
                    raw_bytes, max_chars=max_chars
                )
                return {
                    "url": final_url,
                    "title": Path(urlparse(final_url).path).name or final_url,
                    "type": "pdf",
                    "pages": pages,
                    "content": pdf_text
                    or "(No selectable text found in PDF; it may be scanned images.)",
                    "truncated": truncated,
                }
            except Exception as exc:
                return {"url": final_url, "error": f"Failed to parse PDF: {exc}"}

        raw_text = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")

        # JSON / plain text responses
        if "application/json" in content_type:
            try:
                pretty = json.dumps(json.loads(raw_text), indent=2)
            except Exception:
                pretty = raw_text
            return {
                "url": final_url,
                "title": final_url,
                "content": pretty[:max_chars],
                "truncated": len(pretty) > max_chars,
            }

        if "text/plain" in content_type:
            cleaned = raw_text.strip()
            return {
                "url": final_url,
                "title": final_url,
                "content": cleaned[:max_chars],
                "truncated": len(cleaned) > max_chars,
            }

        # Extract title & candidate download/file links via BeautifulSoup
        title = ""
        download_links: list[dict[str, str]] = []
        file_exts = (
            ".exe", ".msi", ".zip", ".7z", ".tar.gz", ".tgz", ".gz", ".rar",
            ".pdf", ".csv", ".json", ".txt", ".md", ".xml", ".yaml", ".yml",
            ".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif",
            ".mp3", ".wav", ".mp4", ".mkv", ".webm", ".stl", ".obj", ".3mf",
            ".whl", ".iso", ".img", ".bin", ".apk", ".ps1", ".py", ".sh",
        )
        try:
            soup = BeautifulSoup(raw_text, "html.parser")
            if soup.title and soup.title.string:
                title = re.sub(r"\s+", " ", soup.title.string).strip()

            seen_hrefs: set[str] = set()
            for a in soup.find_all("a", href=True):
                raw_href = str(a.get("href") or "").strip()
                if not raw_href or raw_href.startswith(("#", "javascript:", "mailto:")):
                    continue
                abs_url = urljoin(final_url, raw_href)
                if abs_url in seen_hrefs:
                    continue
                low_url = abs_url.lower().split("?")[0]
                link_text = re.sub(r"\s+", " ", a.get_text(" ", strip=True))
                low_text = link_text.lower()
                is_direct_file = any(low_url.endswith(ext) for ext in file_exts)
                is_dl_hint = (
                    "/releases/download/" in low_url
                    or "raw.githubusercontent.com" in low_url
                    or "/download" in low_url
                    or "download" in low_text
                )
                if is_direct_file or is_dl_hint:
                    seen_hrefs.add(abs_url)
                    download_links.append(
                        {
                            "text": (link_text or Path(urlparse(abs_url).path).name)[:80],
                            "url": abs_url,
                            "direct_file": "yes" if is_direct_file else "maybe",
                        }
                    )
            # Prioritize direct file links first
            download_links.sort(key=lambda item: (0 if item["direct_file"] == "yes" else 1))
            download_links = download_links[:25]
        except Exception:
            soup = None

        # Primary extraction: trafilatura (article/doc content as clean markdown)
        extracted = trafilatura.extract(
            raw_text,
            url=final_url,
            include_links=True,
            include_tables=True,
            include_formatting=True,
            output_format="markdown",
            favor_recall=True,
        )

        # Fallback: BeautifulSoup visible text if trafilatura returns little/nothing
        if not extracted or len(extracted.strip()) < 200:
            if soup is None:
                soup = BeautifulSoup(raw_text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header"]):
                tag.decompose()
            lines = [
                re.sub(r"\s+", " ", line).strip()
                for line in soup.get_text("\n").splitlines()
            ]
            fallback_text = "\n".join(line for line in lines if line)
            if len(fallback_text) > len(extracted or ""):
                extracted = fallback_text

        content = (extracted or "").strip()
        if not content:
            return {
                "url": final_url,
                "title": title or final_url,
                "error": "Page loaded but no readable text could be extracted (may require JavaScript).",
            }

        truncated = len(content) > max_chars
        payload: dict[str, Any] = {
            "url": final_url,
            "title": title or final_url,
            "content": content[:max_chars],
            "truncated": truncated,
        }
        if download_links:
            payload["download_links"] = download_links
        return payload

    def download_file(
        self,
        url: str,
        destination: str = "",
        max_bytes: int = 500 * 1024 * 1024,
    ) -> dict[str, Any]:
        """Stream a public http/https file to disk and return size + SHA-256."""
        url = (url or "").strip()
        ok, reason = _is_safe_public_url(url)
        if not ok:
            return {"url": url, "error": reason}

        target = resolve_download_path(url, destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target.with_suffix(target.suffix + ".part")

        headers = {"User-Agent": USER_AGENT}
        hasher = hashlib.sha256()
        total_bytes = 0

        try:
            with httpx.Client(
                timeout=httpx.Timeout(120.0, connect=15.0),
                follow_redirects=True,
                headers=headers,
            ) as client:
                with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    final_url = str(resp.url)
                    content_type = resp.headers.get("content-type", "")
                    with temp_path.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=65536):
                            if not chunk:
                                continue
                            total_bytes += len(chunk)
                            if total_bytes > max_bytes:
                                raise ValueError(
                                    f"Download exceeded max limit ({max_bytes // (1024 * 1024)} MB)."
                                )
                            fh.write(chunk)
                            hasher.update(chunk)

            os.replace(temp_path, target)
        except Exception as exc:
            try:
                if temp_path.exists():
                    temp_path.unlink()
            except Exception:
                pass
            return {"url": url, "path": str(target), "error": f"Download failed: {exc}"}

        return {
            "status": "downloaded",
            "url": final_url,
            "path": str(target),
            "bytes": total_bytes,
            "content_type": content_type,
            "sha256": hasher.hexdigest(),
        }

    def run_command(
        self,
        command: str,
        cwd: str = "",
        timeout: int = 60,
        max_output_chars: int = 12000,
        background: bool = False,
        logs_dir: Path | None = None,
    ) -> dict[str, Any]:
        """Run a local PowerShell command (foreground or detached background with log file)."""
        command = (command or "").strip()
        if not command:
            return {"error": "Command cannot be empty."}

        work_dir = Path(cwd).expanduser().resolve() if (cwd or "").strip() else Path.cwd()
        if not work_dir.exists() or not work_dir.is_dir():
            return {"error": f"Working directory does not exist: {work_dir}"}

        if background:
            log_root = logs_dir or (Path(__file__).resolve().parent.parent / "logs")
            log_root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file = log_root / f"job_{stamp}.log"
            meta_file = log_root / f"job_{stamp}.json"
            try:
                fh = log_file.open("w", encoding="utf-8", errors="replace")
                flags = 0
                if os.name == "nt":
                    flags = (
                        getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                        | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    )
                proc = subprocess.Popen(
                    ["powershell.exe", "-NoProfile", "-Command", command],
                    cwd=str(work_dir),
                    stdin=subprocess.DEVNULL,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    creationflags=flags,
                )
                fh.close()
                meta_file.write_text(
                    json.dumps(
                        {
                            "pid": proc.pid,
                            "command": command,
                            "cwd": str(work_dir),
                            "log_file": str(log_file),
                            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                return {
                    "status": "started_in_background",
                    "pid": proc.pid,
                    "command": command,
                    "cwd": str(work_dir),
                    "log_file": str(log_file),
                }
            except Exception as exc:
                return {
                    "status": "error",
                    "command": command,
                    "cwd": str(work_dir),
                    "error": f"Failed to start background command: {exc}",
                }

        timeout = max(5, min(int(timeout or 60), 300))
        try:
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", command],
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            stdout = (proc.stdout or "").strip()
            stderr = (proc.stderr or "").strip()
            return {
                "status": "completed",
                "command": command,
                "cwd": str(work_dir),
                "exit_code": proc.returncode,
                "stdout": stdout[:max_output_chars],
                "stderr": stderr[:max_output_chars],
                "stdout_truncated": len(stdout) > max_output_chars,
                "stderr_truncated": len(stderr) > max_output_chars,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "status": "timeout",
                "command": command,
                "cwd": str(work_dir),
                "error": f"Command timed out after {timeout}s.",
                "stdout": (exc.stdout or "")[:max_output_chars] if isinstance(exc.stdout, str) else "",
                "stderr": (exc.stderr or "")[:max_output_chars] if isinstance(exc.stderr, str) else "",
            }
        except Exception as exc:
            return {
                "status": "error",
                "command": command,
                "cwd": str(work_dir),
                "error": f"Failed to execute command: {exc}",
            }
