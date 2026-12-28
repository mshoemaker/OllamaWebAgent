"""Web search (SearXNG + DuckDuckGo + Windows curl/SSPI RSS fallback) and clean webpage fetching."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote_plus, unquote, urljoin, urlparse

import httpx

warnings.filterwarnings("ignore", message=".*SOCKS support in urllib3.*")
import trafilatura
from bs4 import BeautifulSoup

from .net import ddgs_settings, get_proxy, internet_client, local_client, network_failure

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
    # Pre-approving a shell or interpreter by itself would pre-approve everything it can run
    program = re.split(r"[\\/]", parts[0].strip("\"'").lower())[-1].removesuffix(".exe")
    if program in ("powershell", "pwsh", "cmd", "bash", "sh", "wsl", "&"):
        return ""
    if program in ("python", "py", "node", "uv", "npx") and (len(parts) < 2 or parts[1].startswith("-")):
        return ""
    # For multi-word CLIs like `git status`, `ollama list`, `docker ps`, keep 2 tokens
    if len(parts) >= 2 and parts[0].lower() in (
        "git", "ollama", "docker", "uv", "npm", "npx", "pip", "python", "py", "gh", "gcloud", "bq", "winget"
    ) and not parts[1].startswith("-"):
        return f"{parts[0]} {parts[1]}"
    return parts[0]


def resolve_download_path(url: str, destination: str = "", cwd: Path | None = None) -> Path:
    """Resolve destination file path cleanly for a URL download."""
    base_dir = (cwd or Path.cwd()).resolve()
    dest = (destination or "").strip()
    parsed = urlparse(url)
    url_filename = Path(unquote(parsed.path)).name or "downloaded_file"
    # Sanitize illegal Windows filename chars
    url_filename = re.sub(r'[<>:"/\\|?*]', "_", url_filename) or "downloaded_file"

    if not dest:
        return (base_dir / url_filename).resolve()

    target = Path(dest).expanduser()
    if not target.is_absolute():
        target = base_dir / target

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


_CURL_META_MARKER = "__OLLAMA_WEB_CURL_META__"


def _has_proxy_env() -> bool:
    """Return True if a proxy is configured (OLLAMA_WEB_PROXY, HTTP(S)/ALL_PROXY, or the Windows system proxy)."""
    return get_proxy().url is not None


def _curl_proxy_args() -> list[str]:
    """curl reads proxy env vars itself but not the Windows system proxy, so pass it explicitly."""
    proxy = get_proxy().url
    args = ["-x", proxy] if proxy else []
    bundle = os.environ.get("OLLAMA_WEB_CA_BUNDLE", "").strip()
    if bundle:
        args += ["--cacert", bundle]
    return args


def _is_proxy_auth_error(exc: Exception | str) -> bool:
    """Return True if an error indicates proxy authentication failure (HTTP 407 / NTLM / Negotiate)."""
    low = str(exc).lower()
    return (
        "407" in low
        or "authenticationrequired" in low
        or "proxy authentication" in low
        or "proxy connect failed" in low
    )


def _find_curl_exe() -> str | None:
    """Locate curl, preferring Windows System32 curl.exe (built with Schannel + SSPI)."""
    if os.name == "nt":
        sys_root = os.environ.get("SystemRoot") or r"C:\Windows"
        win_curl = Path(sys_root) / "System32" / "curl.exe"
        if win_curl.is_file():
            return str(win_curl)
    return shutil.which("curl.exe") or shutil.which("curl")


def _extract_charset(content_type: str) -> str:
    """Extract charset from a Content-Type header, defaulting to utf-8."""
    m = re.search(r"charset=([A-Za-z0-9._-]+)", content_type or "", flags=re.IGNORECASE)
    return m.group(1).strip() if m else "utf-8"


def _curl_get(
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    use_proxy_sspi: bool | None = None,
) -> tuple[int, str, str, bytes]:
    """Fetch a URL via system curl, using Windows SSPI (--proxy-anyauth -U :) when a proxy is configured."""
    curl_bin = _find_curl_exe()
    if not curl_bin:
        raise RuntimeError("System curl executable not found.")

    want_sspi = _has_proxy_env() if use_proxy_sspi is None else bool(use_proxy_sspi)
    max_time = max(3, int(round(timeout)))
    connect_timeout = min(15, max_time)

    cmd = [
        curl_bin,
        "-sS",
        "-L",
        "--max-redirs",
        "10",
        "--connect-timeout",
        str(connect_timeout),
        "--max-time",
        str(max_time),
    ]
    cmd.extend(_curl_proxy_args())
    if want_sspi:
        cmd.extend(["--proxy-anyauth", "-U", ":"])

    hdrs = headers or {"User-Agent": USER_AGENT}
    for k, v in hdrs.items():
        cmd.extend(["-H", f"{k}: {v}"])

    cmd.extend([
        "-w",
        f"\n{_CURL_META_MARKER}%{{http_code}}\t%{{url_effective}}\t%{{content_type}}",
        "--",
        url,
    ])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        timeout=max_time + 10,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl exited with code {proc.returncode}: {err_msg or 'request failed'}")

    raw = proc.stdout or b""
    marker_bytes = f"\n{_CURL_META_MARKER}".encode("ascii")
    idx = raw.rfind(marker_bytes)
    if idx == -1:
        raise RuntimeError("curl output missing response metadata.")

    body = raw[:idx]
    meta_str = raw[idx + len(marker_bytes) :].decode("utf-8", errors="replace").strip()
    parts = meta_str.split("\t")
    status_code = int(parts[0]) if parts and parts[0].isdigit() else 0
    final_url = parts[1].strip() if len(parts) > 1 and parts[1].strip() else url
    content_type = parts[2].strip() if len(parts) > 2 else ""

    if status_code >= 400 or status_code == 0:
        raise RuntimeError(f"HTTP {status_code} fetching {final_url}")

    return status_code, final_url, content_type, body


def _curl_download(
    url: str,
    temp_path: Path,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    max_bytes: int = 500 * 1024 * 1024,
    use_proxy_sspi: bool | None = None,
) -> tuple[str, str, int, str]:
    """Download a URL to temp_path via system curl and return (final_url, content_type, total_bytes, sha256)."""
    curl_bin = _find_curl_exe()
    if not curl_bin:
        raise RuntimeError("System curl executable not found.")

    want_sspi = _has_proxy_env() if use_proxy_sspi is None else bool(use_proxy_sspi)
    max_time = max(10, int(round(timeout)))

    cmd = [
        curl_bin,
        "-sS",
        "-L",
        "--fail",
        "--max-redirs",
        "10",
        "--connect-timeout",
        "15",
        "--max-time",
        str(max_time),
        "--max-filesize",
        str(max_bytes),
    ]
    cmd.extend(_curl_proxy_args())
    if want_sspi:
        cmd.extend(["--proxy-anyauth", "-U", ":"])

    hdrs = headers or {"User-Agent": USER_AGENT}
    for k, v in hdrs.items():
        cmd.extend(["-H", f"{k}: {v}"])

    cmd.extend([
        "-o",
        str(temp_path),
        "-w",
        "%{http_code}\t%{url_effective}\t%{content_type}",
        "--",
        url,
    ])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        timeout=max_time + 15,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl download failed (code {proc.returncode}): {err_msg or 'request failed'}")

    meta_str = (proc.stdout or b"").decode("utf-8", errors="replace").strip()
    parts = meta_str.split("\t")
    final_url = parts[1].strip() if len(parts) > 1 and parts[1].strip() else url
    content_type = parts[2].strip() if len(parts) > 2 else ""

    if not temp_path.exists():
        raise RuntimeError("curl download produced no file.")

    total_bytes = temp_path.stat().st_size
    if total_bytes > max_bytes:
        raise ValueError(f"Download exceeded max limit ({max_bytes // (1024 * 1024)} MB).")

    hasher = hashlib.sha256()
    with temp_path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)

    return final_url, content_type, total_bytes, hasher.hexdigest()


def _unwrap_bing_news_url(url: str) -> str:
    """Extract the real publisher URL from a Bing News RSS apiclick redirect link."""
    parsed = urlparse(url)
    if "bing.com" in (parsed.hostname or "").lower() and "apiclick" in parsed.path.lower():
        target = parse_qs(parsed.query).get("url", [""])[0]
        if target.startswith(("http://", "https://")):
            return target
    return url


def _clean_rss_snippet(raw_desc: str) -> str:
    """Strip HTML tags and normalize whitespace in an RSS item description."""
    text = (raw_desc or "").strip()
    if "<" in text and ">" in text:
        try:
            text = BeautifulSoup(text, "html.parser").get_text(" ", strip=True)
        except Exception:
            pass
    return re.sub(r"\s+", " ", text).strip()[:500]


def _parse_rss_results(
    xml_bytes: bytes,
    engine_name: str,
    max_results: int = 8,
    unwrap_bing_news: bool = False,
) -> list[SearchResult]:
    """Parse standard RSS 2.0 XML into SearchResult items."""
    text = xml_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    root = ET.fromstring(text)
    results: list[SearchResult] = []
    seen_urls: set[str] = set()
    for item in root.findall(".//item"):
        link = (item.findtext("link") or "").strip()
        if not link:
            continue
        if unwrap_bing_news:
            link = _unwrap_bing_news_url(link)
        if link in seen_urls:
            continue
        seen_urls.add(link)
        title = re.sub(r"\s+", " ", (item.findtext("title") or link).strip())
        snippet = _clean_rss_snippet(item.findtext("description") or "")
        pub_date = (item.findtext("pubDate") or "").strip()
        results.append(
            SearchResult(
                title=title,
                url=link,
                snippet=snippet,
                engines=[engine_name],
                published_date=pub_date,
            )
        )
        if len(results) >= max_results:
            break
    return results


class WebToolbox:
    """Provides web_search, news_search, and fetch_webpage backed by SearXNG, DDG, and curl/SSPI RSS."""

    def __init__(
        self,
        searxng_url: str = "http://127.0.0.1:8888",
        allow_ddg_fallback: bool = True,
        timeout: float = 15.0,
    ) -> None:
        self.searxng_url = searxng_url.rstrip("/")
        self.allow_ddg_fallback = allow_ddg_fallback
        self.timeout = timeout
        self._proxy_auth_required = False
        # Circuit breaker: once the internet proves unreachable in a turn, later web calls fail fast
        # (no churning through every backend again, which also trips corporate security alerts).
        self.offline_reason = ""

    def reset_turn(self) -> None:
        """Clear the per-turn circuit breaker (called at the start of each user turn)."""
        self.offline_reason = ""

    def _offline(self, reason: str, **extra: Any) -> dict[str, Any]:
        self.offline_reason = self.offline_reason or reason
        return {
            "error": f"NETWORK UNREACHABLE: this computer could not reach the internet - {self.offline_reason}",
            "network_unreachable": True,
            "instructions_for_assistant": (
                "Do not retry web tools this turn and do not answer from memory. Tell the user plainly that "
                "you could not reach the internet from this machine (quote the reason) and suggest running /net. "
                "Never conclude that a place, person, or thing does not exist because you could not look it up."
            ),
            "results": [],
            **extra,
        }

    def check_searxng(self) -> tuple[bool, str]:
        """Return (is_healthy, detail_message) for the local SearXNG instance."""
        try:
            with local_client(timeout=4.0) as client:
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

        with local_client(timeout=self.timeout, follow_redirects=True) as client:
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
        with DDGS(**ddgs_settings()) as ddgs:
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

    def _search_curl(
        self,
        query: str,
        news: bool = False,
        time_range: str = "",
        max_results: int = 8,
    ) -> list[SearchResult]:
        """Search via Bing Web/News RSS and Google News RSS using system curl (with Windows SSPI if proxied)."""
        q_enc = quote_plus(query)
        tr = (time_range or "").strip().lower()
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        if news:
            results: list[SearchResult] = []
            seen: set[str] = set()
            errors: list[str] = []

            # 1) Bing News RSS (gives direct publisher URLs via url= unwrap)
            try:
                _, _, _, body = _curl_get(
                    f"https://www.bing.com/news/search?q={q_enc}&format=rss",
                    headers=headers,
                    timeout=self.timeout,
                )
                for item in _parse_rss_results(
                    body,
                    engine_name="bing-news-rss",
                    max_results=max_results,
                    unwrap_bing_news=True,
                ):
                    if item.url not in seen:
                        seen.add(item.url)
                        results.append(item)
            except Exception as exc:
                errors.append(f"Bing News RSS: {exc}")

            # 2) Google News RSS (broad coverage + time filters)
            if len(results) < max_results:
                when_map = {"day": "1d", "week": "7d", "month": "30d", "year": "1y"}
                gn_query = f"{query} when:{when_map[tr]}" if tr in when_map else query
                gn_url = (
                    f"https://news.google.com/rss/search?q={quote_plus(gn_query)}"
                    "&hl=en-US&gl=US&ceid=US:en"
                )
                try:
                    _, _, _, body = _curl_get(gn_url, headers=headers, timeout=self.timeout)
                    for item in _parse_rss_results(
                        body,
                        engine_name="google-news-rss",
                        max_results=max_results - len(results),
                    ):
                        if item.url not in seen:
                            seen.add(item.url)
                            results.append(item)
                except Exception as exc:
                    errors.append(f"Google News RSS: {exc}")

            if not results and errors:
                raise RuntimeError("; ".join(errors))
            return results[:max_results]

        # General web search: Bing Web RSS
        bing_time_map = {"day": "ez1", "week": "ez2", "month": "ez3"}
        base_url = f"https://www.bing.com/search?q={q_enc}&format=rss"
        urls_to_try = (
            [f"{base_url}&filters=ex1%3a%22{bing_time_map[tr]}%22", base_url]
            if tr in bing_time_map
            else [base_url]
        )

        last_exc: Exception | None = None
        for url in urls_to_try:
            try:
                _, _, _, body = _curl_get(url, headers=headers, timeout=self.timeout)
                results = _parse_rss_results(body, engine_name="bing-rss", max_results=max_results)
                if results:
                    return results
            except Exception as exc:
                last_exc = exc

        if last_exc is not None:
            raise last_exc
        return []

    def search(
        self,
        query: str,
        categories: str = "general",
        time_range: str = "",
        max_results: int = 8,
    ) -> dict[str, Any]:
        """Run a web search via SearXNG (with DDG and curl/SSPI RSS fallbacks)."""
        query = (query or "").strip()
        if not query:
            return {"error": "Search query cannot be empty.", "results": []}
        if self.offline_reason:
            return self._offline(self.offline_reason)

        max_results = max(1, min(int(max_results or 8), 15))
        is_news = "news" in (categories or "").lower()
        backend = "searxng"
        note = ""
        searx_err: str | None = None
        results: list[SearchResult] = []

        try:
            results = self._search_searxng(
                query=query,
                categories=categories,
                time_range=time_range,
                max_results=max_results,
            )
        except Exception as exc:
            searx_err = str(exc)
            if not self.allow_ddg_fallback:
                return {
                    "error": f"SearXNG search failed: {exc}. Start SearXNG with start-searxng.ps1.",
                    "backend": "searxng",
                    "results": [],
                }

        if not results and self.allow_ddg_fallback:
            ddg_err: str | None = None
            skip_ddg = self._proxy_auth_required and _has_proxy_env()
            if not skip_ddg:
                try:
                    ddg_results = self._search_ddg(
                        query=query,
                        news=is_news,
                        time_range=time_range,
                        max_results=max_results,
                    )
                    if ddg_results:
                        results = ddg_results
                        backend = "duckduckgo-fallback"
                        note = (
                            f"SearXNG unreachable ({searx_err}); used DuckDuckGo fallback."
                            if searx_err
                            else "SearXNG returned 0 results; used DuckDuckGo fallback."
                        )
                except Exception as exc:
                    ddg_err = str(exc)
                    if _is_proxy_auth_error(exc):
                        self._proxy_auth_required = True

            if not results:
                try:
                    curl_results = self._search_curl(
                        query=query,
                        news=is_news,
                        time_range=time_range,
                        max_results=max_results,
                    )
                    if curl_results:
                        results = curl_results
                        proxied = _has_proxy_env()
                        backend = "curl-sspi-rss" if proxied else "curl-rss"
                        if self._proxy_auth_required and proxied:
                            note = "Corporate proxy required Windows SSPI auth; used curl RSS fallback."
                        elif ddg_err:
                            note = f"Used curl RSS fallback after DuckDuckGo failed ({ddg_err})."
                        elif searx_err:
                            note = f"SearXNG unreachable ({searx_err}); used curl RSS fallback."
                        else:
                            note = "Used curl RSS fallback."
                except Exception as curl_exc:
                    parts = []
                    if searx_err:
                        parts.append(f"SearXNG ({searx_err})")
                    if ddg_err:
                        parts.append(f"DuckDuckGo ({ddg_err})")
                    parts.append(f"curl RSS ({curl_exc})")
                    # curl is the last resort (it can use the proxy with your Windows login), so if it
                    # also fails to connect, this machine has no route out: stop searching this turn.
                    reason = network_failure(curl_exc)
                    if reason:
                        return self._offline(f"{reason} [{'; '.join(parts)}]"[:900])
                    return {
                        "error": f"All search backends failed: {'; '.join(parts)}.",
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
        if not results:
            payload["note"] = (note + " " if note else "") + (
                "No results. That only means this search found nothing - it is NOT evidence the thing doesn't "
                "exist. Try different wording, or tell the user you couldn't find it.")
        return payload

    def fetch_webpage(self, url: str, max_chars: int = 12000) -> dict[str, Any]:
        """Fetch a webpage and extract clean readable text/markdown."""
        url = (url or "").strip()
        ok, reason = _is_safe_public_url(url)
        if not ok:
            return {"url": url, "error": reason}

        if self.offline_reason:
            return {"url": url, **self._offline(self.offline_reason)}
        max_chars = max(1000, min(int(max_chars or 12000), 30000))
        headers = {
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }

        encoding = "utf-8"
        use_curl_first = self._proxy_auth_required and _has_proxy_env()
        try:
            if use_curl_first:
                _, final_url, raw_ct, raw_bytes = _curl_get(url, headers=headers, timeout=30.0)
                content_type = raw_ct.lower()
                encoding = _extract_charset(raw_ct)
            else:
                with internet_client(
                    timeout=httpx.Timeout(30.0, connect=15.0),
                    follow_redirects=True,
                    headers=headers,
                ) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    final_url = str(resp.url)
                    content_type = (resp.headers.get("content-type") or "").lower()
                    encoding = resp.encoding or _extract_charset(content_type)
                    raw_bytes = resp.content
        except Exception as exc:
            should_retry_curl = (
                not use_curl_first
                and (
                    _is_proxy_auth_error(exc)
                    or (_has_proxy_env() and isinstance(exc, (httpx.ProxyError, httpx.ConnectError)))
                )
            )
            if should_retry_curl:
                if _is_proxy_auth_error(exc):
                    self._proxy_auth_required = True
                try:
                    _, final_url, raw_ct, raw_bytes = _curl_get(url, headers=headers, timeout=30.0)
                    content_type = raw_ct.lower()
                    encoding = _extract_charset(raw_ct)
                except Exception as curl_exc:
                    reason = network_failure(curl_exc)
                    if reason:
                        return {"url": url, **self._offline(reason)}
                    return {
                        "url": url,
                        "error": f"Failed to fetch page (httpx: {exc}; curl: {curl_exc})",
                    }
            else:
                reason = network_failure(exc)
                if reason:
                    return {"url": url, **self._offline(reason)}
                return {"url": url, "error": f"Failed to fetch page: {exc}"}

        ok_final, reason_final = _is_safe_public_url(final_url)
        if not ok_final:
            return {"url": final_url, "error": reason_final}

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

        raw_text = raw_bytes.decode(encoding or "utf-8", errors="replace")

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
        cwd: Path | None = None,
    ) -> dict[str, Any]:
        """Stream a public http/https file to disk and return size + SHA-256."""
        url = (url or "").strip()
        ok, reason = _is_safe_public_url(url)
        if not ok:
            return {"url": url, "error": reason}

        target = resolve_download_path(url, destination, cwd=cwd)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target.with_suffix(target.suffix + ".part")

        headers = {"User-Agent": USER_AGENT}
        hasher = hashlib.sha256()
        total_bytes = 0
        sha256_hex = ""
        use_curl_first = self._proxy_auth_required and _has_proxy_env()

        try:
            if use_curl_first:
                final_url, content_type, total_bytes, sha256_hex = _curl_download(
                    url,
                    temp_path=temp_path,
                    headers=headers,
                    timeout=120.0,
                    max_bytes=max_bytes,
                )
            else:
                try:
                    with internet_client(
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
                    sha256_hex = hasher.hexdigest()
                except Exception as exc:
                    should_retry_curl = _is_proxy_auth_error(exc) or (
                        _has_proxy_env() and isinstance(exc, (httpx.ProxyError, httpx.ConnectError))
                    )
                    if not should_retry_curl:
                        raise
                    if _is_proxy_auth_error(exc):
                        self._proxy_auth_required = True
                    if temp_path.exists():
                        temp_path.unlink()
                    final_url, content_type, total_bytes, sha256_hex = _curl_download(
                        url,
                        temp_path=temp_path,
                        headers=headers,
                        timeout=120.0,
                        max_bytes=max_bytes,
                    )

            ok_final, reason_final = _is_safe_public_url(final_url)
            if not ok_final:
                raise ValueError(reason_final)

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
            "sha256": sha256_hex,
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
            log_root = logs_dir or (PROJECT_ROOT / "logs")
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


# ----------------------------------------------------------------------------- weather (Open-Meteo, no API key)
US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho",
    "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
    "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming", "DC": "District of Columbia",
}
COUNTRY_ALIASES = {"uk": "GB", "england": "GB", "scotland": "GB", "wales": "GB", "united kingdom": "GB",
                   "great britain": "GB", "usa": "US", "us": "US", "united states": "US", "canada": "CA",
                   "australia": "AU", "ireland": "IE", "new zealand": "NZ", "germany": "DE", "france": "FR"}
WEATHER_CODES = {
    0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "rain showers", 81: "rain showers",
    82: "violent rain showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
    96: "thunderstorm with hail", 99: "thunderstorm with hail",
}


def parse_place(location: str) -> tuple[str, str, str]:
    """Split 'Brighton, Illinois' / 'Brighton IL' / 'Brighton, UK' into (name, region, country_code)."""
    loc = re.sub(r"\s+", " ", (location or "").strip())
    parts = [p.strip() for p in loc.split(",") if p.strip()]
    if len(parts) == 1:
        words = parts[0].split(" ")
        # trailing state abbreviation or full state name without a comma
        if len(words) >= 2 and words[-1].upper() in US_STATES:
            parts = [" ".join(words[:-1]), words[-1]]
        else:
            for n in (2, 1):
                tail = " ".join(words[-n:]).lower()
                if len(words) > n and (tail in {v.lower() for v in US_STATES.values()} or tail in COUNTRY_ALIASES):
                    parts = [" ".join(words[:-n]), " ".join(words[-n:])]
                    break
    name = parts[0] if parts else ""
    region, country = "", ""
    for qual in parts[1:]:
        q = qual.strip().rstrip(".")
        if q.upper() in US_STATES and len(q) == 2:
            region, country = US_STATES[q.upper()], "US"
        elif q.lower() in {v.lower() for v in US_STATES.values()}:
            region, country = next(v for v in US_STATES.values() if v.lower() == q.lower()), "US"
        elif q.lower() in COUNTRY_ALIASES:
            country = COUNTRY_ALIASES[q.lower()]
        elif len(q) == 2 and q.isalpha():
            country = q.upper()
        else:
            region = region or q
    return name, region, country


def _weather(self: WebToolbox, location: str, days: int = 3, units: str = "fahrenheit") -> dict[str, Any]:
    """Current conditions + short forecast for a named place via Open-Meteo (free, no key)."""
    if self.offline_reason:
        return self._offline(self.offline_reason)
    name, region, country = parse_place(location)
    if not name:
        return {"error": "Give a place name, e.g. 'Brighton, Illinois'."}
    days = max(1, min(int(days or 3), 7))
    metric = str(units).lower().startswith(("c", "metric"))
    try:
        with internet_client(timeout=15.0) as client:
            params: dict[str, Any] = {"name": name, "count": 50, "language": "en", "format": "json"}
            if country:
                params["countryCode"] = country
            geo = client.get("https://geocoding-api.open-meteo.com/v1/search", params=params)
            geo.raise_for_status()
            cands = geo.json().get("results") or []
            if region:
                matched = [c for c in cands if region.lower() in
                           " ".join(str(c.get(k, "")) for k in ("admin1", "admin2", "country")).lower()]
            else:
                matched = cands
            if not matched:
                seen = sorted({f"{c.get('name')}, {c.get('admin1') or c.get('country')}" for c in cands})[:12]
                return {
                    "location_query": location,
                    "error": (f"The weather service's place list has no '{name}' in '{region or country}'. "
                              "This is a lookup gap, not proof the place doesn't exist."),
                    "similar_places_found": seen,
                    "instructions_for_assistant": "Ask the user which of these they mean, or try a nearby larger town.",
                }
            # exact-name matches beat partial ones ('Brighton' over 'Brighton Park'), then the bigger town
            place = max(matched, key=lambda c: (str(c.get("name", "")).lower() == name.lower(),
                                                c.get("population") or 0))
            fc = client.get("https://api.open-meteo.com/v1/forecast", params={
                "latitude": place["latitude"], "longitude": place["longitude"], "timezone": "auto",
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m,precipitation",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "forecast_days": days,
                "temperature_unit": "celsius" if metric else "fahrenheit",
                "wind_speed_unit": "kmh" if metric else "mph",
                "precipitation_unit": "mm" if metric else "inch",
            })
            fc.raise_for_status()
            data = fc.json()
    except Exception as exc:
        reason = network_failure(exc)
        if reason:
            return self._offline(reason)
        return {"error": f"Weather lookup failed: {exc}"}

    t_unit = "°C" if metric else "°F"
    w_unit = "km/h" if metric else "mph"
    cur = data.get("current", {})
    daily = data.get("daily", {})
    forecast = [
        {
            "date": d,
            "conditions": WEATHER_CODES.get(daily["weather_code"][i], str(daily["weather_code"][i])),
            "high": f"{daily['temperature_2m_max'][i]}{t_unit}",
            "low": f"{daily['temperature_2m_min'][i]}{t_unit}",
            "precip_chance": f"{daily['precipitation_probability_max'][i]}%",
        }
        for i, d in enumerate(daily.get("time", []))
    ]
    label = ", ".join(x for x in (place.get("name"), place.get("admin2") and f"{place['admin2']} County"
                                  if place.get("country_code") == "US" else place.get("admin2"),
                                  place.get("admin1"), place.get("country")) if x)
    return {
        "place": label,
        "coordinates": f"{place['latitude']}, {place['longitude']}",
        "other_matches": len(matched) - 1,
        "observed_at": cur.get("time"),
        "current": {
            "conditions": WEATHER_CODES.get(cur.get("weather_code"), str(cur.get("weather_code"))),
            "temperature": f"{cur.get('temperature_2m')}{t_unit}",
            "feels_like": f"{cur.get('apparent_temperature')}{t_unit}",
            "humidity": f"{cur.get('relative_humidity_2m')}%",
            "wind": f"{cur.get('wind_speed_10m')} {w_unit}",
        },
        "forecast": forecast,
        "source": "https://open-meteo.com/",
    }


WebToolbox.get_weather = _weather  # type: ignore[attr-defined]
