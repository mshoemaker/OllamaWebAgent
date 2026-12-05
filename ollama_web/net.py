"""Outbound network setup that works behind corporate proxies and TLS-inspecting firewalls.

Browser-based tools (Antigravity, VS Code, Chrome) reach the internet at work because they use the
Windows system proxy and the Windows certificate store automatically. Plain Python (httpx) does
neither, so on a corporate network every request fails - usually as a timeout or a certificate error.

This module gives every *internet* request the same footing:

* Proxy, in priority order: OLLAMA_WEB_PROXY, HTTPS_PROXY / HTTP_PROXY, then the static Windows
  system proxy (Internet Options). Proxies that need a Windows login (NTLM/Kerberos) are handled by
  the system-curl SSPI fallback in search.py. PAC scripts are not read: set OLLAMA_WEB_PROXY, or run
  `px` (https://github.com/genotrance/px) and point OLLAMA_WEB_PROXY at it.
* TLS: the Windows certificate store via `truststore` (picks up the company root CA that the
  firewall re-signs traffic with), or a PEM file in OLLAMA_WEB_CA_BUNDLE.

Local services (Ollama, SearXNG on 127.0.0.1) use `local_client()`, which never goes through a proxy.
"""

from __future__ import annotations

import os
import re
import ssl
import sys
import urllib.request
from dataclasses import dataclass
from typing import Any

import httpx

LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


@dataclass
class ProxyInfo:
    url: str | None
    source: str  # "OLLAMA_WEB_PROXY", "HTTPS_PROXY", "Windows system proxy", or "none"
    pac_url: str = ""  # Windows auto-config (PAC) script URL, if one is configured


def _windows_pac_url() -> str:
    if sys.platform != "win32":
        return ""
    try:
        import winreg

        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Internet Settings"
        )
        val, _ = winreg.QueryValueEx(key, "AutoConfigURL")
        return str(val or "")
    except OSError:
        return ""


def get_proxy() -> ProxyInfo:
    """Resolve the proxy for internet requests."""
    pac = _windows_pac_url()
    explicit = os.environ.get("OLLAMA_WEB_PROXY", "").strip()
    if explicit:
        return ProxyInfo(None if explicit.lower() in ("none", "direct", "off") else explicit, "OLLAMA_WEB_PROXY", pac)
    for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        val = os.environ.get(var, "").strip()
        if val:
            return ProxyInfo(val, var.upper(), pac)
    # On Windows, getproxies() falls back to the static proxy set in Internet Options
    sys_proxies = urllib.request.getproxies()
    for scheme in ("https", "http"):
        val = sys_proxies.get(scheme, "")
        if val:
            if "://" not in val:
                val = "http://" + val
            return ProxyInfo(val, "Windows system proxy", pac)
    return ProxyInfo(None, "none", pac)


def get_verify() -> tuple[ssl.SSLContext | str | bool, str]:
    """Return (httpx verify value, human description)."""
    bundle = os.environ.get("OLLAMA_WEB_CA_BUNDLE", "").strip()
    if bundle:
        return bundle, f"CA bundle {bundle}"
    try:
        import truststore

        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT), "Windows certificate store (truststore)"
    except ImportError:
        return True, "certifi bundle only (install truststore to trust corporate root CAs)"


def ddgs_settings() -> dict[str, Any]:
    """Proxy/verify kwargs for the ddgs (DuckDuckGo) client, which has its own HTTP stack."""
    out: dict[str, Any] = {}
    proxy = get_proxy().url
    if proxy:
        out["proxy"] = proxy
    bundle = os.environ.get("OLLAMA_WEB_CA_BUNDLE", "").strip()
    if bundle:
        out["verify"] = bundle
    return out


def internet_client(**kwargs: Any) -> httpx.Client:
    """httpx client for public internet requests (proxy + OS trust store)."""
    verify, _ = get_verify()
    return httpx.Client(proxy=get_proxy().url, verify=verify, trust_env=False, **kwargs)


def local_client(**kwargs: Any) -> httpx.Client:
    """httpx client for local services; never routed through a proxy."""
    return httpx.Client(trust_env=False, **kwargs)


def network_failure(exc: BaseException) -> str | None:
    """If an exception means 'this machine cannot reach the internet', return a plain-English reason."""
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if isinstance(exc, httpx.HTTPStatusError):
        if exc.response.status_code == 407:
            return "the proxy requires a login (HTTP 407). Run a local auth helper such as px and set OLLAMA_WEB_PROXY."
        return None
    if "certificate verify failed" in low or "self-signed certificate" in low or "certificate_verify_failed" in low:
        return ("TLS certificate check failed - a firewall is probably inspecting HTTPS. Install truststore "
                "or set OLLAMA_WEB_CA_BUNDLE to the company root CA.")
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError, httpx.ReadTimeout,
                        httpx.RemoteProtocolError)):
        return f"the connection failed or timed out ({text[:160]}). A proxy or firewall is probably blocking it."
    # System curl (the Windows-login proxy path) reports failures as exit codes
    m = re.search(r"curl (?:exited with code|download failed \(code) (\d+)", low)
    if m and int(m.group(1)) in (5, 6, 7, 28, 35, 52, 56, 60, 97):
        return f"curl could not get through ({text[:200]}). A proxy or firewall is probably blocking it."
    if "http 407" in low:
        return "the proxy refused the login (HTTP 407)."
    if "getaddrinfo failed" in low or "name or service not known" in low or "nodename nor servname" in low:
        return f"DNS lookup failed ({text[:160]}). The network may only allow traffic through a proxy."
    return None


def describe() -> list[str]:
    """Human-readable summary for /net."""
    p = get_proxy()
    _, tls = get_verify()
    lines = [f"Proxy: {p.url or 'direct (no proxy)'}  [source: {p.source}]", f"TLS trust: {tls}"]
    if p.pac_url:
        lines.append(
            f"Windows uses an auto-config (PAC) script: {p.pac_url} - this agent can't read PAC files. "
            "Set OLLAMA_WEB_PROXY to your proxy, or run px and set OLLAMA_WEB_PROXY=http://127.0.0.1:3128."
        )
    return lines


def probe(urls: list[str] | None = None, timeout: float = 6.0) -> list[tuple[str, bool, str]]:
    """Try a few public endpoints; returns (url, ok, detail)."""
    urls = urls or [
        "https://geocoding-api.open-meteo.com/v1/search?name=Chicago&count=1",
        "https://duckduckgo.com/",
        "https://example.com/",
    ]
    out: list[tuple[str, bool, str]] = []
    with internet_client(timeout=timeout, follow_redirects=True) as client:
        for url in urls:
            try:
                resp = client.get(url)
                out.append((url, resp.status_code < 400, f"HTTP {resp.status_code}"))
            except Exception as exc:  # noqa: BLE001
                out.append((url, False, network_failure(exc) or f"{type(exc).__name__}: {exc}"[:200]))
    return out
