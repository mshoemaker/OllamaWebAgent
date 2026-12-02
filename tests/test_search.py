"""Tests for proxy-aware search, RSS parsing, and curl/SSPI fallback.

Run: .venv\\Scripts\\python.exe tests\\test_search.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama_web import search as s  # noqa: E402


SAMPLE_BING_RSS = b"""<?xml version="1.0" encoding="utf-8" ?>
<rss version="2.0"><channel>
  <title>Bing: Brighton Illinois weather</title>
  <item>
    <title>10-Day Weather Forecast for Brighton, IL</title>
    <link>https://weather.com/us/illinois/city/brighton/tenday</link>
    <description>Accurate 10-day forecast for Brighton, Illinois.</description>
    <pubDate>Wed, 02 Dec 2026 12:00:00 GMT</pubDate>
  </item>
  <item>
    <title>Duplicate Link Should Be Skipped</title>
    <link>https://weather.com/us/illinois/city/brighton/tenday</link>
    <description>Dup</description>
  </item>
</channel></rss>
"""

SAMPLE_BING_NEWS_RSS = b"""<?xml version="1.0" encoding="utf-8" ?>
<rss version="2.0"><channel>
  <item>
    <title>Python Release News</title>
    <link>http://www.bing.com/news/apiclick.aspx?ref=FexRss&amp;url=https%3a%2f%2flwn.net%2fArticles%2f755224%2f</link>
    <description>&lt;b&gt;New&lt;/b&gt; Python release schedule.</description>
    <pubDate>Tue, 22 May 2026 17:00:00 GMT</pubDate>
  </item>
</channel></rss>
"""


def _clean_proxy_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")
    }


def test_proxy_env_and_error_detection():
    with patch.dict(os.environ, _clean_proxy_env(), clear=True):
        assert not s._has_proxy_env()
    with patch.dict(os.environ, {**_clean_proxy_env(), "HTTPS_PROXY": "http://proxy.example.com:8080"}, clear=True):
        assert s._has_proxy_env()

    assert s._is_proxy_auth_error("proxy CONNECT failed: HTTP/1.1 407 authenticationrequired")
    assert s._is_proxy_auth_error("Proxy Authentication Required")
    assert not s._is_proxy_auth_error("HTTP 404 Not Found")
    assert not s._is_proxy_auth_error("Connection timed out")


def test_rss_parsing_and_bing_news_unwrap():
    web_items = s._parse_rss_results(SAMPLE_BING_RSS, engine_name="bing-rss", max_results=5)
    assert len(web_items) == 1
    assert web_items[0].url == "https://weather.com/us/illinois/city/brighton/tenday"
    assert web_items[0].engines == ["bing-rss"]

    news_items = s._parse_rss_results(
        SAMPLE_BING_NEWS_RSS,
        engine_name="bing-news-rss",
        max_results=5,
        unwrap_bing_news=True,
    )
    assert len(news_items) == 1
    assert news_items[0].url == "https://lwn.net/Articles/755224/"
    assert news_items[0].snippet == "New Python release schedule."


def test_curl_get_passes_sspi_only_when_proxied():
    captured_cmds: list[list[str]] = []

    def fake_run(cmd, capture_output=True, timeout=30):
        captured_cmds.append(cmd)
        payload = b"hello world\n" + s._CURL_META_MARKER.encode() + b"200\thttps://example.com/\ttext/plain"
        return SimpleNamespace(returncode=0, stdout=payload, stderr=b"")

    with patch.object(s, "_find_curl_exe", return_value="curl.exe"), patch.object(
        s.subprocess, "run", side_effect=fake_run
    ):
        with patch.dict(os.environ, _clean_proxy_env(), clear=True):
            status, final_url, ct, body = s._curl_get("https://example.com/")
            assert status == 200 and final_url == "https://example.com/" and ct == "text/plain" and body == b"hello world"
            assert "--proxy-anyauth" not in captured_cmds[-1]
            assert "-U" not in captured_cmds[-1]

        with patch.dict(os.environ, {**_clean_proxy_env(), "HTTPS_PROXY": "http://proxy.example.com:8080"}, clear=True):
            status, _, _, _ = s._curl_get("https://example.com/")
            assert status == 200
            assert "--proxy-anyauth" in captured_cmds[-1]
            assert "-U" in captured_cmds[-1]


def test_search_fallback_proxied_vs_off_proxy():
    tb = s.WebToolbox(allow_ddg_fallback=True)
    fake_result = [s.SearchResult("Title", "https://example.com", "Snippet", ["bing-rss"])]

    # 1) Behind corporate proxy: SearXNG down, DDG hits 407 -> curl-sspi-rss succeeds and remembers 407
    ddg_calls = {"n": 0}

    def fail_ddg(*args, **kwargs):
        ddg_calls["n"] += 1
        raise RuntimeError("proxy CONNECT failed: HTTP/1.1 407 authenticationrequired")

    with patch.dict(os.environ, {**_clean_proxy_env(), "HTTPS_PROXY": "http://proxy.example.com:8080"}, clear=True):
        with (
            patch.object(tb, "_search_searxng", side_effect=RuntimeError("WinError 10061")),
            patch.object(tb, "_search_ddg", side_effect=fail_ddg),
            patch.object(tb, "_search_curl", return_value=fake_result),
        ):
            r1 = tb.search("brighton weather")
            assert r1["backend"] == "curl-sspi-rss"
            assert r1["result_count"] == 1
            assert tb._proxy_auth_required is True
            assert ddg_calls["n"] == 1

            # Second search behind proxy should skip DDG immediately
            r2 = tb.search("python release")
            assert r2["backend"] == "curl-sspi-rss"
            assert ddg_calls["n"] == 1

    # 2) Off-proxy (proxy env vars cleared): DDG is tried normally even if _proxy_auth_required was set earlier
    ddg_ok = [s.SearchResult("DDG", "https://example.org", "From DDG", ["duckduckgo-fallback"])]
    with patch.dict(os.environ, _clean_proxy_env(), clear=True):
        with (
            patch.object(tb, "_search_searxng", side_effect=RuntimeError("WinError 10061")),
            patch.object(tb, "_search_ddg", return_value=ddg_ok) as mock_ddg,
            patch.object(tb, "_search_curl") as mock_curl,
        ):
            r3 = tb.search("python release")
            assert r3["backend"] == "duckduckgo-fallback"
            assert mock_ddg.call_count == 1
            assert mock_curl.call_count == 0

    # 3) Off-proxy when DDG also fails: falls back to curl-rss (without SSPI label)
    with patch.dict(os.environ, _clean_proxy_env(), clear=True):
        with (
            patch.object(tb, "_search_searxng", side_effect=RuntimeError("WinError 10061")),
            patch.object(tb, "_search_ddg", side_effect=RuntimeError("DDG rate limit")),
            patch.object(tb, "_search_curl", return_value=fake_result),
        ):
            r4 = tb.search("python release")
            assert r4["backend"] == "curl-rss"
            assert r4["result_count"] == 1


def test_fetch_webpage_retries_via_curl_on_407():
    tb = s.WebToolbox()

    class FailingClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def get(self, url):
            raise RuntimeError("proxy CONNECT failed: HTTP/1.1 407 authenticationrequired")

    html = b"<html><head><title>Test Page</title></head><body><main><p>" + (b"Hello weather forecast! " * 20) + b"</p></main></body></html>"

    with patch.dict(os.environ, {**_clean_proxy_env(), "HTTPS_PROXY": "http://proxy.example.com:8080"}, clear=True):
        with (
            patch.object(s, "_is_safe_public_url", return_value=(True, "")),
            patch.object(s.httpx, "Client", FailingClient),
            patch.object(s, "_curl_get", return_value=(200, "https://example.com/page", "text/html; charset=utf-8", html)) as mock_curl,
        ):
            res = tb.fetch_webpage("https://example.com/page")
            assert "error" not in res
            assert res["title"] == "Test Page"
            assert "Hello weather forecast!" in res["content"]
            assert mock_curl.call_count == 1
            assert tb._proxy_auth_required is True


def main() -> int:
    tests = [
        test_proxy_env_and_error_detection,
        test_rss_parsing_and_bing_news_unwrap,
        test_curl_get_passes_sspi_only_when_proxied,
        test_search_fallback_proxied_vs_off_proxy,
        test_fetch_webpage_retries_via_curl_on_407,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)} search tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
