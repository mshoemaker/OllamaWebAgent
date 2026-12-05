"""Offline tests for proxy resolution, fail-fast on network loss, and place parsing (no internet needed)."""

from __future__ import annotations

import httpx

from ollama_web import net
from ollama_web.search import WebToolbox, parse_place


def test_parse_place_variants():
    assert parse_place("Brighton, Illinois") == ("Brighton", "Illinois", "US")
    assert parse_place("Brighton IL") == ("Brighton", "Illinois", "US")
    assert parse_place("brighton illinois") == ("brighton", "Illinois", "US")
    assert parse_place("Brighton, UK") == ("Brighton", "", "GB")
    assert parse_place("St. Louis, Missouri") == ("St. Louis", "Missouri", "US")
    assert parse_place("Paris") == ("Paris", "", "")


def test_proxy_priority(monkeypatch):
    for var in ("OLLAMA_WEB_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(net.urllib.request, "getproxies", lambda: {"https": "proxy.corp:8080"})
    assert net.get_proxy().url == "http://proxy.corp:8080"
    assert net.get_proxy().source == "Windows system proxy"
    monkeypatch.setenv("HTTPS_PROXY", "http://env-proxy:3128")
    assert net.get_proxy().url == "http://env-proxy:3128"
    monkeypatch.setenv("OLLAMA_WEB_PROXY", "http://127.0.0.1:3128")
    assert net.get_proxy().url == "http://127.0.0.1:3128"
    monkeypatch.setenv("OLLAMA_WEB_PROXY", "direct")
    assert net.get_proxy().url is None


def test_network_failure_classification():
    req = httpx.Request("GET", "https://example.com")
    assert net.network_failure(httpx.ConnectTimeout("timed out", request=req))
    assert "407" in net.network_failure(
        httpx.HTTPStatusError("x", request=req, response=httpx.Response(407, request=req)))
    assert "TLS" in net.network_failure(Exception("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"))
    assert net.network_failure(RuntimeError("curl exited with code 7: Failed to connect to proxy"))
    assert net.network_failure(RuntimeError("curl exited with code 22: HTTP 404")) is None
    assert net.network_failure(ValueError("bad json")) is None


def test_circuit_breaker_fails_fast_and_resets(monkeypatch):
    calls = {"n": 0}

    def boom(*a, **k):
        calls["n"] += 1
        raise httpx.ConnectError("[WinError 10060] connection attempt failed")

    def curl_blocked(*a, **k):
        calls["n"] += 1
        raise RuntimeError("curl exited with code 28: Connection timed out after 15002 milliseconds")

    tb = WebToolbox(searxng_url="http://127.0.0.1:9")  # nothing listening
    monkeypatch.setattr(tb, "_search_ddg", boom)
    monkeypatch.setattr(tb, "_search_curl", curl_blocked)
    first = tb.search("weather in brighton illinois")
    assert first.get("network_unreachable") and "NETWORK UNREACHABLE" in first["error"]
    # Later web calls in the same turn don't touch the network at all
    assert tb.search("brighton il weather").get("network_unreachable")
    assert tb.fetch_webpage("https://example.com").get("network_unreachable")
    assert tb.get_weather("Brighton, IL").get("network_unreachable")
    assert calls["n"] == 2  # one DuckDuckGo try + one curl try, then nothing
    tb.reset_turn()
    assert tb.offline_reason == ""


def test_empty_results_are_not_proof_of_absence(monkeypatch):
    tb = WebToolbox(allow_ddg_fallback=False)
    monkeypatch.setattr(tb, "_search_searxng", lambda **k: [])
    res = tb.search("tiny town nobody indexed")
    assert res["result_count"] == 0
    assert "NOT evidence" in res["note"]
