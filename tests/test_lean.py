"""Lean mode + Colibri profile tests, no server needed. Run: .venv\\Scripts\\python.exe tests\\test_lean.py"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama_web import colibri_profiles  # noqa: E402
from ollama_web.agent import (  # noqa: E402
    ACTION_TOOLS,
    LEAN_TOOL_NAMES,
    READ_ONLY_TOOLS,
    OllamaWebAgent,
    build_lean_system_prompt,
)

DEAD = "http://127.0.0.1:9"  # nothing listens there


def names(specs):
    return [t["function"]["name"] for t in specs]


def make(lean, mode="ask", allow_actions=True, url=DEAD):
    return OllamaWebAgent(model="auto", ollama_url=url, fallback_url="", lean=lean, permission_mode=mode,
                          allow_actions=allow_actions, cwd=Path(tempfile.gettempdir()))


def test_lean_tools_and_prompt():
    a = make(lean=True)
    assert names(a.tool_specs()) == [n for n in names(READ_ONLY_TOOLS + ACTION_TOOLS) if n in LEAN_TOOL_NAMES]
    assert set(names(a.tool_specs())) == set(LEAN_TOOL_NAMES)
    sp = a.messages[0]["content"]
    full = make(lean=False).messages[0]["content"]
    assert "web_search" not in sp and "ask_claude" not in sp
    assert len(sp) < len(full) / 3, (len(sp), len(full))


def test_lean_plan_mode_is_read_only():
    a = make(lean=True, mode="plan")
    assert set(names(a.tool_specs())) == {"read_file", "list_files", "grep_files"}
    assert "PLAN MODE" in a.messages[0]["content"]
    b = make(lean=True, allow_actions=False)
    assert set(names(b.tool_specs())) == {"read_file", "list_files", "grep_files"}


def test_full_mode_keeps_everything():
    a = make(lean=False)
    assert names(a.tool_specs()) == names(READ_ONLY_TOOLS + ACTION_TOOLS)


def test_auto_lean_follows_backend():
    assert make(lean=None, url=DEAD).lean_active()  # not :11434 -> treated as Colibri
    assert not make(lean=None, url="http://127.0.0.1:11434").lean_active()


def test_unoffered_tool_is_refused_in_lean_mode():
    a = make(lean=True)
    res, summary = a._execute_tool("glob", {"pattern": "*"}, set(), {})
    assert res["status"] == "unavailable" and "read_file" in res["error"], res
    res, _ = a._execute_tool("web_search", {"query": "x"}, set(), {})
    assert res["status"] == "unavailable"


def test_lean_prompt_truncates_project_notes():
    sp = build_lean_system_prompt(Path("C:/x"), project_block="A" * 10000)
    assert "truncated" in sp and len(sp) < 5000


def test_use_server_switches_url_and_keeps_history():
    a = make(lean=True)
    a.messages.append({"role": "user", "content": "hi"})
    a.use_server("http://127.0.0.1:9/", profile="expert")
    assert a.ollama_url == "http://127.0.0.1:9" and a.profile == "expert" and a.model == "auto"
    assert a.messages[-1]["content"] == "hi" and a.messages[0]["role"] == "system"


def test_profiles_config_and_fallback():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.json"
        assert colibri_profiles.load_config(p)["default"] == "fast"  # missing file -> defaults
        p.write_text(json.dumps({"default": "b", "profiles": {"a": {"url": "http://x:1/"}, "b": {"url": DEAD}}}))
        cfg = colibri_profiles.load_config(p)
        assert colibri_profiles.profile_names(cfg) == ["a", "b"]
        assert colibri_profiles.profile_url("a", cfg) == "http://x:1"
        # nothing answers: stays on the preferred profile, no notice
        name, url, notice = colibri_profiles.resolve(None, cfg)
        assert (name, url, notice) == ("b", DEAD, "")
        # preferred down, other up -> falls back with a notice
        orig = colibri_profiles.probe
        colibri_profiles.probe = lambda u, timeout=2.5: (u == "http://x:1", "m")
        try:
            name, url, notice = colibri_profiles.resolve("b", cfg)
            assert name == "a" and url == "http://x:1" and "not running" in notice
        finally:
            colibri_profiles.probe = orig


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"ok  {t.__name__}")
    print(f"{len(tests)} passed")
