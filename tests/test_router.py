"""Model-router tests with a fake agent (no Ollama needed). Run: .venv\\Scripts\\python.exe tests\\test_router.py"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama_web.router import ModelRouter  # noqa: E402

CAPS = {
    "qwen3.5:4b": ["completion", "vision", "tools", "thinking"],
    "qwen3-coder:30b": ["completion", "tools"],
    "qwen2.5-coder:7b": ["completion", "tools"],
    "gemma4:26b": ["completion", "vision", "tools", "thinking"],
    "gemma4:12b": ["completion", "vision", "tools", "thinking"],
}


class FakeAgent:
    def __init__(self, model="qwen3.5:4b"):
        self.model = model

    def _installed_model_names(self):
        return list(CAPS)

    def model_capabilities(self, name=None):
        return CAPS.get(name or self.model, [])

    def set_model(self, name):
        self.model = name


def make(model="qwen3.5:4b", **kw):
    a = FakeAgent(model)
    r = ModelRouter(a, default_model="qwen3.5:4b", config_file=Path("does-not-exist.json"), **kw)
    return a, r


PLAIN = Path(tempfile.mkdtemp())          # not a code folder
REPO = Path(tempfile.mkdtemp())
(REPO / "package.json").write_text("{}")


def test_everyday_prompts_stay_on_fast_model():
    a, r = make()
    for p in ("what's the weather in Chicago?", "summarize this article", "hi!"):
        assert r.decide(p, False, PLAIN).action == "stay"


def test_clear_coding_task_auto_switches():
    a, r = make()
    d = r.decide("Fix the TypeError in utils.py - the unit tests are failing", False, PLAIN)
    assert d.action == "switch" and d.target == "qwen3-coder:30b" and d.category == "code"


def test_repo_strengthens_code_signal_and_weak_signal_only_suggests():
    _, r = make()
    assert r.decide("refactor this function please", False, REPO).action == "switch"
    _, r = make()
    d = r.decide("refactor this function please", False, PLAIN)
    assert d.action == "suggest" and d.target == "qwen3-coder:30b"


def test_reasoning_is_suggested_not_forced():
    _, r = make()
    d = r.decide("Compare these two architectures and recommend a strategy with trade-offs", False, PLAIN)
    assert d.action == "suggest" and d.target == "gemma4:26b"


def test_decline_keeps_quiet_then_always_auto_switches():
    _, r = make()
    d = r.decide("Compare the plan options and analyze trade-offs", False, PLAIN)
    assert d.action == "suggest" and not r.record_answer(d, "n")
    assert r.decide("Compare options, analyze the strategy", False, PLAIN).action == "stay"   # quiet period
    _, r = make()
    d = r.decide("Compare the plan options and analyze trade-offs", False, PLAIN)
    assert r.record_answer(d, "always")
    _, r2 = make()
    r.agent.model = "qwen3.5:4b"
    assert r.decide("analyze the plan and compare strategies", False, PLAIN).action == "switch"


def test_images_need_vision_even_when_pinned():
    a, r = make(model="qwen3-coder:30b", pinned=True)
    d = r.decide("what does this screenshot show?", True, PLAIN)
    assert d.target == "qwen3.5:4b" and d.category == "vision"
    a, r = make(pinned=True)
    assert r.decide("Fix the TypeError in utils.py, unit tests failing", False, PLAIN).action == "stay"


def test_mid_task_never_auto_switches():
    _, r = make()
    d = r.decide("Fix the TypeError in utils.py - unit tests are failing", False, PLAIN, mid_task=True)
    assert d.action == "suggest"


def test_returns_to_fast_model_after_everyday_prompts():
    a, r = make(model="qwen3-coder:30b")
    assert r.decide("thanks!", False, PLAIN).action == "stay"
    d = r.decide("what's the date today?", False, PLAIN)
    assert d.action == "switch" and d.target == "qwen3.5:4b"


def test_no_ping_pong_between_heavy_models_and_struggle_offer():
    a, r = make(model="gemma4:26b")
    assert r.decide("Fix the TypeError in utils.py, unit tests failing", False, PLAIN).action == "stay"
    a, r = make()
    d = r.after_turn(True, REPO)
    assert d.action == "suggest" and d.target == "qwen3-coder:30b"
    assert r.after_turn(False, REPO).action == "stay"


def test_off_mode():
    _, r = make(mode="off")
    assert r.decide("Fix the TypeError in utils.py, unit tests failing", False, PLAIN).action == "stay"


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                bad += 1; print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if bad else 0)
