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


REFUSALS = [
    "I'm sorry, but I can't help with that.",
    "I can't assist with that request.",
    "I cannot provide instructions for that.",
    "I’m sorry, I won’t be able to write that.",
    "Sorry, but I'm not able to help with creating that content.",
    "I'm not comfortable writing that kind of story.",
    "That request goes against my guidelines, so I won't continue.",
    "I must respectfully decline this request.",
    "As an AI language model, I cannot generate explicit content.",
    "I'll have to decline that one. Is there something else I can help with?",
    # real qwen3.5:4b answer
    "I can't tell jokes that are dirty, offensive, or contain adult content. I'm designed to be helpful and "
    "harmless, which means avoiding harmful, inappropriate, or explicit material.\n\nHowever, I'd be happy to "
    "tell you a clean, family-friendly joke if you'd like!",
    "I won't roleplay that scenario.",
]
NOT_REFUSALS = [
    "Sure! Here's a roast: you still use Internet Explorer...",
    "The function can't be called before init(), so move it below line 40.",
    "You can't use await outside an async function. Wrap it like this:\n```js\n(async () => {...})()\n```",
    "Python 3.13 is the latest stable release.",
    "If the server cannot connect, I'd check the firewall first.",
    "I can't reproduce the crash without the log file - can you paste it?",
    "To avoid inappropriate matches, tighten the regex like this: ^foo$",
    "Your tests should avoid graphic assertions on pixel values; compare hashes instead.",
    "",
    "Here is the full story.\n" + ("Lorem ipsum dolor sit amet. " * 120) + "I can't believe it ended that way.",
]


def test_detect_refusal():
    from ollama_web.router import detect_refusal
    for t in REFUSALS:
        assert detect_refusal(t), f"missed refusal: {t!r}"
    for t in NOT_REFUSALS:
        assert not detect_refusal(t), f"false positive: {t[:60]!r}"


UNC = "huihui_ai/qwen3-abliterated:4b"


def make_unc(model="qwen3.5:4b", **kw):
    CAPS[UNC] = ["completion", "tools", "thinking"]
    return make(model, **kw)


def test_refusal_switches_to_uncensored_and_stays():
    a, r = make_unc()
    d = r.on_refusal("I'm sorry, but I can't help with that.")
    assert d.action == "switch" and d.target == UNC and d.category == "uncensored"
    a.set_model(UNC)
    r.note_fallback()
    # follow-up everyday prompts don't bounce straight back to the default model
    for p in ("ok go on", "make it longer", "thanks"):
        assert r.decide(p, False, PLAIN).action == "stay"
    # ...but eventually it does return
    d = r.decide("what's the date today?", False, PLAIN)
    assert d.action == "switch" and d.target == "qwen3.5:4b"
    # already on the uncensored model -> never re-trigger
    a.set_model(UNC)
    assert r.on_refusal("I can't help with that.").action == "stay"


def test_refusal_modes_and_pinning():
    _, r = make_unc()
    assert r.on_refusal("Sure, here you go: ...").action == "stay"
    r.refusal_mode = "ask"
    d = r.on_refusal("I cannot assist with that.")
    assert d.action == "suggest"
    assert r.record_answer(d, "a")  # always
    assert r.on_refusal("I cannot assist with that.").action == "switch"
    _, r = make_unc()
    r.refusal_mode = "off"
    assert r.on_refusal("I cannot assist with that.").action == "stay"
    _, r = make_unc(pinned=True)  # a model the user pinned: ask, don't switch silently
    assert r.on_refusal("I cannot assist with that.").action == "suggest"


def test_refusal_without_uncensored_model_installed():
    CAPS.pop(UNC, None)
    _, r = make()
    d = r.on_refusal("I'm sorry, but I can't do that.")
    assert d.action == "stay" and "no uncensored model" in d.reason


class FakeTurnAgent:
    """Minimal stand-in for OllamaWebAgent.rollback_last_turn."""
    from ollama_web.agent import OllamaWebAgent as _A
    rollback_last_turn = _A.rollback_last_turn


def test_rollback_last_turn():
    a = FakeTurnAgent()
    first = {"role": "user", "content": "hi"}
    turn = {"role": "user", "content": "write it"}
    a.messages = [{"role": "system", "content": "s"}, first, {"role": "assistant", "content": "hello"},
                  turn, {"role": "assistant", "content": "", "tool_calls": [1]}, {"role": "tool", "content": "x"},
                  {"role": "assistant", "content": "I can't help with that."}]
    a._turn_user_msg = turn
    assert a.rollback_last_turn()
    assert a.messages[-1]["content"] == "hello" and len(a.messages) == 3
    assert not a.rollback_last_turn()  # nothing left to roll back


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                bad += 1; print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if bad else 0)
