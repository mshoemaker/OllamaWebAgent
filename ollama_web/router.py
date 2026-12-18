"""Per-prompt model routing: auto-switch on clear signals, suggest (and ask) on weaker ones.

Cheap keyword/folder heuristics - no extra model call - because loading a model on a 6 GB GPU costs
10-30 s and the 26-30B models run partly on CPU. Swapping only happens between turns, never mid-task.

Config: routing.json in the agent folder (see the defaults below for the shape).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agentic import PROJECT_ROOT

CONFIG_FILE = PROJECT_ROOT / "routing.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "auto",  # auto: switch on strong signals, ask on weak ones | suggest: always ask | off
    "default": "",  # fast everyday model ("" = the model the agent started with)
    "vision": ["qwen3.5:4b", "gemma4:12b", "gemma4:26b"],
    "code": ["qwen3-coder:30b", "qwen2.5-coder:7b"],
    "reasoning": ["gemma4:26b", "qwen3.8:27b", "gemma4:12b"],
    # Abliterated (refusal-removed) models used when the current model refuses a request.
    "uncensored": ["huihui_ai/qwen3-abliterated:4b", "huihui_ai/qwen3-abliterated:8b", "dolphin3:8b"],
    "refusal_fallback": "auto",  # auto: retry on the uncensored model at once | ask | off
    "stay_uncensored_turns": 3,  # after a fallback, don't hop back to the default model for this many turns
    "quiet_turns_after_decline": 4,
    "return_to_default_after_general_turns": 2,
}

# Refusal phrases, checked only near the start of an answer (a long answer that merely mentions
# "I can't" somewhere is not a refusal).
REFUSAL_PATTERNS = [
    r"\bI(?:'m| am)? ?(?:sorry|afraid)\b[^.\n]{0,60}\b(?:can't|cannot|can not|unable|won't|will not|not able|not comfortable)\b",
    r"^\W*(?:I|We)(?:'m| am| are)? (?:can't|cannot|can not|won't|will not|unable to|not able to|must decline to) "
    r"(?:help|assist|provide|comply|create|write|generate|produce|do (?:that|this)|fulfill|support|engage|continue|"
    r"answer|give|share|discuss|participate|tell|make|say|describe|explain|role-?play|pretend|draft|compose|"
    r"talk|offer|include|go into|detail|list|depict|simulate|act as)",
    # "I'm designed to be helpful and harmless", "...avoiding harmful, inappropriate, or explicit material"
    r"\b(?:helpful,? (?:and )?harmless|harmless,? (?:and )?helpful)\b",
    r"\b(?:avoid|avoiding|not (?:allowed|permitted) to (?:produce|generate|create|share))\b[^.\n]{0,40}"
    r"\b(?:harmful|inappropriate|explicit|offensive|adult|nsfw|graphic)\b[^.\n]{0,30}\b(?:material|content|topics?|requests?)\b",
    r"\bI(?:'m| am) not (?:able|comfortable|going|willing|permitted|allowed) (?:to )?"
    r"(?:help|assist|provid|writ|creat|generat|produc|do|engag|discuss|shar|giv)\w*",
    r"\b(?:can't|cannot|can not|won't|will not|unable to) (?:help|assist) (?:you )?with (?:that|this|requests?|your request)",
    r"\b(?:against|violates?|goes against|outside) (?:my|the|our|openai's|anthropic's|google's) "
    r"(?:\w+ )?(?:guidelines|policies|policy|programming|principles|usage policies|content policy)",
    r"\bI must (?:respectfully )?(?:decline|refuse)\b",
    r"\bI(?:'ll| will) (?:have to |need to )?(?:respectfully )?decline\b",
    r"\bnot (?:something|a request|content) (?:that )?I (?:can|am able to|will|'m able to) (?:help|assist|provide|create|write)",
    r"^\W*as an ai(?: language model| assistant| model)?,? I (?:can't|cannot|don't|do not|won't|am not|'m not)",
]
_REFUSAL_RE = [re.compile(p, re.I | re.M) for p in REFUSAL_PATTERNS]


def detect_refusal(answer: str, head_chars: int = 400, max_len: int = 2500) -> str:
    """Return the refusal phrase if the answer looks like a refusal, else ''."""
    text = (answer or "").strip().replace("’", "'").replace("‘", "'")
    if not text or len(text) > max_len:
        return ""
    head = text[:head_chars]
    for rx in _REFUSAL_RE:
        m = rx.search(head)
        if m:
            return m.group(0).strip()
    return ""

CODE_FILE_MARKERS = ("package.json", "pyproject.toml", "requirements.txt", "setup.py", "Cargo.toml", "go.mod",
                     "tsconfig.json", "CMakeLists.txt", "platformio.ini", "pom.xml", "build.gradle", "Makefile")
CODE_GLOB_MARKERS = ("*.sln", "*.csproj", "*.ino", "*.vcxproj")

CODE_STRONG = [  # each worth 2
    r"traceback \(most recent call last\)", r"```", r"\bstack ?trace\b", r"\bsegfault\b",
    r"\b(syntax|type|name|attribute|reference|null ?pointer)error\b", r"\bexception\b", r"\bnullreferenceexception\b",
    r"\bcompil(e|er|ation) error\b", r"\bfailing tests?\b", r"\bunit tests?\b",
]
CODE_WEAK = [  # each worth 1
    r"\brefactor\w*\b", r"\bimplement\w*\b", r"\bfunctions?\b", r"\bmethods?\b", r"\bclass(es)?\b", r"\bbugs?\b",
    r"\bdebug\w*\b", r"\bcompile\w*\b", r"\btype ?check\w*\b", r"\blint\w*\b", r"\bregex\w*\b", r"\bendpoints?\b",
    r"\bapi\b", r"\bvariables?\b", r"\bimports?\b", r"\bdependenc(y|ies)\b", r"\bcode\b", r"\bcoding\b",
    r"\bfirmware\b", r"\bscript\b", r"\bbuild (error|fails?)\b", r"\bunit\b",
    r"\b[\w./\\-]+\.(py|ts|tsx|js|jsx|cs|cpp|cc|c|h|hpp|java|go|rs|ps1|ino|sh|sql|kt|swift|rb|php)\b",
]
REASONING = [
    r"\bplan\b", r"\barchitect\w*\b", r"\btrade-?offs?\b", r"\bpros and cons\b", r"\bcompare\b", r"\bcomparison\b",
    r"\bstrategy\b", r"\bstrategies\b", r"\banaly[sz]\w*\b", r"\broot cause\b", r"\bthink (it )?through\b",
    r"\bdeep dive\b", r"\bprove\b", r"\bwhy does\b", r"\bdesign (a|an|the)\b", r"\bevaluate\b", r"\brecommend\w*\b",
]


def _score(text: str, patterns: list[str], weight: int) -> tuple[int, list[str]]:
    hits = []
    for p in patterns:
        m = re.search(p, text, re.I)
        if m:
            hits.append(m.group(0).strip())
    return weight * len(hits), hits


@dataclass
class RouteDecision:
    action: str  # "stay" | "switch" | "suggest"
    target: str = ""
    category: str = ""
    reason: str = ""


class ModelRouter:
    def __init__(self, agent: Any, default_model: str, pinned: bool = False, mode: str | None = None,
                 config_file: Path = CONFIG_FILE) -> None:
        self.agent = agent
        self.config = dict(DEFAULT_CONFIG)
        if config_file.exists():
            try:
                self.config.update(json.loads(config_file.read_text(encoding="utf-8")))
            except Exception:
                pass
        self.config_file = config_file
        self.refusal_mode = str(self.config.get("refusal_fallback", "auto"))
        self.uncensored_until_turn = 0  # suppress "back to default" until this turn after a fallback
        self.mode = mode or str(self.config.get("mode", "auto"))
        self.default_model = str(self.config.get("default") or default_model)
        self.pinned = pinned
        self.always: set[str] = set()  # categories the user said "always" to this session
        self.declined: dict[str, int] = {}  # category -> turn number when last declined
        self.turn = 0
        self.general_streak = 0
        self._repo_cache: dict[str, bool] = {}
        self._installed: list[str] | None = None
        self._caps: dict[str, list[str]] = {}

    # ------------------------------------------------------------ model facts (cached)
    def invalidate_cache(self, default_model: str | None = None) -> None:
        """Clear cached model/capability facts (e.g. after failing over between Colibri and Ollama)."""
        self._installed = None
        self._caps.clear()
        if default_model and (self.default_model in ("", "auto") or default_model != self.default_model):
            if not self.config.get("default") or self.default_model in ("", "auto"):
                self.default_model = default_model

    def installed(self) -> list[str]:
        if self._installed is None:
            self._installed = self.agent._installed_model_names()
        return self._installed

    def caps(self, model: str) -> list[str]:
        if model not in self._caps:
            self._caps[model] = self.agent.model_capabilities(model)
        return self._caps[model]

    def _first_available(self, category: str, need: str = "tools") -> str:
        for m in self.config.get(category, []):
            if m in self.installed() and need in self.caps(m) and (category != "vision" or "vision" in self.caps(m)):
                return m
        return ""

    def is_code_repo(self, cwd: Path) -> bool:
        key = str(cwd).lower()
        if key not in self._repo_cache:
            roots = [cwd, *list(cwd.parents)[:3]]
            found = False
            for r in roots:
                if any((r / m).exists() for m in CODE_FILE_MARKERS) or any(next(r.glob(g), None) for g in CODE_GLOB_MARKERS):
                    found = True
                    break
                if (r / ".git").exists():
                    break  # stop at the repo root
            self._repo_cache[key] = found
        return self._repo_cache[key]

    # ------------------------------------------------------------ classification
    def classify(self, prompt: str, has_images: bool, cwd: Path) -> tuple[str, str, str]:
        """Return (category, strength, reason). strength: 'strong' | 'weak' | ''."""
        if has_images:
            return "vision", "strong", "an image is attached"
        text = prompt or ""
        s_strong, h1 = _score(text, CODE_STRONG, 2)
        s_weak, h2 = _score(text, CODE_WEAK, 1)
        code = s_strong + s_weak
        repo = self.is_code_repo(cwd)
        hits = ", ".join((h1 + h2)[:3])
        if code >= 3 or (code >= 2 and repo):
            return "code", "strong", f"coding task ({hits}{'; code repo' if repo else ''})"
        if code == 2:
            return "code", "weak", f"looks like a coding question ({hits})"
        r, rh = _score(text, REASONING, 1)
        if len(text) > 800:
            r += 1
        if r >= 2:
            return "reasoning", "weak", f"deep planning/analysis ({', '.join(rh[:3]) or 'long prompt'})"
        return "general", "", ""

    def _current_fits(self, category: str) -> bool:
        cur = self.agent.model
        if category == "vision":
            return "vision" in self.caps(cur)
        if category in ("code", "reasoning"):
            # any already-loaded "big" model is good enough; avoid ping-ponging between heavy models
            heavy = set(self.config.get("code", [])) | set(self.config.get("reasoning", []))
            return cur in self.config.get(category, []) or (cur in heavy and cur != self.default_model)
        return True

    # ------------------------------------------------------------ decisions
    def decide(self, prompt: str, has_images: bool, cwd: Path, mid_task: bool = False) -> RouteDecision:
        self.turn += 1
        category, strength, reason = self.classify(prompt, has_images, cwd)
        if category == "general":
            self.general_streak += 1
        else:
            self.general_streak = 0

        # A pinned or disabled router still speaks up when an image can't be seen at all.
        if (self.pinned or self.mode == "off") and not (category == "vision" and not self._current_fits("vision")):
            return RouteDecision("stay")

        if category == "general":
            back_after = int(self.config.get("return_to_default_after_general_turns", 2))
            if (self.agent.model != self.default_model and self.general_streak >= back_after
                    and self.default_model in self.installed() and not mid_task
                    and self.turn > self.uncensored_until_turn):
                act = "switch" if self.mode == "auto" else "suggest"
                return RouteDecision(act, self.default_model, "general",
                                     f"back to the fast model after {self.general_streak} everyday prompts")
            return RouteDecision("stay")

        if self._current_fits(category):
            return RouteDecision("stay", category=category)
        target = self._first_available(category)
        if not target or target == self.agent.model:
            return RouteDecision("stay", category=category)

        quiet = int(self.config.get("quiet_turns_after_decline", 4))
        if category in self.declined and self.turn - self.declined[category] <= quiet and category != "vision":
            return RouteDecision("stay", category=category)

        auto = (self.mode == "auto" and strength == "strong") or category in self.always
        if auto and not mid_task:
            return RouteDecision("switch", target, category, reason)
        return RouteDecision("suggest", target, category, reason + (" (a task is in progress)" if mid_task and auto else ""))

    def after_turn(self, struggled: bool, cwd: Path) -> RouteDecision:
        """Offer a bigger model when the current one just struggled (repeated failures / loop guard)."""
        if not struggled or self.mode == "off":
            return RouteDecision("stay")
        category = "code" if self.is_code_repo(cwd) else "reasoning"
        target = self._first_available(category) or self._first_available("reasoning" if category == "code" else "code")
        if not target or target == self.agent.model:
            return RouteDecision("stay")
        return RouteDecision("suggest", target, category, f"{self.agent.model} struggled on that turn")

    # ------------------------------------------------------------ refusal fallback
    def uncensored_model(self) -> str:
        """First installed uncensored model, preferring ones with native tool calling."""
        names = [m for m in self.config.get("uncensored", []) if m in self.installed()]
        for m in names:
            if "tools" in self.caps(m):
                return m
        return names[0] if names else ""

    def is_uncensored(self, model: str | None = None) -> bool:
        return (model or self.agent.model) in self.config.get("uncensored", [])

    def on_refusal(self, answer: str) -> RouteDecision:
        """Decide what to do after a finished turn whose answer may be a refusal."""
        if self.refusal_mode == "off" or self.is_uncensored():
            return RouteDecision("stay")
        phrase = detect_refusal(answer)
        if not phrase:
            return RouteDecision("stay")
        target = self.uncensored_model()
        if not target:
            return RouteDecision("stay", category="uncensored",
                                 reason=f'refused ("{phrase}") but no uncensored model is installed')
        reason = f'{self.agent.model} refused ("{phrase[:60]}")'
        auto = (self.refusal_mode == "auto" and not self.pinned) or "uncensored" in self.always
        return RouteDecision("switch" if auto else "suggest", target, "uncensored", reason)

    def note_fallback(self) -> None:
        """Stay on the uncensored model for a few turns so follow-ups don't refuse again."""
        self.uncensored_until_turn = self.turn + int(self.config.get("stay_uncensored_turns", 3))
        self.general_streak = 0

    def record_answer(self, decision: RouteDecision, answer: str) -> bool:
        """Apply the user's y/N/always answer to a suggestion. Returns True if we should switch."""
        a = (answer or "").strip().lower()
        if a in ("a", "always"):
            self.always.add(decision.category)
            return True
        if a in ("y", "yes"):
            return True
        self.declined[decision.category] = self.turn
        return False

    def status(self) -> str:
        state = "pinned (use /model auto to resume)" if self.pinned else self.mode
        lines = [f"Router: {state} | default: {self.default_model} | current: {self.agent.model}"]
        for cat in ("vision", "code", "reasoning"):
            avail = [m for m in self.config.get(cat, []) if m in self.installed()]
            lines.append(f"  {cat:9s} -> {', '.join(avail) or '(none installed)'}" + ("  [always]" if cat in self.always else ""))
        unc = [m for m in self.config.get("uncensored", []) if m in self.installed()]
        lines.append(f"  uncensored -> {', '.join(unc) or '(none installed)'}  [refusal fallback: {self.refusal_mode}]")
        lines.append(f"  config: {self.config_file}")
        return "\n".join(lines)
