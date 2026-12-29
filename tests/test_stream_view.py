"""Tests that streamed answers appear once in the scrollback. Run: .venv\\Scripts\\python.exe tests\\test_stream_view.py"""

from __future__ import annotations

import io
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console  # noqa: E402
from rich.markdown import Markdown  # noqa: E402

from ollama_web import cli  # noqa: E402

WIDTH, HEIGHT = 80, 15


class Terminal(io.StringIO):
    """Just enough of a terminal: a window over a scrollback that can no longer be changed."""

    def __init__(self) -> None:
        super().__init__()
        self.lines, self.row, self.col = [""], 0, 0

    def write(self, text: str) -> int:
        for part in re.findall(r"\x1b\[[?\d;]*[A-Za-z]|\r|\n|[^\x1b\r\n]+", text):
            if part == "\n":
                self.row, self.col = self.row + 1, 0
                if self.row == len(self.lines):
                    self.lines.append("")
            elif part == "\r":
                self.col = 0
            elif part.startswith("\x1b"):
                if part[-1] == "A":
                    top = max(0, len(self.lines) - HEIGHT)
                    self.row = max(top, self.row - int(part[2:-1] or 1))
                elif part[-1] == "K":
                    self.lines[self.row] = ""
                else:
                    assert part[-1] in "mhl", repr(part)
            else:
                line = self.lines[self.row].ljust(self.col)
                self.lines[self.row] = line[: self.col] + part + line[self.col + len(part):]
                self.col += len(part)
                assert self.col <= WIDTH, repr(part)
        return len(text)

    def text(self) -> str:
        return "\n".join(line.rstrip() for line in self.lines)


def run_turn(steps, terminal: bool = True) -> str:
    """Run one CLI turn; steps(kw) plays the model by calling the callbacks and returns the answer."""
    out = Terminal() if terminal else io.StringIO()
    console = Console(file=out, force_terminal=terminal, legacy_windows=False, width=WIDTH, height=HEIGHT,
                      color_system="standard" if terminal else None, _environ={})

    def ask(prompt, **kw):
        return SimpleNamespace(answer=steps(kw), thinking="", tool_events=[], sources=[], elapsed_s=1.0, model="m",
                               total_in_tokens=1, total_out_tokens=1, tokens_per_sec=1.0, cancelled=False)

    agent = SimpleNamespace(model="m", ask=ask, router=None, last_turn_struggled=False, num_ctx=1000,
                            estimated_ctx_tokens=lambda: 1, session_in_tokens=1, session_out_tokens=1)
    real = cli._make_approval_handler
    # Approves everything, pausing the display the way a real prompt does.
    cli._make_approval_handler = lambda **kw: lambda name, args: (kw["pause_ui"](), kw["resume_ui"](), True)[-1]
    try:
        assert cli._run_turn(console, agent, "hi") == 0
    finally:
        cli._make_approval_handler = real
    return out.text() if terminal else out.getvalue()


def stream(kw, text: str) -> str:
    for token in re.findall(r"\s*\S+|\s+$", text):
        kw["on_token"](token)
        time.sleep(0.004)
    return text


LONG = "\n\n".join(
    [f"## Part{i}x\n\nThis is paragraph{i}x with **bold** words, long enough to wrap over the edge of the window."
     for i in range(4)]
    + ["- " + "\n- ".join(f"item{i}x" for i in range(25)),
       "```python\n" + "\n".join(f"code{i}x = 1" for i in range(25)) + "\n```",
       "| a | b |\n|---|---|\n" + "\n".join(f"| cell{i}x | y |" for i in range(20)),
       "The endx"])


def test_long_answer_is_printed_once_and_matches_a_plain_render():
    shown = run_turn(lambda kw: (kw["on_thinking_start"](1), stream(kw, LONG))[1])
    words = re.findall(r"\b(?:Part|paragraph|item|code|cell|end)\d*x\b", LONG)
    counts = {w: len(re.findall(rf"\b{w}\b", shown)) for w in words}
    assert set(counts.values()) == {1}, {w: n for w, n in counts.items() if n != 1}
    plain = Console(file=io.StringIO(), width=WIDTH, color_system=None, _environ={})
    plain.print(Markdown(LONG))
    expected = "\n".join(line.rstrip() for line in plain.file.getvalue().splitlines()).strip()
    assert expected in shown


def test_text_before_an_approval_is_not_repeated_after_it():
    def steps(kw):
        kw["on_thinking_start"](1)
        stream(kw, "Let me checkfirst.")
        kw["on_approval_needed"]("run_command", {})
        kw["on_thinking_start"](2)
        return stream(kw, "All donenow.")

    shown = run_turn(steps)
    assert shown.count("checkfirst") == 1 and shown.count("donenow") == 1, shown


def test_answer_that_was_not_streamed_is_still_printed():
    assert run_turn(lambda kw: (kw["on_thinking_start"](1), "Onlyonce")[1]).count("Onlyonce") == 1


def test_piped_output_has_the_answer_once():
    shown = run_turn(lambda kw: (kw["on_thinking_start"](1), stream(kw, LONG))[1], terminal=False)
    assert shown.count("item7x") == 1 and shown.count("endx") == 1


if __name__ == "__main__":
    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {exc!r}")
    sys.exit(1 if failures else 0)
