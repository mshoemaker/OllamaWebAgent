"""Live view of a streaming Markdown answer that never repeats text in the scrollback.

A terminal can only redraw what is still on screen. Redrawing an answer taller than the window
pushes another copy of it into the scrollback on every refresh. So finished blocks are printed once,
for good, and only the unfinished end is redrawn, cut to what fits in the window.
"""

from __future__ import annotations

import time

from markdown_it import MarkdownIt
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.segment import Segment, Segments

REFRESH_S = 1 / 12


class StreamView:
    def __init__(self, console: Console) -> None:
        self.console = console
        self._options = console.options  # one width for the whole answer, even if the window is resized
        self._parser = MarkdownIt().enable("strikethrough").enable("table")
        self._text = ""
        self._stable = ""  # leading blocks that more text can no longer change
        self._printed = 0  # rendered lines already printed for good
        self._last_draw = 0.0
        self._live: Live | None = None

    def _render(self, text: str) -> list[list[Segment]]:
        return self.console.render_lines(Markdown(text), self._options.update(height=None), pad=False)

    def _print(self, lines: list[list[Segment]]) -> None:
        if lines:
            segments = [seg for line in lines for seg in (*line, Segment.line())]
            self.console.print(Segments(segments), end="")
            self._printed += len(lines)

    def _stable_text(self) -> str:
        """Everything before the last top-level block, which may still grow."""
        starts = [t.map[0] for t in self._parser.parse(self._text) if t.level == 0 and t.map and t.nesting >= 0]
        return "".join(self._text.splitlines(keepends=True)[: starts[-1]]) if starts else ""

    def feed(self, token: str) -> None:
        self._text += token
        if not self.console.is_terminal:
            return  # finish() prints it all once
        if self._live is None:
            self._live = Live(console=self.console, auto_refresh=False, transient=True, vertical_overflow="crop")
            self._live.start()
        if "\n" in token:
            stable = self._stable_text()
            if len(stable) > len(self._stable):
                self._stable = stable
                new = self._render(stable)[self._printed:]
                # Clear the redrawn part first, so its lines are not shown twice for a moment.
                self._live.update(Segments([]), refresh=True)
                self._print(new)
                self._last_draw = 0.0
        now = time.monotonic()
        if now - self._last_draw < REFRESH_S:
            return
        self._last_draw = now
        room = max(1, self.console.height - 2)
        tail = self._render(self._text)[self._printed:][-room:]
        self._live.update(Segments([seg for line in tail for seg in (*line, Segment.line())]), refresh=True)

    def finish(self) -> None:
        """Remove the redrawn part and print what is left of the answer. Safe to call twice."""
        if self._live is not None:
            self._live.stop()
            self._live = None
        if self._text:
            self._print(self._render(self._text)[self._printed:])
            self._text = ""
