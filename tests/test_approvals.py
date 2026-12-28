"""Tests for when the CLI asks before acting. Run: .venv\\Scripts\\python.exe tests\\test_approvals.py"""

from __future__ import annotations

import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rich.console import Console  # noqa: E402

from ollama_web import cli  # noqa: E402
from ollama_web.agentic import PermissionPolicy  # noqa: E402
from ollama_web.workspace import resolve_path  # noqa: E402


class Asker:
    """Runs the real policy + approval handler with scripted answers and records each question."""

    def __init__(self, mode: str = "accept-edits", prefixes: tuple[str, ...] = ()) -> None:
        self.cwd = Path(tempfile.mkdtemp(prefix="oa_ask_")).resolve()
        self.agent = SimpleNamespace(policy=PermissionPolicy(mode), cwd=self.cwd)
        self.console = Console(file=io.StringIO(), width=200)
        self.questions: list[str] = []
        self.answer = "n"
        self.console.input = self._input  # type: ignore[method-assign]
        self.prefixes = list(prefixes)

    def _input(self, prompt: str) -> str:
        with self.console.capture() as cap:
            self.console.print(prompt)
        self.questions.append(cap.get())
        return self.answer

    def run(self, name: str, answer: str = "n", **args) -> tuple[bool, bool]:
        """Return (allowed, asked)."""
        self.answer = answer
        before = len(self.questions)
        decision, _ = self.agent.policy.decide(name, args, self.cwd, resolve_path)
        ok = decision == "allow"
        if decision == "ask":
            old = cli._load_allowlist, cli._save_allowlist, cli.sys
            cli._load_allowlist = lambda: (list(self.prefixes), list(cli.DEFAULT_ALWAYS_PROMPT_SUBSTRINGS))
            cli._save_allowlist = lambda p, b: setattr(self, "prefixes", p)
            cli.sys = SimpleNamespace(stdin=SimpleNamespace(isatty=lambda: True))
            try:
                ok = cli._make_approval_handler(self.console, self.agent, lambda: None, lambda: None)(name, args)
            finally:
                cli._load_allowlist, cli._save_allowlist, cli.sys = old
        return ok, len(self.questions) > before


def test_default_mode_edits_and_looks_without_asking():
    a = Asker()
    assert a.run("write_file", path="a.txt", content="x") == (True, False)
    assert a.run("run_command", command="git status | Select-Object -First 3") == (True, False)
    assert a.run("run_command", command="npm test") == (False, True)
    assert a.run("run_command", command="ls", background=True) == (False, True)


def test_always_for_edits_covers_only_that_folder():
    a = Asker("ask")
    assert a.run("write_file", "a", path="a.txt", content="x") == (True, True)
    assert "[a]lways" in a.questions[0] and "[y]es" in a.questions[0]
    assert a.run("write_file", path="sub/b.txt", content="x") == (True, False)
    other = Path(tempfile.mkdtemp(prefix="oa_other_")).resolve()
    assert a.run("write_file", path=str(other / "c.txt"), content="x") == (False, True)
    # Sensitive files always ask and never offer "always"
    assert a.run("write_file", "a", path=".env", content="x") == (False, True)
    assert "lways" not in a.questions[-1]
    # Nor does a file straight in the home folder open up all of it
    assert a.run("write_file", "a", path=str(Path.home() / "zz_none.txt"), content="x") == (False, True)


def test_always_for_commands():
    a = Asker()
    assert a.run("run_command", "a", command="npm test") == (True, True)
    assert a.run("run_command", command="npm test -- -v") == (True, False)
    # These would never match, or would allow anything, so "always" isn't offered
    for cmd in ("npm test | tee x", "powershell -File x.ps1", "python -c 1", "git push origin main"):
        assert a.run("run_command", "a", command=cmd) == (False, True), cmd
        assert "lways" not in a.questions[-1], cmd
    assert a.prefixes == ["npm test"]


def test_broad_prefix_cannot_approve_high_stakes():
    a = Asker(prefixes=("powershell", "git"))
    assert a.run("run_command", command="git fetch") == (True, False)
    assert a.run("run_command", command="powershell Remove-Item x") == (False, True)
    assert a.run("run_command", command="git push") == (False, True)
    assert "[y/N]" in a.questions[-1]
    # Naming the action itself is a deliberate choice, so it is kept
    a = Asker(prefixes=("git push", "gh"))
    assert a.run("run_command", command="git push origin main") == (True, False)
    assert a.run("run_command", command="gh release create v1") == (False, True)


def test_always_for_downloads_is_per_site():
    a = Asker()
    assert a.run("download_file", "a", url="https://a.example/x.zip") == (True, True)
    assert a.run("download_file", url="https://a.example/y.zip") == (True, False)
    assert a.run("download_file", url="https://b.example/y.zip") == (False, True)
    (a.cwd / "x.zip").write_text("x")
    assert a.run("download_file", url="https://a.example/x.zip") == (False, True)  # would overwrite
    assert a.run("download_file", url="https://a.example/y", destination=".git/hooks/z") == (False, True)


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
