"""Tests for /undo and the bundled skills. Run: .venv\\Scripts\\python.exe tests\\test_undo.py"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama_web.agent import OllamaWebAgent  # noqa: E402
from ollama_web.extras import list_skills, load_skill  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def make() -> tuple[OllamaWebAgent, Path]:
    cwd = Path(tempfile.mkdtemp(prefix="oa_undo_")).resolve()
    return OllamaWebAgent(model="x", cwd=cwd, permission_mode="accept-edits", lean=False, remote_mode=True), cwd


def call(agent: OllamaWebAgent, name: str, **args) -> dict:
    res, _ = agent._execute_tool(name, args, set(), {})
    assert not res.get("error"), res
    return res


def test_undo_goes_back_turn_by_turn():
    agent, cwd = make()
    f = cwd / "a.txt"
    original = b"one\r\ntwo\xff\r\n"  # exact bytes must come back, even ones the edit tool can't keep
    f.write_bytes(original)
    agent.edits.begin_turn()
    call(agent, "read_file", path="a.txt")
    call(agent, "edit_file", path="a.txt", target="one", replacement="1")
    call(agent, "multi_edit", path="a.txt", edits=[{"target": "two", "replacement": "2"}])
    after_first = f.read_bytes()
    agent.edits.begin_turn()
    call(agent, "write_file", path="new.txt", content="n")
    call(agent, "write_file", path="a.txt", content="replaced")
    agent.edits.begin_turn()  # a turn without edits is skipped

    restored, skipped = agent.undo_last_edits()
    assert set(restored) == {f, cwd / "new.txt"} and not skipped
    assert f.read_bytes() == after_first and not (cwd / "new.txt").exists()
    agent.undo_last_edits()
    assert f.read_bytes() == original
    assert agent.undo_last_edits() == ([], {})


def test_undo_never_loses_later_changes():
    agent, cwd = make()
    f = cwd / "a.txt"
    call(agent, "write_file", path="a.txt", content="agent")
    f.write_text("user")
    restored, skipped = agent.undo_last_edits()
    assert restored == [] and f in skipped and f.read_text() == "user"


def test_model_is_told_and_must_read_again():
    agent, cwd = make()
    (cwd / "a.txt").write_text("old")
    call(agent, "read_file", path="a.txt")
    call(agent, "write_file", path="a.txt", content="new")
    agent.undo_last_edits()
    assert "a.txt" in agent._undo_notice
    res, _ = agent._execute_tool("write_file", {"path": "a.txt", "content": "again"}, set(), {})
    assert res["status"] == "needs_read"
    agent._call_ollama = agent._call_openai_compat = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stop"))
    try:
        agent.ask("hello")
    except Exception:
        pass
    sent = agent._turn_user_msg["content"]
    assert "undid your edits" in sent and sent.endswith("hello") and not agent._undo_notice


def test_bundled_skills_load():
    skills = {s["name"]: s for s in list_skills(REPO / "skills")}
    for name in ("debug", "init-project", "commit"):
        assert skills[name]["description"] and skills[name]["when_to_use"] and skills[name]["args"], name
        ok, _, body = load_skill(REPO / "skills", name)
        assert ok and body and not body.startswith("---"), name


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
