"""Tests for the Claude Code-style agent machinery. Run: .venv\\Scripts\\python.exe -m pytest tests -q
(or plain: .venv\\Scripts\\python.exe tests\\test_agentic.py)"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama_web.agentic import (  # noqa: E402
    FileTracker, JobManager, LoopGuard, PermissionPolicy, TodoList, is_high_stakes_command, is_read_only_command,
    run_foreground, spool_tool_output,
)
from ollama_web.memory import MemoryStore  # noqa: E402
from ollama_web.workspace import edit_file_tool, preview_edit_file, resolve_path  # noqa: E402


def tmpdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="oa_test_"))


def test_edit_requires_unique_target():
    d = tmpdir(); f = d / "a.txt"; f.write_text("x = 1\nx = 1\ny = 2\n", encoding="utf-8")
    res = edit_file_tool("a.txt", "x = 1", "x = 9", d)
    assert "appears 2 times" in res["error"]
    assert f.read_text() == "x = 1\nx = 1\ny = 2\n"            # untouched
    res = edit_file_tool("a.txt", "x = 1", "x = 9", d, replace_all=True)
    assert res["replacements"] == 2 and f.read_text().count("x = 9") == 2


def test_multi_edit_is_all_or_nothing():
    d = tmpdir(); f = d / "b.py"; f.write_text("a = 1\nb = 2\n", encoding="utf-8")
    res = edit_file_tool("b.py", "", "", d, edits=[{"target": "a = 1", "replacement": "a = 10"},
                                                    {"target": "zzz", "replacement": "q"}])
    assert "Edit 2" in res["error"] and f.read_text() == "a = 1\nb = 2\n"
    res = edit_file_tool("b.py", "", "", d, edits=[{"target": "a = 1", "replacement": "a = 10"},
                                                    {"target": "b = 2", "replacement": "b = 20"}])
    assert res["edits_applied"] == 2 and f.read_text() == "a = 10\nb = 20\n"
    _, count, diff, err = preview_edit_file("b.py", "a = 10", "a = 11", d)
    assert not err and count == 1 and "+a = 11" in diff


def test_file_tracker_blocks_blind_and_stale_edits():
    d = tmpdir(); f = d / "c.txt"; f.write_text("hi", encoding="utf-8")
    ft = FileTracker()
    assert "not read" in ft.check_before_write(f)
    ft.record(f)
    assert ft.check_before_write(f) is None
    time.sleep(1.1); f.write_text("changed elsewhere", encoding="utf-8")
    assert "changed on disk" in ft.check_before_write(f)
    assert ft.check_before_write(d / "new.txt") is None       # creating new files is fine


def test_loop_guard_and_todos():
    g = LoopGuard()
    assert g.should_block("read_file", {"path": "x"}) is None
    assert g.should_block("read_file", {"path": "x"}) is None
    assert "attempted 3 times" in g.should_block("read_file", {"path": "x"})
    for _ in range(3):
        assert g.record_result(False) is None
    assert "in a row have failed" in g.record_result(False)
    t = TodoList()
    ok, _ = t.set([{"content": "a", "status": "in_progress"}, {"content": "b", "status": "in_progress"}])
    assert not ok
    ok, text = t.set([{"content": "a", "status": "completed"}, {"content": "b", "status": "in_progress"}, "c"])
    assert ok and "[x] a" in text and "[~] b" in text and "[ ] c" in text and t.summary().startswith("1/3")


def test_permission_policy():
    d = tmpdir()
    edit = {"path": "x.txt"}
    assert PermissionPolicy("plan").decide("edit_file", edit, d, resolve_path)[0] == "deny"
    assert PermissionPolicy("ask").decide("edit_file", edit, d, resolve_path)[0] == "ask"
    assert PermissionPolicy("accept-edits").decide("edit_file", edit, d, resolve_path)[0] == "allow"
    assert PermissionPolicy("accept-edits").decide("edit_file", {"path": "C:/Windows/x.txt"}, d, resolve_path)[0] == "ask"
    assert PermissionPolicy("accept-edits").decide("run_command", {"command": "dir"}, d, resolve_path)[0] == "ask"
    auto = PermissionPolicy("auto")
    assert auto.decide("run_command", {"command": "npm test"}, d, resolve_path)[0] == "allow"
    for risky in ("git push origin main", "schtasks /create /tn x", "Remove-Item foo -Recurse", "python upload_youtube.py"):
        assert auto.decide("run_command", {"command": risky}, d, resolve_path)[0] == "ask", risky
    assert auto.decide("ask_claude", {"prompt": "hi"}, d, resolve_path)[0] == "ask"


def test_read_only_commands():
    for cmd in ("ls", "Get-ChildItem -Recurse | Select-Object -First 5", "git status", "git log --oneline -5 | head -3",
                "Get-Content a.txt 2>$null", "python --version", "git diff --stat; git status", "rg -n foo src"):
        assert is_read_only_command(cmd), cmd
    for cmd in ("", "rm x", "ls; rm x", "ls && npm test", "ls & del x", "cat a > b", "echo $(rm x)", "echo `rm x`",
                "ls | ForEach-Object { del $_ }", "git push", "git branch -D x", "git -c core.pager=x log",
                "git diff --output=x", "git diff --outp=x", 'git diff --out"put"=x', "git log --ext-diff",
                "rg --pre evil x", "Get-Content \\\\host\\share\\x", 'cat "\\"/host/x', "cat /\\host/x",
                "ls\nrm x", "python -c x", "find . -delete", "FOO=1 ls", "./ls", "powershell ls", "rg 'a|b' src"):
        assert not is_read_only_command(cmd), cmd
    assert is_read_only_command("git log --format=%h") and not is_read_only_command("echo %X%", "cmd")


def test_formatting_is_not_high_stakes():
    for cmd in ("git log --format=%h", "Get-Process | Format-Table", "npm run format"):
        assert not is_high_stakes_command(cmd), cmd
    for cmd in ("format D:", "format.com d: /q", "Format-Volume -DriveLetter D"):
        assert is_high_stakes_command(cmd), cmd


def test_foreground_exit_codes():
    d = tmpdir()
    assert run_foreground("Write-Output ok", d)["exit_code"] == 0
    assert run_foreground("exit 3", d)["exit_code"] == 3
    assert run_foreground("Get-Item C:\\definitely\\missing\\path", d)["exit_code"] != 0
    r = run_foreground("echo hi", d, shell="cmd")
    assert r["exit_code"] == 0 and "hi" in r["stdout"]
    if shutil.which("bash"):
        assert run_foreground("false", d, shell="bash")["exit_code"] == 1


def test_background_jobs_wait_chain_and_notice():
    d = tmpdir()
    jm = JobManager(logs_dir=d / "logs")
    a = jm.start("Start-Sleep -Seconds 2; Write-Output 'stage one done'", d)
    b = jm.start("Write-Output 'stage two ran'", d, after_pid=a["pid"])
    w = jm.wait(a["pid"], until="stage one done", timeout=30)
    assert w["status"] == "pattern_found"
    w = jm.wait(b["pid"], timeout=30)
    assert w["status"] == "finished" and w["exit_code"] == 0 and "stage two ran" in w["tail"]
    time.sleep(1)
    notes = jm.poll_finished("cli")
    assert len(notes) == 2 and jm.poll_finished("cli") == []
    failing = jm.start("exit 7", d)
    assert jm.wait(failing["pid"], timeout=30)["exit_code"] == 7


def test_spool_and_memory():
    small = spool_tool_output("t", {"a": 1})
    assert json.loads(small) == {"a": 1}
    big = json.loads(spool_tool_output("t", {"blob": "x" * 50000}))
    assert big["truncated"] and Path(big["full_output_saved_to"]).exists()
    m = MemoryStore(tmpdir() / "memory.json")
    assert m.add("Prefers small commits", mtype="feedback", why="easier review", how="one change per commit")[0]
    assert m.add("Uses Windows 10")[0]
    ok, msg = m.add("Prefers small commits", why="easier to revert")
    assert ok and msg.startswith("Updated")
    block = m.format_for_prompt()
    assert "How the user wants you to work" in block and "Why: easier to revert" in block and "Other notes" in block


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
