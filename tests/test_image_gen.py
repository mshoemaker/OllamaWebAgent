"""Tests for OllamaWebAgent multi-backend image generation wiring."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama_web.agent import APPROVAL_REQUIRED_TOOLS, READ_ONLY_TOOLS, ACTION_TOOLS  # noqa: E402
from ollama_web.agentic import PermissionPolicy  # noqa: E402
from ollama_web.image_gen import (  # noqa: E402
    generate_image_tool,
    generate_with_comfyui,
    generate_with_sdxl,
    image_gen_status,
    resolve_backend,
    resolve_output_path,
)
from ollama_web.workspace import resolve_path  # noqa: E402


def _tmpdir() -> Path:
    return Path(tempfile.mkdtemp(prefix="oa_img_test_"))


def test_tool_registered_and_requires_approval():
    action_names = {t["function"]["name"] for t in ACTION_TOOLS}
    ro_names = {t["function"]["name"] for t in READ_ONLY_TOOLS}
    assert "generate_image" in action_names
    assert "generate_image" not in ro_names
    assert "generate_image" in APPROVAL_REQUIRED_TOOLS


def test_permission_policy_for_generate_image():
    d = _tmpdir()
    assert PermissionPolicy("plan").decide("generate_image", {"prompt": "cat"}, d, resolve_path)[0] == "deny"
    assert PermissionPolicy("ask").decide("generate_image", {"prompt": "cat", "backend": "sdxl"}, d, resolve_path)[0] == "ask"
    assert PermissionPolicy("auto").decide("generate_image", {"prompt": "cat", "backend": "sdxl"}, d, resolve_path)[0] == "allow"
    assert PermissionPolicy("auto").decide("generate_image", {"prompt": "cat", "backend": "agy"}, d, resolve_path)[0] == "ask"


def test_resolve_backend_and_output_path():
    d = _tmpdir()
    assert resolve_backend("sdxl") == "sdxl"
    assert resolve_backend("comfyui") == "comfyui"
    assert resolve_backend("agy") == "agy"

    with mock.patch("ollama_web.image_gen.is_comfyui_running", return_value=True):
        assert resolve_backend("auto") == "comfyui"
    with mock.patch("ollama_web.image_gen.is_comfyui_running", return_value=False), mock.patch(
        "ollama_web.image_gen.is_sdxl_available", return_value=True
    ):
        assert resolve_backend("auto") == "sdxl"

    out = resolve_output_path(d, "sub/test_img", backend="sdxl")
    assert out == (d / "sub" / "test_img.png").resolve()
    auto_out = resolve_output_path(d, "", backend="sdxl")
    assert auto_out.parent == (d / "generated_images").resolve()
    assert auto_out.name.startswith("sdxl_") and auto_out.suffix == ".png"


def test_generate_with_sdxl_mocked():
    d = _tmpdir()
    out = d / "out.png"
    fake_py = d / "python.exe"
    fake_script = d / "gen_images.py"
    fake_py.write_text("", encoding="utf-8")
    fake_script.write_text("", encoding="utf-8")

    def fake_run(cmd, **kwargs):
        # Write gen_v1.png inside the temp out_dir passed as cmd[3]
        Path(cmd[3], "gen_v1.png").write_bytes(b"\x89PNG\r\n\x1a\nfakepng")
        return mock.Mock(returncode=0, stdout="ok", stderr="")

    with mock.patch("ollama_web.image_gen.subprocess.run", side_effect=fake_run):
        res = generate_with_sdxl(
            "a snowy glacier station",
            out,
            width=830,
            height=1210,
            steps=20,
            seed=42,
            python_exe=fake_py,
            script_path=fake_script,
        )
    assert res["status"] == "completed"
    assert res["backend"] == "sdxl"
    assert res["width"] == 768 and res["height"] == 1152
    assert out.is_file() and out.read_bytes().startswith(b"\x89PNG")


def test_generate_with_comfyui_mocked():
    d = _tmpdir()
    out = d / "comfy.png"

    def fake_req(server_url, path, data=None, timeout=30.0):
        if path == "/prompt":
            return json.dumps({"prompt_id": "pid-1"}).encode()
        if path == "/history/pid-1":
            return json.dumps(
                {"pid-1": {"status": {"status_str": "success"}, "outputs": {"8": {"images": [{"filename": "x.png"}]}}}}
            ).encode()
        if path.startswith("/view?"):
            return b"\x89PNG\r\n\x1a\ncomfy"
        raise AssertionError(f"Unexpected path {path}")

    with mock.patch("ollama_web.image_gen.is_comfyui_running", return_value=True), mock.patch(
        "ollama_web.image_gen._comfy_request", side_effect=fake_req
    ):
        res = generate_with_comfyui("arctic wolf", out, width=768, height=512, steps=15, seed=7)
    assert res["status"] == "completed"
    assert res["backend"] == "comfyui"
    assert out.read_bytes().startswith(b"\x89PNG")


def test_empty_prompt_rejected_and_status_shape():
    d = _tmpdir()
    res = generate_image_tool("   ", d)
    assert "error" in res
    st = image_gen_status()
    assert set(st.keys()) == {"sdxl", "comfyui", "agy"}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("ALL IMAGE_GEN TESTS PASSED")
