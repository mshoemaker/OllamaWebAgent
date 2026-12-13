"""Multi-backend image generation for OllamaWebAgent: local SDXL, local ComfyUI, or Antigravity (agy)."""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .consultants import consult_antigravity, find_antigravity

DEFAULT_SDXL_PYTHON = Path(
    os.environ.get("OLLAMA_WEB_SDXL_PYTHON", r"D:\Sandbox\BookStudio\.venv\Scripts\python.exe")
)
DEFAULT_SDXL_SCRIPT = Path(
    os.environ.get("OLLAMA_WEB_SDXL_SCRIPT", r"D:\Sandbox\BookStudio\tools\gen_images.py")
)
DEFAULT_COMFYUI_URL = os.environ.get("OLLAMA_WEB_COMFYUI_URL", "http://127.0.0.1:8188").rstrip("/")
DEFAULT_COMFYUI_CKPT = os.environ.get(
    "OLLAMA_WEB_COMFYUI_CKPT", "Realistic_Vision_V6.0_NV_B1_fp16.safetensors"
)
DEFAULT_COMFYUI_VAE = os.environ.get(
    "OLLAMA_WEB_COMFYUI_VAE", "vae-ft-mse-840000-ema-pruned.safetensors"
)
DEFAULT_COMFYUI_START = Path(
    os.environ.get("OLLAMA_WEB_COMFYUI_START", r"D:\Sandbox\PhotoGenTest\comfyui\run_comfyui.cmd")
)

DEFAULT_NEGATIVE = (
    "text, letters, words, watermark, signature, logo, frame, border, "
    "lowres, blurry, jpeg artifacts, deformed, extra limbs, extra fingers, bad hands, bad anatomy"
)


def is_comfyui_running(server_url: str = DEFAULT_COMFYUI_URL, timeout: float = 1.5) -> bool:
    try:
        req = urllib.request.Request(f"{server_url.rstrip('/')}/system_stats")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def is_sdxl_available(
    python_exe: Path = DEFAULT_SDXL_PYTHON,
    script_path: Path = DEFAULT_SDXL_SCRIPT,
) -> bool:
    return python_exe.is_file() and script_path.is_file()


def image_gen_status(
    comfyui_url: str = DEFAULT_COMFYUI_URL,
    sdxl_python: Path = DEFAULT_SDXL_PYTHON,
    sdxl_script: Path = DEFAULT_SDXL_SCRIPT,
) -> dict[str, Any]:
    """Report availability of all three image generation backends."""
    comfy_up = is_comfyui_running(comfyui_url)
    sdxl_ok = is_sdxl_available(sdxl_python, sdxl_script)
    agy_bin = find_antigravity()
    return {
        "sdxl": {
            "available": sdxl_ok,
            "python": str(sdxl_python),
            "script": str(sdxl_script),
            "local_gpu": True,
        },
        "comfyui": {
            "available": comfy_up,
            "url": comfyui_url,
            "start_script": str(DEFAULT_COMFYUI_START),
            "local_gpu": True,
        },
        "agy": {
            "available": bool(agy_bin),
            "binary": agy_bin or "",
            "local_gpu": False,
            "uses_cloud_quota": True,
        },
    }


def resolve_backend(
    requested: str = "auto",
    comfyui_url: str = DEFAULT_COMFYUI_URL,
    sdxl_python: Path = DEFAULT_SDXL_PYTHON,
    sdxl_script: Path = DEFAULT_SDXL_SCRIPT,
) -> str:
    req = (requested or "auto").strip().lower()
    if req in ("sdxl", "comfyui", "agy"):
        return req
    if is_comfyui_running(comfyui_url):
        return "comfyui"
    if is_sdxl_available(sdxl_python, sdxl_script):
        return "sdxl"
    if find_antigravity():
        return "agy"
    return "sdxl"


def resolve_output_path(cwd: Path, output_path: str = "", backend: str = "img") -> Path:
    if (output_path or "").strip():
        p = Path(output_path).expanduser()
        if not p.is_absolute():
            p = cwd / p
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            p = p.with_suffix(".png")
        return p.resolve()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return (cwd / "generated_images" / f"{backend}_{stamp}.png").resolve()


def _round_dim(value: int, default: int) -> int:
    v = int(value or default)
    v = max(256, min(v, 1536))
    return max(256, (v // 64) * 64)


def generate_with_sdxl(
    prompt: str,
    out_path: Path,
    *,
    width: int = 1024,
    height: int = 1024,
    steps: int = 25,
    negative_prompt: str = "",
    seed: int | None = None,
    python_exe: Path = DEFAULT_SDXL_PYTHON,
    script_path: Path = DEFAULT_SDXL_SCRIPT,
    timeout: int = 900,
) -> dict[str, Any]:
    if not is_sdxl_available(python_exe, script_path):
        return {
            "error": (
                f"Local SDXL is not configured (expected {python_exe} and {script_path}). "
                "Set OLLAMA_WEB_SDXL_PYTHON / OLLAMA_WEB_SDXL_SCRIPT or use backend='comfyui' or 'agy'."
            )
        }
    w = _round_dim(width, 1024)
    h = _round_dim(height, 1024)
    n_steps = max(4, min(int(steps or 25), 60))
    use_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
    neg = (negative_prompt or "").strip() or DEFAULT_NEGATIVE

    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="oa_sdxl_") as tmp:
        tmp_dir = Path(tmp)
        cfg_file = tmp_dir / "prompt.json"
        cfg_data = {
            "model": "stabilityai/stable-diffusion-xl-base-1.0",
            "vae": "madebyollin/sdxl-vae-fp16-fix",
            "steps": n_steps,
            "guidance": 6.5,
            "variants": 1,
            "style": "highly detailed",
            "negative": neg,
            "characters": {},
            "images": [
                {
                    "id": "gen",
                    "chapter": 0,
                    "size": [w, h],
                    "seed": use_seed,
                    "prompt": prompt.strip(),
                }
            ],
        }
        cfg_file.write_text(json.dumps(cfg_data, indent=2), encoding="utf-8")
        cmd = [
            str(python_exe),
            str(script_path),
            str(cfg_file),
            str(tmp_dir),
            "--variants",
            "1",
            "--steps",
            str(n_steps),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(script_path.parent.parent),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"backend": "sdxl", "error": f"SDXL generation timed out after {timeout}s."}
        except Exception as exc:
            return {"backend": "sdxl", "error": f"Failed to run SDXL: {exc}"}

        generated = tmp_dir / "gen_v1.png"
        if proc.returncode != 0 or not generated.is_file():
            tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-1200:]
            return {
                "backend": "sdxl",
                "exit_code": proc.returncode,
                "error": tail or "SDXL did not produce an output image.",
            }
        shutil.copy2(generated, out_path)

    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "status": "completed",
        "backend": "sdxl",
        "path": str(out_path),
        "width": w,
        "height": h,
        "steps": n_steps,
        "seed": use_seed,
        "size_bytes": out_path.stat().st_size,
        "elapsed_s": elapsed,
    }


def _comfy_request(server_url: str, path: str, data: dict[str, Any] | None = None, timeout: float = 30.0) -> bytes:
    payload = json.dumps(data).encode("utf-8") if data is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(f"{server_url.rstrip('/')}{path}", data=payload, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def generate_with_comfyui(
    prompt: str,
    out_path: Path,
    *,
    width: int = 768,
    height: int = 512,
    steps: int = 30,
    negative_prompt: str = "",
    seed: int | None = None,
    server_url: str = DEFAULT_COMFYUI_URL,
    ckpt_name: str = DEFAULT_COMFYUI_CKPT,
    vae_name: str = DEFAULT_COMFYUI_VAE,
    timeout: int = 300,
) -> dict[str, Any]:
    if not is_comfyui_running(server_url):
        return {
            "backend": "comfyui",
            "error": (
                f"ComfyUI server is not reachable at {server_url}. "
                f"Start it first ({DEFAULT_COMFYUI_START}) or use backend='sdxl' or 'agy'."
            ),
        }
    w = _round_dim(width, 768)
    h = _round_dim(height, 512)
    n_steps = max(4, min(int(steps or 30), 60))
    use_seed = int(seed) if seed is not None else random.randint(1, 2**31 - 1)
    neg = (negative_prompt or "").strip() or DEFAULT_NEGATIVE

    wf = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": vae_name}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt.strip(), "clip": ["1", 1]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["1", 1]}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "6": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["1", 0],
                "positive": ["3", 0],
                "negative": ["4", 0],
                "latent_image": ["5", 0],
                "seed": use_seed,
                "steps": n_steps,
                "cfg": 5.5,
                "sampler_name": "dpmpp_2m",
                "scheduler": "karras",
                "denoise": 1.0,
            },
        },
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["2", 0]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": "ollama_web"}},
    }

    t0 = time.perf_counter()
    try:
        queued = json.loads(_comfy_request(server_url, "/prompt", {"prompt": wf}))
        pid = queued["prompt_id"]
        deadline = time.monotonic() + timeout
        entry: dict[str, Any] | None = None
        while time.monotonic() < deadline:
            hist = json.loads(_comfy_request(server_url, f"/history/{pid}"))
            if pid in hist:
                entry = hist[pid]
                break
            time.sleep(1.5)
        if not entry:
            return {"backend": "comfyui", "error": f"ComfyUI job {pid} timed out after {timeout}s."}
        if entry.get("status", {}).get("status_str") == "error":
            return {"backend": "comfyui", "error": f"ComfyUI error: {json.dumps(entry['status'])[:1000]}"}
        img = entry["outputs"]["8"]["images"][0]
        q = f"/view?filename={img['filename']}&subfolder={img.get('subfolder', '')}&type={img.get('type', 'output')}"
        raw = _comfy_request(server_url, q)
    except Exception as exc:
        return {"backend": "comfyui", "error": f"ComfyUI request failed: {exc}"}

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    elapsed = round(time.perf_counter() - t0, 1)
    return {
        "status": "completed",
        "backend": "comfyui",
        "path": str(out_path),
        "width": w,
        "height": h,
        "steps": n_steps,
        "seed": use_seed,
        "size_bytes": out_path.stat().st_size,
        "elapsed_s": elapsed,
    }


def generate_with_antigravity(
    prompt: str,
    out_path: Path,
    cwd: Path,
    *,
    width: int = 1024,
    height: int = 1024,
    timeout: int = 240,
) -> dict[str, Any]:
    aspect = "square (1:1)"
    if width and height:
        if width > height * 1.15:
            aspect = f"landscape ({width}x{height})"
        elif height > width * 1.15:
            aspect = f"portrait ({width}x{height})"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agy_prompt = (
        f"Generate an image ({aspect}) matching this description and copy/save the resulting image file "
        f"to the exact path `{out_path}`:\n\n{prompt.strip()}\n\n"
        "Reply with the final saved file path."
    )
    t0 = time.perf_counter()
    res = consult_antigravity(prompt=agy_prompt, cwd=cwd, mode="auto", timeout=timeout)
    elapsed = round(time.perf_counter() - t0, 1)
    if res.get("error"):
        return {"backend": "agy", "error": res["error"], "elapsed_s": elapsed}

    final_path = out_path
    if not final_path.is_file():
        # Antigravity may have saved in its artifact dir and printed the path; try to locate and copy it.
        resp_text = str(res.get("response", ""))
        matches = re.findall(r"[A-Za-z]:\\[^\s`\"'<>|*?\r\n]+\.(?:png|jpg|jpeg|webp)", resp_text, re.I)
        for cand_str in reversed(matches):
            cand = Path(cand_str)
            if cand.is_file():
                final_path = out_path.with_suffix(cand.suffix.lower())
                shutil.copy2(cand, final_path)
                break

    if not final_path.is_file():
        return {
            "backend": "agy",
            "error": "Antigravity finished but no saved image file was found.",
            "response": str(res.get("response", ""))[:1000],
            "elapsed_s": elapsed,
        }
    return {
        "status": "completed",
        "backend": "agy",
        "path": str(final_path),
        "size_bytes": final_path.stat().st_size,
        "elapsed_s": elapsed,
        "response": str(res.get("response", ""))[:600],
    }


def generate_image_tool(
    prompt: str,
    cwd: Path,
    *,
    backend: str = "auto",
    output_path: str = "",
    width: int = 0,
    height: int = 0,
    steps: int = 0,
    negative_prompt: str = "",
    seed: int | None = None,
) -> dict[str, Any]:
    prompt_clean = (prompt or "").strip()
    if not prompt_clean:
        return {"error": "Image prompt cannot be empty."}
    chosen = resolve_backend(backend)
    out = resolve_output_path(cwd, output_path, backend=chosen)
    if chosen == "sdxl":
        return generate_with_sdxl(
            prompt_clean,
            out,
            width=width or 1024,
            height=height or 1024,
            steps=steps or 25,
            negative_prompt=negative_prompt,
            seed=seed,
        )
    if chosen == "comfyui":
        return generate_with_comfyui(
            prompt_clean,
            out,
            width=width or 768,
            height=height or 512,
            steps=steps or 30,
            negative_prompt=negative_prompt,
            seed=seed,
        )
    if chosen == "agy":
        return generate_with_antigravity(
            prompt_clean,
            out,
            cwd,
            width=width or 1024,
            height=height or 1024,
        )
    return {"error": f"Unknown image generation backend: {chosen}"}
