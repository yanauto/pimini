#!/usr/bin/env python3
"""Zero-waste Gemma-4-26B-A4B-it PEFT LoRA -> convert_lora_to_gguf.py -> llama-server --lora smoke test.

Instantiates the exact Gemma-4-26B-A4B-it architecture on PyTorch's `meta` device (0 GiB base weight
download, 0 VRAM), applies our production `LoraConfig` allowlist, materializes only the tiny LoRA A/B
safetensors, exports an F16 GGUF LoRA via llama.cpp, and verifies live `--lora` loading + inference
against the real quantized `gemma-4-26B_q4_0-it.gguf` on `llama-server`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForImageTextToText

CST = timezone(timedelta(hours=8))
LLAMA_BIN = "/usr/local/bin/llama-server"
CONVERTER = "/content/pimini_env/llama.cpp/convert_lora_to_gguf.py"

# Strict regex targeting ONLY text-backbone unmerged 2D linear projections (205 modules on 26B-A4B):
# - Excludes vision_tower.* projections
# - Excludes 3D-packed MoE routed experts (experts.*) & router.*
# - Excludes tied lm_head and embed_tokens (tie_word_embeddings=true hard-fails GGUF LoRA export)
SAFE_TEXT_LORA_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$"
)
FORBIDDEN_FRAGMENTS = ("lm_head", "embed_tokens", "vision_tower", "experts", "router", "audio")


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def build_meta_peft_adapter(
    base_model_id: str,
    adapter_dir: pathlib.Path,
    rank: int = 32,
    lora_alpha: int = 64,
    perturb_scale: float = 1e-4,
) -> dict[str, object]:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    cfg = AutoConfig.from_pretrained(base_model_id)
    assert getattr(cfg, "tie_word_embeddings", None) is True or getattr(
        getattr(cfg, "text_config", None), "tie_word_embeddings", None
    ) is True, "Expected tie_word_embeddings=true on Gemma 4"

    # Build on meta device so we inspect true HF/PEFT names and shapes without downloading 48 GiB weights.
    with torch.device("meta"):
        base_model = AutoModelForImageTextToText.from_config(cfg)

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_rslora=False,
        use_dora=False,
        target_modules=SAFE_TEXT_LORA_REGEX,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)

    lora_tensors: dict[str, torch.Tensor] = {}
    adapted_modules: list[str] = []
    gen = torch.Generator(device="cpu").manual_seed(42)

    for name, param in peft_model.named_parameters():
        if "lora_" not in name:
            continue
        for bad in FORBIDDEN_FRAGMENTS:
            if bad in name:
                raise AssertionError(f"Forbidden module leaked into LoRA: {name}")
        # PEFT saves keys without the `.default` adapter suffix in adapter_model.safetensors.
        clean_key = name.replace(".default.weight", ".weight")
        shape = tuple(param.shape)
        if ".lora_A." in clean_key:
            tensor = torch.randn(shape, generator=gen, dtype=torch.bfloat16) * 0.01
            mod_name = clean_key.split(".lora_A.")[0].removeprefix("base_model.model.")
            adapted_modules.append(mod_name)
        else:
            # Tiny non-zero lora_B validates non-trivial numerical execution inside llama-server --lora.
            tensor = torch.randn(shape, generator=gen, dtype=torch.bfloat16) * perturb_scale
        lora_tensors[clean_key] = tensor.contiguous()

    save_file(lora_tensors, str(adapter_dir / "adapter_model.safetensors"))

    # Emit standard PEFT adapter_config.json readable by convert_lora_to_gguf.py.
    cfg_dict = lora_cfg.to_dict()
    for k, v in list(cfg_dict.items()):
        if isinstance(v, set):
            cfg_dict[k] = sorted(v)
    cfg_dict["base_model_name_or_path"] = base_model_id
    cfg_dict["peft_type"] = "LORA"
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(cfg_dict, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Summarize adapted module projection types.
    proj_counts: dict[str, int] = {}
    for m in adapted_modules:
        leaf = ".".join(m.split(".")[-2:])
        proj_counts[leaf] = proj_counts.get(leaf, 0) + 1

    return {
        "base_model_id": base_model_id,
        "rank": rank,
        "lora_alpha": lora_alpha,
        "adapted_module_count": len(adapted_modules),
        "lora_tensor_count": len(lora_tensors),
        "projection_counts": dict(sorted(proj_counts.items())),
        "sample_modules": adapted_modules[:6] + adapted_modules[-4:],
        "safetensors_mb": round((adapter_dir / "adapter_model.safetensors").stat().st_size / (1024**2), 2),
    }


def convert_to_gguf(base_model_id: str, adapter_dir: pathlib.Path, out_gguf: pathlib.Path) -> dict[str, object]:
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        CONVERTER,
        "--base-model-id", base_model_id,
        "--outfile", str(out_gguf),
        "--outtype", "f16",
        str(adapter_dir),
    ]
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.monotonic() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(
            f"convert_lora_to_gguf.py failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )
    # Inspect exported GGUF tensor names via gguf-py.
    from gguf import GGUFReader

    reader = GGUFReader(str(out_gguf))
    tensor_names = [t.name for t in reader.tensors]
    return {
        "convert_elapsed_s": elapsed,
        "gguf_path": str(out_gguf),
        "gguf_size_mb": round(out_gguf.stat().st_size / (1024**2), 2),
        "gguf_tensor_count": len(tensor_names),
        "sample_gguf_tensors": tensor_names[:8] + tensor_names[-6:],
    }


def verify_live_llama_server(base_gguf: pathlib.Path, lora_gguf: pathlib.Path, port: int = 18098) -> dict[str, object]:
    log_path = lora_gguf.parent / "llama_server_lora_smoke.log"
    cmd = [
        LLAMA_BIN,
        "-m", str(base_gguf),
        "--lora", str(lora_gguf),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "8192",
        "-np", "1",
        "-ngl", "99",
        "--jinja",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--reasoning", "auto",
        "--reasoning-budget", "128",
    ]
    log_fh = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 180.0:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace")[-3000:]
                raise RuntimeError(f"llama-server --lora exited early (rc={proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("llama-server --lora health timeout")

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/lora-adapters", timeout=10.0) as r:
            adapters = json.loads(r.read().decode())

        # Probe both plain chat and native Gemma-4 tool calling under live --lora.
        tools = [{
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a workspace file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }]
        req_chat = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "gemma4-smoke",
                "messages": [{"role": "user", "content": "What is 6 * 7? Reply with the number only."}],
                "temperature": 0.0,
                "max_tokens": 128,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_chat, timeout=120.0) as r:
            chat_resp = json.loads(r.read().decode())

        req_tool = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "gemma4-smoke",
                "messages": [
                    {"role": "system", "content": "Always call `read` to inspect workspace files."},
                    {"role": "user", "content": "Read bills/electric_bill.txt."},
                ],
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 256,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_tool, timeout=120.0) as r:
            tool_resp = json.loads(r.read().decode())

        log_text = log_path.read_text(errors="replace")
        lora_log_lines = [ln for ln in log_text.splitlines() if "lora" in ln.lower()]
        load_errors = [ln for ln in lora_log_lines if any(w in ln.lower() for w in ("error", "fail", "does not exist", "mismatch"))]

        return {
            "health_ok": True,
            "lora_adapters_endpoint": adapters,
            "lora_load_errors": load_errors,
            "lora_log_excerpt": lora_log_lines[:20],
            "chat_content": chat_resp["choices"][0]["message"].get("content"),
            "chat_pred_tps": (chat_resp.get("timings") or {}).get("predicted_per_second"),
            "tool_calls": tool_resp["choices"][0]["message"].get("tool_calls"),
            "tool_pred_tps": (tool_resp.get("timings") or {}).get("predicted_per_second"),
        }
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        log_fh.close()


def main() -> int:
    p = argparse.ArgumentParser(description="Synthetic Gemma-4-26B LoRA -> GGUF -> llama-server --lora smoke test.")
    p.add_argument("--base-model-id", default="google/gemma-4-26B-A4B-it")
    p.add_argument("--base-gguf", default="/content/models/gemma-4-26B_q4_0-it.gguf")
    p.add_argument("--work-dir", default="/content/out/gemma4_26b_lora_smoke")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    args = p.parse_args()

    work = pathlib.Path(args.work_dir)
    adapter_dir = work / "peft_adapter"
    out_gguf = work / f"smoke_gemma4_26b_r{args.rank}_f16.gguf"

    print(f"[smoke] {now_cst_iso()} Step 1: Building meta-device PEFT adapter for {args.base_model_id} (r={args.rank}, alpha={args.lora_alpha})...", flush=True)
    peft_info = build_meta_peft_adapter(args.base_model_id, adapter_dir, rank=args.rank, lora_alpha=args.lora_alpha)
    print("[smoke] PEFT info:", json.dumps(peft_info, indent=2), flush=True)

    print("[smoke] Step 2: Running convert_lora_to_gguf.py (--outtype f16)...", flush=True)
    gguf_info = convert_to_gguf(args.base_model_id, adapter_dir, out_gguf)
    print("[smoke] GGUF info:", json.dumps(gguf_info, indent=2), flush=True)

    print(f"[smoke] Step 3: Live llama-server --lora verification against {args.base_gguf}...", flush=True)
    live_info = verify_live_llama_server(pathlib.Path(args.base_gguf), out_gguf)
    print("[smoke] Live info:", json.dumps(live_info, indent=2), flush=True)

    verdict = (
        len(live_info["lora_load_errors"]) == 0
        and bool(live_info["lora_adapters_endpoint"])
        and bool(live_info["tool_calls"])
        and "42" in str(live_info["chat_content"] or "")
    )
    report = {
        "generated_at_cst": now_cst_iso(),
        "verdict": "PASS" if verdict else "FAIL",
        "safe_regex": SAFE_TEXT_LORA_REGEX,
        "peft": peft_info,
        "gguf": gguf_info,
        "live_server": live_info,
    }
    report_path = work / "lora_gguf_smoke_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[smoke] VERDICT={report['verdict']} saved to {report_path}", flush=True)
    return 0 if verdict else 1


if __name__ == "__main__":
    raise SystemExit(main())
