#!/usr/bin/env python3
"""Disk-safe single-quant download -> eval -> cleanup runner for EXP-05 on Colab."""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys
import time
from huggingface_hub import hf_hub_download


def free_gib(path: str = "/content") -> float:
    return round(shutil.disk_usage(path).free / (1024**3), 2)


def cleanup_models(keep_paths: set[str] | None = None) -> None:
    keep = keep_paths or set()
    models_dir = pathlib.Path("/content/models")
    if models_dir.is_dir():
        for item in models_dir.iterdir():
            if str(item) not in keep:
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)
    shutil.rmtree("/root/.cache/huggingface/hub", ignore_errors=True)


def main() -> int:
    p = argparse.ArgumentParser(description="Download one GGUF, run calibration/public eval, optionally clean GGUF.")
    p.add_argument("--repo-id", required=True)
    p.add_argument("--filename", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--mode", choices=["calibration", "public"], default="calibration")
    p.add_argument("--arms", default="arm2_pimini")
    p.add_argument("--benchmarks", default="ragtruth_en,ragtruth_cn,when2call,safeagents,ifeval")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--tag", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--archive", required=True)
    p.add_argument("--ctx-size", type=int, default=32768)
    p.add_argument("--reasoning", default="auto")
    p.add_argument("--reasoning-budget", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--lora", default=None)
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--clean-before", action="store_true")
    p.add_argument("--keep-after", action="store_true")
    p.add_argument("--min-free-gib", type=float, default=40.0)
    args = p.parse_args()

    if args.clean_before:
        cleanup_models()
    # Clean leftover smoke artifacts if present.
    shutil.rmtree("/content/out/gemma4_26b_lora_smoke/peft_adapter", ignore_errors=True)
    pathlib.Path("/content/out/gemma4_26b_lora_smoke/smoke_gemma4_26b_r32_f16.gguf").unlink(missing_ok=True)

    fg = free_gib()
    print(f"[tier] free before download: {fg} GiB", flush=True)
    if fg < args.min_free_gib:
        raise RuntimeError(f"Insufficient /content headroom: {fg} GiB < {args.min_free_gib} GiB")

    t0 = time.monotonic()
    gguf_path = hf_hub_download(
        repo_id=args.repo_id,
        filename=args.filename,
        local_dir="/content/models",
    )
    print(f"[tier] ready {gguf_path} in {time.monotonic() - t0:.1f}s | free={free_gib()} GiB", flush=True)

    cmd = [
        sys.executable,
        "/content/pimini_repo/remote_eval_runner.py",
        "--mode", args.mode,
        "--model-path", gguf_path,
        "--model-name", args.model_name,
        "--no-resume",
        "--ctx-size", str(args.ctx_size),
        "--reasoning", args.reasoning,
        "--reasoning-budget", str(args.reasoning_budget),
        "--max-tokens", str(args.max_tokens),
        "--tag", args.tag,
        "--out", args.out,
        "--archive", args.archive,
    ]
    if args.mode == "calibration":
        cmd.extend(["--arms", args.arms])
    else:
        cmd.extend(["--benchmarks", args.benchmarks])
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    if args.lora:
        cmd.extend(["--lora", args.lora, "--lora-scale", str(args.lora_scale)])

    res = subprocess.run(cmd, text=True)
    print(f"[tier] eval rc={res.returncode}", flush=True)
    if not args.keep_after:
        cleanup_models()
        print(f"[tier] cleaned model | free={free_gib()} GiB", flush=True)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
