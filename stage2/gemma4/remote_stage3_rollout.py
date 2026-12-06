#!/usr/bin/env python3
"""Remote Stage 3 Gemma-4 on-policy rollout orchestrator executed on Colab (pimini-a100-1)."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from datetime import datetime, timedelta, timezone

CST = timezone(timedelta(hours=8))
PIMINI_DIR = pathlib.Path("/content/pimini_repo")
LLAMA_BIN = "/usr/local/bin/llama-server"


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def wait_health_and_warmup(proc: subprocess.Popen, port: int, log_path: pathlib.Path, model_name: str) -> dict[str, object]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 240.0:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3000:] if log_path.is_file() else ""
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if str(json.loads(r.read().decode("utf-8")).get("status", "")).lower() == "ok":
                    health_s = round(time.monotonic() - t0, 2)
                    print(f"[rollout-srv] /health ok in {health_s}s", flush=True)
                    break
        except Exception:
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError("llama-server health timeout")

    tw = time.monotonic()
    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": "Reply with OK only."}],
        "max_tokens": 16,
        "temperature": 0.0,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=240.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    warmup_s = round(time.monotonic() - tw, 2)
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    print(f"[rollout-srv] warmup={warmup_s}s content={msg.get('content')!r}", flush=True)
    return {"health_s": health_s, "warmup_s": warmup_s}


def main() -> int:
    p = argparse.ArgumentParser(description="Start llama-server and run Stage 3 Gemma-4 on-policy rollouts.")
    p.add_argument("--model-path", required=True)
    p.add_argument("--server-model", default="gemma-4-26b-a4b-it-qat-q4_0")
    p.add_argument("--worlds-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--archive", required=True)
    p.add_argument("--num-rollouts", "-K", type=int, default=6)
    p.add_argument("--max-tasks", type=int, default=96)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--max-wall-clock-s", type=float, default=120.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--min-chosen-score", type=float, default=0.80)
    p.add_argument("--min-score-gap", type=float, default=0.30)
    p.add_argument("--ctx-size", type=int, default=32768)
    p.add_argument("--reasoning-budget", type=int, default=512)
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--seed", type=int, default=20260301)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "llama_server_stage3_rollout.log"

    cmd = [
        LLAMA_BIN,
        "-m", args.model_path,
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "-c", str(args.ctx_size),
        "-np", "1",
        "-ngl", "99",
        "--jinja",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--reasoning", "auto",
        "--reasoning-budget", str(args.reasoning_budget),
    ]
    print(f"[rollout] {now_cst_iso()} Starting llama-server: {' '.join(cmd)}", flush=True)
    srv_log = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)

    stop_hb = threading.Event()
    t0 = time.monotonic()

    def heartbeat() -> None:
        ckpt_file = out_dir / "checkpoint.json"
        raw_file = out_dir / "raw_rollouts.jsonl"
        while not stop_hb.wait(30.0):
            info = {}
            if ckpt_file.is_file():
                try:
                    info = json.loads(ckpt_file.read_text(encoding="utf-8"))
                except Exception:
                    info = {}
            raw_n = 0
            if raw_file.is_file():
                try:
                    with raw_file.open("rb") as fh:
                        raw_n = sum(1 for _ in fh)
                except Exception:
                    pass
            print(
                f"[rollout-hb] t={time.monotonic() - t0:.0f}s raw_lines={raw_n} "
                f"tasks={info.get('tasks_completed', 0)}/{info.get('tasks_total', args.max_tasks)}",
                flush=True,
            )

    hb = threading.Thread(target=heartbeat, daemon=True)
    rc = 0
    try:
        wait_health_and_warmup(proc, args.port, log_path, args.server_model)
        hb.start()
        env = dict(os.environ, PYTHONPATH=str(PIMINI_DIR), PYTHONUNBUFFERED="1")
        roll_cmd = [
            sys.executable, "-m", "stage3.onpolicy_rollout",
            "--worlds-dir", args.worlds_dir,
            "--out-dir", str(out_dir),
            "--family", "gemma4_26b_bf16",
            "--llm-base-url", f"http://127.0.0.1:{args.port}",
            "--server-model", args.server_model,
            "--num-rollouts", str(args.num_rollouts),
            "--protocol-mode", "pi_1_8_exact",
            "--max-turns", str(args.max_turns),
            "--max-wall-clock-s", str(args.max_wall_clock_s),
            "--max-tokens", str(args.max_tokens),
            "--sandbox-mode", "none_isolated_dir",
            "--min-chosen-score", str(args.min_chosen_score),
            "--min-score-gap", str(args.min_score_gap),
            "--max-tasks", str(args.max_tasks),
            "--seed", str(args.seed),
        ]
        if args.no_resume:
            roll_cmd.append("--no-resume")
        print(f"[rollout] Executing: {' '.join(roll_cmd)}", flush=True)
        res = subprocess.run(roll_cmd, cwd=str(PIMINI_DIR), env=env, text=True)
        rc = res.returncode
        print(f"[rollout] onpolicy_rollout rc={rc} elapsed={time.monotonic() - t0:.1f}s", flush=True)
    finally:
        stop_hb.set()
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        srv_log.close()

    # Archive manifest, mined pairs, RFT set, checkpoint, and server log (raw_rollouts.jsonl stays on VM unless small).
    keep_names = [
        "rollout_manifest.json",
        "checkpoint.json",
        "trajectory_dpo_pairs.jsonl",
        "rft_chosen_trajectories.jsonl",
        "llama_server_stage3_rollout.log",
    ]
    with tarfile.open(args.archive, "w:gz") as tf:
        for name in keep_names:
            fp = out_dir / name
            if fp.is_file():
                tf.add(fp, arcname=f"{out_dir.name}/{name}")
    print(f"[rollout] Archived {args.archive} ({pathlib.Path(args.archive).stat().st_size / 1024:.1f} KiB)", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
