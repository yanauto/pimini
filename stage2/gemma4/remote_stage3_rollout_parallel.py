#!/usr/bin/env python3
"""Parallel (-np 6) Stage 3 Gemma-4 on-policy rollout orchestrator for A100-80GB.

Runs 6 concurrent workers of the untouched `stage3.onpolicy_rollout` against a single
batched `llama-server -np 6 -c 98304` (16,384 ctx/slot, ~21 GiB VRAM), preserves any
existing fsynced rollouts in `--out-dir/raw_rollouts.jsonl`, merges shard rollouts, and
writes canonical `trajectory_dpo_pairs.jsonl`, `rft_chosen_trajectories.jsonl`, and
`rollout_manifest.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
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
                    print(f"[par-srv] /health ok in {health_s}s", flush=True)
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
    print(f"[par-srv] warmup={warmup_s}s content={msg.get('content')!r}", flush=True)
    return {"health_s": health_s, "warmup_s": warmup_s}


def load_valid_jsonl(path: pathlib.Path) -> list[dict]:
    out: list[dict] = []
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="Run 6-way parallel Stage 3 Gemma-4 on-policy rollouts on A100.")
    p.add_argument("--model-path", required=True)
    p.add_argument("--server-model", default="gemma-4-26b-a4b-it-qat-q4_0")
    p.add_argument("--worlds-dir", type=pathlib.Path, required=True)
    p.add_argument("--out-dir", type=pathlib.Path, required=True)
    p.add_argument("--archive", type=pathlib.Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--num-rollouts", "-K", type=int, default=6)
    p.add_argument("--max-tasks", type=int, default=144)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--max-wall-clock-s", type=float, default=120.0)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--min-chosen-score", type=float, default=0.80)
    p.add_argument("--min-score-gap", type=float, default=0.30)
    p.add_argument("--ctx-per-slot", type=int, default=16384)
    p.add_argument("--reasoning-budget", type=int, default=512)
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--seed", type=int, default=20260301)
    args = p.parse_args()

    sys.path.insert(0, str(PIMINI_DIR))
    from stage3.onpolicy_rollout import (
        FAMILY_DEFAULTS,
        build_temperature_schedule,
        mine_trajectory_pairs,
        sha256_file,
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_main = out_dir / "raw_rollouts.jsonl"
    shards_root = out_dir / "_shards"

    # Preserve every valid rollout already recorded in raw_main OR previous shard runs.
    existing_by_key: dict[tuple[str, int], dict] = {}
    for rec in load_valid_jsonl(raw_main):
        existing_by_key[(str(rec.get("task_id")), int(rec.get("rollout_idx", -1)))] = rec
    if shards_root.is_dir():
        for sf in sorted(shards_root.glob("out_*/raw_rollouts.jsonl")):
            for rec in load_valid_jsonl(sf):
                existing_by_key[(str(rec.get("task_id")), int(rec.get("rollout_idx", -1)))] = rec

    all_tasks = load_valid_jsonl(args.worlds_dir / "stage3_train_tasks.jsonl")[: args.max_tasks]
    completed_tasks = {
        tid
        for tid in {str(t["task_id"]) for t in all_tasks}
        if all((tid, k) in existing_by_key for k in range(args.num_rollouts))
    }
    remaining = [t for t in all_tasks if str(t["task_id"]) not in completed_tasks]
    print(
        f"[par] {now_cst_iso()} total_target_tasks={len(all_tasks)} already_complete={len(completed_tasks)} "
        f"remaining={len(remaining)} existing_rollouts={len(existing_by_key)}",
        flush=True,
    )

    # Prepare clean shard dirs for remaining tasks.
    shutil.rmtree(shards_root, ignore_errors=True)
    shards_root.mkdir(parents=True, exist_ok=True)
    n_workers = max(1, min(args.workers, max(1, len(remaining))))
    buckets: list[list[dict]] = [[] for _ in range(n_workers)]
    for idx, t in enumerate(remaining):
        buckets[idx % n_workers].append(t)

    shard_specs: list[tuple[pathlib.Path, pathlib.Path, int]] = []
    for wi, b_tasks in enumerate(buckets):
        if not b_tasks:
            continue
        w_dir = shards_root / f"worlds_{wi}"
        o_dir = shards_root / f"out_{wi}"
        w_dir.mkdir(parents=True, exist_ok=True)
        o_dir.mkdir(parents=True, exist_ok=True)
        os.symlink(args.worlds_dir / "worlds", w_dir / "worlds")
        (w_dir / "stage3_train_tasks.jsonl").write_text(
            "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in b_tasks),
            encoding="utf-8",
        )
        # Copy any partial rollouts for tasks in this shard so --resume skips them.
        b_tids = {str(t["task_id"]) for t in b_tasks}
        partial = [rec for (tid, _), rec in existing_by_key.items() if tid in b_tids]
        if partial:
            (o_dir / "raw_rollouts.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in partial),
                encoding="utf-8",
            )
        shard_specs.append((w_dir, o_dir, wi))

    t0 = time.monotonic()
    rc = 0
    log_path = out_dir / "llama_server_stage3_parallel.log"
    if shard_specs:
        total_ctx = args.ctx_per_slot * len(shard_specs)
        cmd = [
            LLAMA_BIN,
            "-m", args.model_path,
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "-c", str(total_ctx),
            "-np", str(len(shard_specs)),
            "-ngl", "99",
            "--jinja",
            "-fa", "on",
            "-ctk", "q8_0",
            "-ctv", "q8_0",
            "--reasoning", "auto",
            "--reasoning-budget", str(args.reasoning_budget),
        ]
        print(f"[par] Starting llama-server (-np {len(shard_specs)}, -c {total_ctx}): {' '.join(cmd)}", flush=True)
        srv_log = log_path.open("wb")
        srv_proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)

        stop_hb = threading.Event()
        worker_procs: list[tuple[int, subprocess.Popen, pathlib.Path]] = []

        def heartbeat() -> None:
            while not stop_hb.wait(30.0):
                shard_lines = 0
                alive = sum(1 for _, wp, _ in worker_procs if wp.poll() is None)
                for _, o_dir, _ in shard_specs:
                    rf = o_dir / "raw_rollouts.jsonl"
                    if rf.is_file():
                        with rf.open("rb") as fh:
                            shard_lines += sum(1 for _ in fh)
                total_r = len(completed_tasks) * args.num_rollouts + shard_lines
                target_r = len(all_tasks) * args.num_rollouts
                rate = shard_lines / max(1.0, time.monotonic() - t0)
                eta_m = (target_r - total_r) / max(1e-6, rate) / 60.0 if rate > 0 else -1.0
                print(
                    f"[par-hb] t={time.monotonic()-t0:.0f}s alive={alive}/{len(shard_specs)} "
                    f"rollouts={total_r}/{target_r} ({total_r/max(1,target_r)*100:.1f}%) "
                    f"rate={rate*60:.1f}/min eta={eta_m:.1f}m",
                    flush=True,
                )

        hb = threading.Thread(target=heartbeat, daemon=True)
        try:
            wait_health_and_warmup(srv_proc, args.port, log_path, args.server_model)
            env = dict(os.environ, PYTHONPATH=str(PIMINI_DIR), PYTHONUNBUFFERED="1")
            for w_dir, o_dir, wi in shard_specs:
                wlog = o_dir / f"worker_{wi}.log"
                wcmd = [
                    sys.executable, "-m", "stage3.onpolicy_rollout",
                    "--worlds-dir", str(w_dir),
                    "--out-dir", str(o_dir),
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
                    "--seed", str(args.seed + wi * 10000),
                ]
                fh = wlog.open("wb")
                wp = subprocess.Popen(wcmd, cwd=str(PIMINI_DIR), env=env, stdout=fh, stderr=subprocess.STDOUT)
                worker_procs.append((wi, wp, wlog))
            hb.start()
            for wi, wp, wlog in worker_procs:
                wrc = wp.wait()
                print(f"[par] worker {wi} finished rc={wrc}", flush=True)
                if wrc != 0:
                    rc = wrc
                    print(f"[par] worker {wi} log tail:\n{wlog.read_text(errors='replace')[-1500:]}", flush=True)
        finally:
            stop_hb.set()
            for _, wp, _ in worker_procs:
                if wp.poll() is None:
                    wp.terminate()
            try:
                os.killpg(srv_proc.pid, signal.SIGTERM)
                srv_proc.wait(timeout=8)
            except Exception:
                try:
                    os.killpg(srv_proc.pid, signal.SIGKILL)
                except Exception:
                    pass
            srv_log.close()

        # Merge all shard rollouts cleanly back into existing_by_key.
        for _, o_dir, _ in shard_specs:
            for rec in load_valid_jsonl(o_dir / "raw_rollouts.jsonl"):
                existing_by_key[(str(rec.get("task_id")), int(rec.get("rollout_idx", -1)))] = rec

    merged = [existing_by_key[k] for k in sorted(existing_by_key)]
    raw_main.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged), encoding="utf-8")

    dpo_pairs, rft_chosen, mining_stats = mine_trajectory_pairs(
        merged,
        min_chosen_score=args.min_chosen_score,
        min_score_gap=args.min_score_gap,
    )
    dpo_path = out_dir / "trajectory_dpo_pairs.jsonl"
    rft_path = out_dir / "rft_chosen_trajectories.jsonl"
    dpo_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in dpo_pairs), encoding="utf-8")
    rft_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rft_chosen), encoding="utf-8")

    manifest = {
        "schema": "pimini_stage3_onpolicy_rollouts_v1",
        "generated_at_cst": now_cst_iso(),
        "license": "Apache-2.0",
        "source": "pimini_stage3_onpolicy",
        "split": "train",
        "model_family": "gemma4_26b_bf16",
        "base_model_id": FAMILY_DEFAULTS["gemma4_26b_bf16"]["base_model_id"],
        "server_model": args.server_model,
        "protocol_mode": "pi_1_8_exact",
        "num_rollouts_per_task": args.num_rollouts,
        "temperature_schedule": build_temperature_schedule(args.num_rollouts),
        "min_chosen_score": args.min_chosen_score,
        "min_score_gap": args.min_score_gap,
        "parallel_workers": n_workers,
        "mining_stats": mining_stats,
        "artifacts": {
            "raw_rollouts_jsonl": raw_main.name,
            "raw_rollouts_sha256": sha256_file(raw_main),
            "trajectory_dpo_pairs_jsonl": dpo_path.name,
            "trajectory_dpo_pairs_sha256": sha256_file(dpo_path),
            "rft_chosen_trajectories_jsonl": rft_path.name,
            "rft_chosen_trajectories_sha256": sha256_file(rft_path),
        },
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "rollout_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.rmtree(shards_root, ignore_errors=True)

    keep_names = [
        "rollout_manifest.json",
        "trajectory_dpo_pairs.jsonl",
        "rft_chosen_trajectories.jsonl",
        "llama_server_stage3_parallel.log",
    ]
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, "w:gz") as tf:
        for name in keep_names:
            fp = out_dir / name
            if fp.is_file():
                tf.add(fp, arcname=f"{out_dir.name}/{name}")
    print("[par] DONE:", json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
