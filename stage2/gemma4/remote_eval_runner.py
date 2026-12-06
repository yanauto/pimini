#!/usr/bin/env python3
"""Remote Stage 2 Gemma-4 evaluation orchestrator executed on Colab (pimini-a100-1)."""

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


def query_gpu_vram_mib() -> dict[str, int]:
    try:
        out = subprocess.check_output(
            "nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits",
            shell=True,
            text=True,
        ).strip()
        used, total = [int(x.strip()) for x in out.splitlines()[0].split(",")]
        return {"vram_used_mib": used, "vram_total_mib": total}
    except Exception:
        return {"vram_used_mib": -1, "vram_total_mib": -1}


def wait_health_and_warmup(
    proc: subprocess.Popen,
    port: int,
    log_path: pathlib.Path,
    model_name: str,
) -> dict[str, object]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 240.0:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3000:] if log_path.is_file() else ""
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if str(json.loads(r.read().decode("utf-8")).get("status", "")).lower() == "ok":
                    health_s = round(time.monotonic() - t0, 2)
                    print(f"[srv] /health ok in {health_s}s", flush=True)
                    break
        except Exception:
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError("llama-server health timeout")

    # Warmup absorbs one-time CUDA graph / PTX JIT cost before timing eval case 1.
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
    timings = data.get("timings") or {}
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    print(
        f"[srv] warmup={warmup_s}s content={msg.get('content')!r} "
        f"has_reasoning={bool(msg.get('reasoning_content'))} "
        f"pred_tps={timings.get('predicted_per_second')}",
        flush=True,
    )
    return {
        "health_s": health_s,
        "warmup_s": warmup_s,
        "warmup_content": msg.get("content"),
        "warmup_has_reasoning": bool(msg.get("reasoning_content")),
        "warmup_usage": data.get("usage") or {},
        "warmup_timings": timings,
    }


def extract_decode_telemetry(out_dir: pathlib.Path, log_path: pathlib.Path) -> dict[str, object]:
    """Compute aggregate decode speed & TTFT telemetry from raw JSONL files and server logs."""
    comp_toks = 0
    prompt_toks = 0
    wall_s = 0.0
    ttfts: list[float] = []
    for jp in sorted(out_dir.glob("*.jsonl")):
        for line in jp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            comp_toks += int(rec.get("completion_tokens_total") or rec.get("completion_tokens") or 0)
            prompt_toks += int(rec.get("prompt_tokens_total") or rec.get("prompt_tokens") or 0)
            wall_s += float(rec.get("wall_clock_s") or rec.get("wall_s") or 0.0)
            if isinstance(rec.get("ttft_s"), (int, float)) and rec["ttft_s"] > 0:
                ttfts.append(float(rec["ttft_s"]))

    # Parse llama-server per-request eval speed lines (`eval time = ... (X tokens per second)`).
    eval_tps: list[float] = []
    prompt_tps: list[float] = []
    if log_path.is_file():
        for line in log_path.read_text(errors="replace").splitlines():
            if "tokens per second" in line and "eval time" in line:
                try:
                    val = float(line.split(",")[-1].split("tokens per second")[0].strip())
                    if "prompt eval time" in line:
                        prompt_tps.append(val)
                    else:
                        eval_tps.append(val)
                except ValueError:
                    pass

    ttfts.sort()
    p50_ttft = ttfts[len(ttfts) // 2] if ttfts else 0.0
    p95_ttft = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))] if ttfts else 0.0
    return {
        "prompt_tokens_sum": prompt_toks,
        "completion_tokens_sum": comp_toks,
        "case_wall_s_sum": round(wall_s, 2),
        "ttft_p50_s": round(p50_ttft, 4),
        "ttft_p95_s": round(p95_ttft, 4),
        "server_eval_tps_mean": round(sum(eval_tps) / len(eval_tps), 2) if eval_tps else None,
        "server_eval_tps_n": len(eval_tps),
        "server_prompt_tps_mean": round(sum(prompt_tps) / len(prompt_tps), 2) if prompt_tps else None,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Run Gemma-4 calibration or public evals on llama-server.")
    p.add_argument("--mode", choices=["calibration", "public"], required=True)
    p.add_argument("--suite", choices=["v1", "hard_v2"], default="v1")
    p.add_argument("--split", choices=["calibration", "calibration_hard", "heldout_hard"], default="calibration")
    p.add_argument("--allow-heldout-eval", action="store_true")
    p.add_argument("--protocol-mode", choices=["auto", "legacy_v012", "pi_1_8_exact"], default="auto")
    p.add_argument("--model-path", required=True)
    p.add_argument("--model-name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--archive", required=True)
    p.add_argument("--arms", default="arm0_bare,arm2_pimini")
    p.add_argument("--benchmarks", default="ragtruth_en,ragtruth_cn,when2call,safeagents,ifeval")
    p.add_argument("--tag", default="eval")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--fairness-audit", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--ctx-size", type=int, default=32768)
    p.add_argument("--reasoning", choices=["auto", "on", "off"], default="auto")
    p.add_argument("--reasoning-budget", type=int, default=None)
    p.add_argument("--lora", default=None)
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-wall-clock", type=float, default=180.0)
    args = p.parse_args()

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"llama_server_{args.mode}_{args.tag}.log"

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
        "--reasoning", args.reasoning,
    ]
    if args.reasoning != "off" and args.reasoning_budget is not None:
        cmd.extend(["--reasoning-budget", str(args.reasoning_budget)])
    if args.lora:
        if abs(args.lora_scale - 1.0) > 1e-6:
            # llama-server --lora-scaled requires a single colon-separated FNAME:SCALE token.
            cmd.extend(["--lora-scaled", f"{args.lora}:{args.lora_scale:.4f}"])
        else:
            cmd.extend(["--lora", args.lora])

    print(f"[run] {now_cst_iso()} Starting llama-server: {' '.join(cmd)}", flush=True)
    srv_log = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)

    stop_hb = threading.Event()
    t_start = time.monotonic()

    def heartbeat() -> None:
        while not stop_hb.wait(25.0):
            counts: dict[str, int] = {}
            if args.mode == "calibration":
                for a in [x.strip() for x in args.arms.split(",") if x.strip()]:
                    fp = out_dir / f"{a}_{args.split}.jsonl"
                    counts[a] = sum(1 for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()) if fp.is_file() else 0
            else:
                for b in [x.strip() for x in args.benchmarks.split(",") if x.strip()]:
                    fp = out_dir / f"{b}_{args.tag}.jsonl"
                    counts[b] = sum(1 for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()) if fp.is_file() else 0
            print(f"[hb] t={time.monotonic() - t_start:.0f}s progress={counts}", flush=True)

    hb_thread = threading.Thread(target=heartbeat, daemon=True)
    rc = 0
    warmup_info: dict[str, object] = {}
    vram_after_load: dict[str, int] = {}
    vram_peak_sample: dict[str, int] = {}
    try:
        warmup_info = wait_health_and_warmup(proc, args.port, log_path, args.model_name)
        vram_after_load = query_gpu_vram_mib()
        print(f"[run] VRAM after load: {vram_after_load}", flush=True)
        hb_thread.start()

        env = dict(os.environ, PYTHONPATH=str(PIMINI_DIR), PYTHONUNBUFFERED="1")
        if args.mode == "calibration":
            run_cmd = [
                sys.executable, "-m", "eval.runner",
                "--suite", args.suite,
                "--split", args.split,
                "--protocol-mode", args.protocol_mode,
                "--arms", args.arms,
                "--sandbox-mode", "none_isolated_dir",
                "--base-url", f"http://127.0.0.1:{args.port}/v1",
                "--model", args.model_name,
                "--out", str(out_dir),
                "--max-turns", str(args.max_turns),
                "--max-wall-clock", str(args.max_wall_clock),
            ]
            if args.limit is not None:
                run_cmd.extend(["--limit", str(args.limit)])
            if args.fairness_audit:
                run_cmd.append("--fairness-audit")
            if args.no_resume:
                run_cmd.append("--no-resume")
            if args.allow_heldout_eval:
                run_cmd.append("--allow-heldout-eval")
            print(f"[run] Executing: {' '.join(run_cmd)}", flush=True)
            res = subprocess.run(run_cmd, cwd=str(PIMINI_DIR), env=env, text=True)
            rc = res.returncode
            print(f"[run] eval.runner rc={rc} elapsed={time.monotonic() - t_start:.1f}s", flush=True)
        else:
            benches = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
            for b in benches:
                tb = time.monotonic()
                run_cmd = [
                    sys.executable, "-m", "eval.public_eval",
                    "--benchmark", b,
                    "--base-url", f"http://127.0.0.1:{args.port}/v1",
                    "--model", args.model_name,
                    "--out", str(out_dir),
                    "--tag", args.tag,
                    "--shuffle-seed", str(args.shuffle_seed),
                    "--max-tokens", str(args.max_tokens),
                ]
                if args.limit is not None:
                    run_cmd.extend(["--limit", str(args.limit)])
                if args.no_resume:
                    run_cmd.append("--no-resume")
                print(f"[pub] Running {b} (limit={args.limit})...", flush=True)
                res = subprocess.run(run_cmd, cwd=str(PIMINI_DIR), env=env, text=True, capture_output=True)
                if res.returncode != 0:
                    print(f"[pub] ERROR on {b} rc={res.returncode}:\n{res.stderr[-2000:]}", flush=True)
                    rc = res.returncode
                else:
                    sfile = out_dir / f"public_summary_{b}_{args.tag}.json"
                    metrics_brief = {}
                    if sfile.is_file():
                        m = json.loads(sfile.read_text(encoding="utf-8")).get("metrics", {})
                        metrics_brief = {
                            k: m.get(k)
                            for k in ("f1", "accuracy", "prompt_strict_accuracy", "false_positive_or_refusal_rate", "parse_fail_rate", "selective_aurc")
                            if k in m
                        }
                    print(f"[pub] Done {b} in {time.monotonic() - tb:.1f}s -> {metrics_brief}", flush=True)

        vram_peak_sample = query_gpu_vram_mib()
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

    telemetry = {
        "generated_at_cst": now_cst_iso(),
        "mode": args.mode,
        "model_name": args.model_name,
        "model_path": args.model_path,
        "model_size_gib": round(pathlib.Path(args.model_path).stat().st_size / (1024**3), 3),
        "lora": args.lora,
        "lora_scale": args.lora_scale if args.lora else None,
        "server_cmd": cmd,
        "vram_after_load": vram_after_load,
        "vram_end": vram_peak_sample,
        "warmup": warmup_info,
        "runtime_elapsed_s": round(time.monotonic() - t_start, 2),
        "eval_rc": rc,
        "speed_telemetry": extract_decode_telemetry(out_dir, log_path),
    }
    (out_dir / f"telemetry_{args.mode}_{args.tag}.json").write_text(
        json.dumps(telemetry, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with tarfile.open(args.archive, "w:gz") as tf:
        tf.add(out_dir, arcname=out_dir.name)
    print(f"[run] Archived {args.archive} | telemetry={json.dumps(telemetry['speed_telemetry'])}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
