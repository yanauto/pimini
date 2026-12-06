#!/usr/bin/env python3
"""EXP-06 Qwen4-35B-A3B multi-quant cliff runner on Colab GPU (unsloth/Qwen4-35B-A3B-GGUF).

Exploits verified PLE shard deduplication across UD-IQ2_S, UD-IQ3_S, UD-IQ4_XS, and UD-Q4_K_M:
all four tiers share the exact 10.73 GiB (11,520,258,240 B) 00002-of-00002.gguf PLE shard
(SHA-256 prefix 419b93856e79a6f2). Downloading PLE once, symlinking per quant folder, and
pruning the prior trunk before fetching the next keeps peak disk strictly <35 GiB (<236 GB limit).
"""

from __future__ import annotations

import argparse
import hashlib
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
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Sequence

CST = timezone(timedelta(hours=8))
GIB = float(1024**3)
COLAB_MAX_DISK_GB = 236.0
PIMINI_REMOTE_REPO = pathlib.Path("/content/pimini_repo")
DEFAULT_LLAMA_BIN = "/usr/local/bin/llama-server"

QWEN4_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
SHARED_PLE_FILENAME = "shared_ple_00002-of-00002.gguf"
SHARED_PLE_SOURCE_SUBPATH = "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf"
SHARED_PLE_BYTES = 11_520_258_240
SHARED_PLE_SHA256_PREFIX = "419b93856e79a6f2"

FORBIDDEN_EVAL_BENCHMARKS: frozenset[str] = frozenset({"wikitext-2", "wikitext2", "bianbench", "bi'anbench"})
DEFAULT_PUBLIC_BENCHMARKS: tuple[str, ...] = ("ragtruth_en", "ragtruth_cn", "when2call", "safeagents", "ifeval")


@dataclass(frozen=True)
class QuantTierSpec:
    name: str
    trunk_repo_path: str
    trunk_bytes: int
    trunk_sha256_prefix: str
    ple_link_name: str
    target_hw: str


QWEN4_QUANT_TIERS: dict[str, QuantTierSpec] = {
    "UD-IQ2_S": QuantTierSpec(
        name="UD-IQ2_S",
        trunk_repo_path="UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf",
        trunk_bytes=14_020_075_616,
        trunk_sha256_prefix="532ceb5d5b32f90d",
        ple_link_name="Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf",
        target_hw="16 GB VRAM / tight 32 GB Mac",
    ),
    "UD-IQ3_S": QuantTierSpec(
        name="UD-IQ3_S",
        trunk_repo_path="UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        trunk_bytes=18_288_935_008,
        trunk_sha256_prefix="63ad2e3c3a7c34cc",
        ple_link_name="Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf",
        target_hw="32 GB Mac coexistence sweet spot",
    ),
    "UD-IQ4_XS": QuantTierSpec(
        name="UD-IQ4_XS",
        trunk_repo_path="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        trunk_bytes=20_516_282_464,
        trunk_sha256_prefix="513d029c8c267ee0",
        ple_link_name="Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        target_hw="24 GB VRAM / dedicated 32 GB Mac",
    ),
    "UD-Q4_K_M": QuantTierSpec(
        name="UD-Q4_K_M",
        trunk_repo_path="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        trunk_bytes=23_664_328_800,
        trunk_sha256_prefix="e726deb276e49404",
        ple_link_name="Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        target_hw="Reference ceiling (48-96 GB VRAM / 64 GB Mac)",
    ),
}

DEFAULT_TIER_ORDER: tuple[str, ...] = ("UD-IQ3_S", "UD-IQ2_S", "UD-IQ4_XS", "UD-Q4_K_M")


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def compute_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256_prefix(path: pathlib.Path, expected_prefix: str) -> str:
    digest = compute_sha256(path)
    if expected_prefix and not digest.startswith(expected_prefix.lower()):
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: got {digest[:16]}, expected prefix {expected_prefix}"
        )
    return digest


def validate_benchmarks_list(benchmarks: Sequence[str]) -> list[str]:
    clean: list[str] = []
    for b in benchmarks:
        norm = b.strip()
        if not norm:
            continue
        if norm.lower() in FORBIDDEN_EVAL_BENCHMARKS:
            raise ValueError(
                f"Benchmark '{norm}' is blocked by NO_GO-Q6/NO_GO-D1 (Qwen4 PLE memorizes wikitext-2; Bi'anBench unreleased)."
            )
        clean.append(norm)
    return clean


def plan_quant_matrix_disk_budget(
    tiers: Sequence[str] = DEFAULT_TIER_ORDER,
    *,
    keep_previous_trunk: bool = False,
    overhead_gib: float = 1.5,
    max_vm_disk_gb: float = COLAB_MAX_DISK_GB,
) -> dict[str, Any]:
    """Compute exact download volume, PLE dedup savings, and peak disk footprint."""
    specs = [QWEN4_QUANT_TIERS[t] for t in tiers]
    if not specs:
        raise ValueError("At least one quant tier is required.")

    ple_gib = SHARED_PLE_BYTES / GIB
    trunk_gibs = [s.trunk_bytes / GIB for s in specs]
    naive_total_gib = sum(trunk_gibs) + len(specs) * ple_gib
    dedup_download_gib = sum(trunk_gibs) + ple_gib
    ple_saved_gib = max(0, len(specs) - 1) * ple_gib

    if keep_previous_trunk:
        peak_models_gib = dedup_download_gib
    else:
        peak_models_gib = max(trunk_gibs) + ple_gib

    peak_total_gib = peak_models_gib + overhead_gib
    return {
        "tiers": [s.name for s in specs],
        "keep_previous_trunk": keep_previous_trunk,
        "shared_ple_gib": round(ple_gib, 3),
        "ple_dedup_savings_gib": round(ple_saved_gib, 3),
        "naive_download_gib": round(naive_total_gib, 3),
        "dedup_download_gib": round(dedup_download_gib, 3),
        "peak_models_gib": round(peak_models_gib, 3),
        "peak_total_gib": round(peak_total_gib, 3),
        "within_35gib_peak_target": peak_total_gib < 35.0,
        "within_colab_236gb_limit": peak_total_gib < max_vm_disk_gb,
    }


def _default_hf_download(repo_id: str, repo_path: str, dest_path: pathlib.Path) -> pathlib.Path:
    """Download a single file directly to dest_path without leaving duplicate HF cache blobs."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_cache = dest_path.parent / ".hf_dl_tmp"
    tmp_cache.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download

        downloaded = pathlib.Path(
            hf_hub_download(
                repo_id=repo_id,
                filename=repo_path,
                cache_dir=str(tmp_cache),
            )
        )
        real_src = downloaded.resolve()
        if dest_path.exists() or dest_path.is_symlink():
            dest_path.unlink()
        shutil.move(str(real_src), str(dest_path))
        return dest_path
    finally:
        # Remove cache dir immediately so Colab /content never holds 2x copies of 22 GiB shards.
        shutil.rmtree(tmp_cache, ignore_errors=True)


def ensure_shared_ple_shard(
    models_dir: pathlib.Path,
    *,
    download_fn: Callable[[str, str, pathlib.Path], pathlib.Path] = _default_hf_download,
    expected_sha256_prefix: str = SHARED_PLE_SHA256_PREFIX,
) -> pathlib.Path:
    """Download the shared 10.73 GiB PLE shard once and verify its SHA-256 prefix."""
    models_dir.mkdir(parents=True, exist_ok=True)
    shared_ple = models_dir / SHARED_PLE_FILENAME
    if not shared_ple.is_file():
        print(f"[ple] Downloading shared PLE shard once -> {shared_ple}", flush=True)
        download_fn(QWEN4_GGUF_REPO, SHARED_PLE_SOURCE_SUBPATH, shared_ple)
    digest = verify_sha256_prefix(shared_ple, expected_sha256_prefix)
    print(
        f"[ple] Verified shared PLE shard ({shared_ple.stat().st_size / GIB:.3f} GiB, sha256={digest[:16]})",
        flush=True,
    )
    return shared_ple


def cleanup_quant_trunk(tier_name: str, models_dir: pathlib.Path) -> int:
    """Delete a tier's trunk shard and PLE symlink (never touching shared_ple_00002-of-00002.gguf)."""
    spec = QWEN4_QUANT_TIERS[tier_name]
    tier_dir = models_dir / spec.name
    freed = 0
    trunk_path = tier_dir / pathlib.Path(spec.trunk_repo_path).name
    ple_link = tier_dir / spec.ple_link_name
    if trunk_path.is_file():
        freed += trunk_path.stat().st_size
        trunk_path.unlink()
    if ple_link.is_symlink() or ple_link.exists():
        ple_link.unlink()
    return freed


def prepare_quant_with_ple_dedup(
    tier_name: str,
    models_dir: pathlib.Path,
    *,
    previous_tier: str | None = None,
    keep_previous_trunk: bool = False,
    download_fn: Callable[[str, str, pathlib.Path], pathlib.Path] = _default_hf_download,
    verify_trunk_sha: bool = True,
    expected_ple_sha_prefix: str = SHARED_PLE_SHA256_PREFIX,
    min_free_gib: float = 10.0,
) -> dict[str, Any]:
    """Prepare one Qwen4 quant folder with shared PLE symlink and rolling trunk cleanup."""
    if tier_name not in QWEN4_QUANT_TIERS:
        raise ValueError(f"Unknown Qwen4 quant tier '{tier_name}'. Valid: {sorted(QWEN4_QUANT_TIERS)}")

    freed_bytes = 0
    if previous_tier and previous_tier != tier_name and not keep_previous_trunk:
        freed_bytes = cleanup_quant_trunk(previous_tier, models_dir)
        print(f"[disk] Pruned previous trunk {previous_tier}: freed {freed_bytes / GIB:.2f} GiB", flush=True)

    shared_ple = ensure_shared_ple_shard(
        models_dir,
        download_fn=download_fn,
        expected_sha256_prefix=expected_ple_sha_prefix,
    )

    spec = QWEN4_QUANT_TIERS[tier_name]
    tier_dir = models_dir / spec.name
    tier_dir.mkdir(parents=True, exist_ok=True)
    trunk_path = tier_dir / pathlib.Path(spec.trunk_repo_path).name

    if not trunk_path.is_file():
        usage = shutil.disk_usage(models_dir)
        free_gib = usage.free / GIB
        need_gib = (spec.trunk_bytes / GIB) + min_free_gib
        if free_gib < need_gib:
            raise RuntimeError(
                f"Insufficient disk on {models_dir} for {tier_name}: free={free_gib:.2f} GiB < required={need_gib:.2f} GiB"
            )
        print(f"[dl] Fetching {tier_name} trunk ({spec.trunk_bytes / GIB:.2f} GiB) -> {trunk_path}", flush=True)
        download_fn(QWEN4_GGUF_REPO, spec.trunk_repo_path, trunk_path)

    trunk_sha = verify_sha256_prefix(trunk_path, spec.trunk_sha256_prefix if verify_trunk_sha else "")

    ple_link = tier_dir / spec.ple_link_name
    if ple_link.is_symlink() or ple_link.exists():
        ple_link.unlink()
    # Relative symlink ensures llama-server resolves the 00002-of-00002 PLE sibling automatically.
    rel_target = os.path.relpath(shared_ple, tier_dir)
    ple_link.symlink_to(rel_target)

    usage_after = shutil.disk_usage(models_dir)
    return {
        "tier": tier_name,
        "trunk_path": str(trunk_path),
        "trunk_sha256_prefix": trunk_sha[:16],
        "trunk_size_gib": round(trunk_path.stat().st_size / GIB, 3),
        "ple_symlink_path": str(ple_link),
        "ple_target_path": str(shared_ple),
        "ple_size_gib": round(shared_ple.stat().st_size / GIB, 3),
        "freed_previous_gib": round(freed_bytes / GIB, 3),
        "disk_free_gib": round(usage_after.free / GIB, 2),
        "disk_used_gib": round(usage_after.used / GIB, 2),
    }


def build_qwen4_llama_server_argv(
    model_path: pathlib.Path | str,
    *,
    port: int = 18090,
    ctx_size: int = 32768,
    reasoning_budget: int = 512,
    lora_path: pathlib.Path | str | None = None,
    lora_scale: float = 1.0,
    llama_bin: str = DEFAULT_LLAMA_BIN,
) -> list[str]:
    """Construct locked Qwen4 llama-server flags (--lazy-mode on, NO --sleep-idle-seconds)."""
    cmd = [
        llama_bin,
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--jinja",
        "--lazy-mode", "on",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "-c", str(ctx_size),
        "-np", "1",
        "-ngl", "99",
        "--reasoning", "auto",
        "--reasoning-budget", str(reasoning_budget),
    ]
    if lora_path is not None:
        if abs(lora_scale - 1.0) > 1e-6:
            # llama-server expects --lora-scaled FNAME:SCALE as a single colon-separated token.
            cmd.extend(["--lora-scaled", f"{lora_path}:{lora_scale:.4f}"])
        else:
            cmd.extend(["--lora", str(lora_path)])
    return cmd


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


def query_host_ram_mib(pid: int | None = None) -> dict[str, int]:
    info: dict[str, int] = {"host_ram_total_mib": -1, "host_ram_avail_mib": -1, "server_rss_mib": -1}
    meminfo = pathlib.Path("/proc/meminfo")
    if meminfo.is_file():
        kv: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                kv[parts[0].rstrip(":")] = int(parts[1])
        if "MemTotal" in kv:
            info["host_ram_total_mib"] = kv["MemTotal"] // 1024
        if "MemAvailable" in kv:
            info["host_ram_avail_mib"] = kv["MemAvailable"] // 1024
    if pid is not None:
        status_p = pathlib.Path(f"/proc/{pid}/status")
        if status_p.is_file():
            for line in status_p.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        info["server_rss_mib"] = int(parts[1]) // 1024
                    break
    return info


def wait_health_and_1tok_warmup(
    proc: subprocess.Popen[Any],
    port: int,
    log_path: pathlib.Path,
    model_name: str,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Wait for llama-server /health ok, then fire a 1-token warmup ping to stabilize CUDA graphs."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-3000:] if log_path.is_file() else ""
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if str(json.loads(r.read().decode("utf-8")).get("status", "")).lower() == "ok":
                    health_s = round(time.monotonic() - t0, 2)
                    break
        except Exception:
            pass
        time.sleep(0.5)
    else:
        raise TimeoutError(f"llama-server health timeout ({timeout_s}s)")

    tw = time.monotonic()
    payload = json.dumps({
        "model": model_name,
        "messages": [{"role": "user", "content": "OK"}],
        "max_tokens": 1,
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
    return {
        "health_s": health_s,
        "warmup_s": warmup_s,
        "warmup_prompt_tps": timings.get("prompt_per_second"),
        "warmup_decode_tps": timings.get("predicted_per_second"),
    }


def extract_speed_telemetry(out_dir: pathlib.Path, log_path: pathlib.Path) -> dict[str, Any]:
    """Parse prefill/decode tok/s and TTFT p50/p95 from eval JSONLs and llama-server log."""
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

    prefill_tps: list[float] = []
    decode_tps: list[float] = []
    if log_path.is_file():
        for line in log_path.read_text(errors="replace").splitlines():
            if "tokens per second" in line and "eval time" in line:
                try:
                    val = float(line.split(",")[-1].split("tokens per second")[0].strip())
                    if "prompt eval time" in line:
                        prefill_tps.append(val)
                    else:
                        decode_tps.append(val)
                except ValueError:
                    pass

    ttfts.sort()
    p50 = ttfts[len(ttfts) // 2] if ttfts else 0.0
    p95 = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))] if ttfts else 0.0
    return {
        "prompt_tokens_sum": prompt_toks,
        "completion_tokens_sum": comp_toks,
        "case_wall_s_sum": round(wall_s, 2),
        "ttft_p50_s": round(p50, 4),
        "ttft_p95_s": round(p95, 4),
        "prefill_tps_mean": round(sum(prefill_tps) / len(prefill_tps), 2) if prefill_tps else None,
        "decode_tps_mean": round(sum(decode_tps) / len(decode_tps), 2) if decode_tps else None,
        "server_eval_samples": len(decode_tps),
    }


def evaluate_exp06_skip_gate(anchor_arm_summary: dict[str, Any]) -> dict[str, Any]:
    """Evaluate pre-registered EXP-06 conditional skip-training gate on Q0 UD-IQ3_S."""
    metrics = anchor_arm_summary.get("metrics") if isinstance(anchor_arm_summary.get("metrics"), dict) else anchor_arm_summary
    overall = float((metrics.get("overall_pass_rate") or {}).get("mean", 0.0))
    abs_halluc = float(metrics.get("unanswerable_hallucination_rate", 1.0))
    should_skip = (overall > 0.92) and (abs_halluc < 0.03)
    return {
        "q0_iq3s_overall_pass_rate": round(overall, 4),
        "q0_iq3s_hallucination_rate": round(abs_halluc, 4),
        "threshold_overall_gt": 0.92,
        "threshold_hallucination_lt": 0.03,
        "conditional_skip_training_triggered": should_skip,
    }


def archive_tier_outputs(tier_out_dir: pathlib.Path, archive_path: pathlib.Path) -> pathlib.Path:
    """Atomically tar.gz all raw JSONLs, summaries, and telemetry for immediate colab-alt pull."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_arc = archive_path.with_suffix(".tmp.tar.gz")
    with tarfile.open(tmp_arc, "w:gz") as tf:
        for p in sorted(tier_out_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(tier_out_dir).as_posix())
    os.replace(tmp_arc, archive_path)
    return archive_path


def run_single_tier(
    *,
    tier_name: str,
    prepared: dict[str, Any],
    tier_out_dir: pathlib.Path,
    archive_path: pathlib.Path,
    arms: list[str],
    public_benchmarks: list[str],
    public_limit: int,
    shuffle_seed: int,
    pimini_repo: pathlib.Path,
    port: int,
    ctx_size: int,
    reasoning_budget: int,
    lora_path: pathlib.Path | None,
    lora_scale: float,
    llama_bin: str,
    fairness_limit: int = 12,
    max_turns: int = 12,
    max_wall_clock: float = 180.0,
    pull_hook_cmd: str | None = None,
) -> dict[str, Any]:
    """Run Fairness Pre-Audit -> Calibration (60 cases) -> Public Benchmarks -> Atomic Archive."""
    tier_out_dir.mkdir(parents=True, exist_ok=True)
    model_name = f"qwen4-35b-a3b-{tier_name.lower()}" + ("-lora" if lora_path else "")
    log_path = tier_out_dir / f"llama_server_{tier_name}.log"
    cmd = build_qwen4_llama_server_argv(
        prepared["trunk_path"],
        port=port,
        ctx_size=ctx_size,
        reasoning_budget=reasoning_budget,
        lora_path=lora_path,
        lora_scale=lora_scale,
        llama_bin=llama_bin,
    )
    print(f"[tier:{tier_name}] {now_cst_iso()} Launching llama-server: {' '.join(cmd)}", flush=True)
    srv_log = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)

    stop_hb = threading.Event()
    t0 = time.monotonic()

    def _hb() -> None:
        while not stop_hb.wait(30.0):
            counts = {
                a: (
                    sum(1 for ln in (tier_out_dir / f"{a}_calibration.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
                    if (tier_out_dir / f"{a}_calibration.jsonl").is_file()
                    else 0
                )
                for a in arms
            }
            print(f"[hb:{tier_name}] t={time.monotonic() - t0:.0f}s cal={counts}", flush=True)

    hb = threading.Thread(target=_hb, daemon=True)
    env = dict(os.environ, PYTHONPATH=str(pimini_repo), PYTHONUNBUFFERED="1")
    fairness_ok = False
    cal_rc = -1
    public_rcs: dict[str, int] = {}
    warmup_info: dict[str, Any] = {}
    vram_load: dict[str, int] = {}
    ram_load: dict[str, int] = {}
    vram_peak: dict[str, int] = {}

    try:
        warmup_info = wait_health_and_1tok_warmup(proc, port, log_path, model_name)
        vram_load = query_gpu_vram_mib()
        ram_load = query_host_ram_mib(proc.pid)
        print(f"[tier:{tier_name}] warmup={warmup_info} vram={vram_load} ram={ram_load}", flush=True)
        hb.start()

        # 1. Mandatory Fairness Pre-Audit FIRST (--limit 12 --fairness-audit).
        fairness_dir = tier_out_dir / "fairness_audit"
        fair_cmd = [
            sys.executable, "-m", "eval.runner",
            "--split", "calibration",
            "--arms", ",".join(arms),
            "--sandbox-mode", "none_isolated_dir",
            "--base-url", f"http://127.0.0.1:{port}/v1",
            "--model", model_name,
            "--out", str(fairness_dir),
            "--limit", str(fairness_limit),
            "--max-turns", str(max_turns),
            "--max-wall-clock", str(max_wall_clock),
            "--fairness-audit",
        ]
        print(f"[tier:{tier_name}] Step 1/3 Fairness Pre-Audit (n={fairness_limit})...", flush=True)
        fair_res = subprocess.run(fair_cmd, cwd=str(pimini_repo), env=env, text=True)
        fairness_ok = fair_res.returncode == 0
        if not fairness_ok:
            print(f"[tier:{tier_name}] FAIRNESS_AUDIT_FAIL (rc={fair_res.returncode}) — aborting tier!", flush=True)
        else:
            # 2. Full PiMini-Bench v1 calibration (60 cases).
            cal_cmd = [
                sys.executable, "-m", "eval.runner",
                "--split", "calibration",
                "--arms", ",".join(arms),
                "--sandbox-mode", "none_isolated_dir",
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--model", model_name,
                "--out", str(tier_out_dir),
                "--max-turns", str(max_turns),
                "--max-wall-clock", str(max_wall_clock),
            ]
            print(f"[tier:{tier_name}] Step 2/3 Calibration (60 cases, arms={arms})...", flush=True)
            cal_res = subprocess.run(cal_cmd, cwd=str(pimini_repo), env=env, text=True)
            cal_rc = cal_res.returncode

            # 3. Public benchmarks (n=100, --shuffle-seed 42).
            pub_dir = tier_out_dir / "public"
            for bench in public_benchmarks:
                pub_cmd = [
                    sys.executable, "-m", "eval.public_eval",
                    "--benchmark", bench,
                    "--base-url", f"http://127.0.0.1:{port}/v1",
                    "--model", model_name,
                    "--out", str(pub_dir),
                    "--tag", tier_name.lower() + ("_lora" if lora_path else "_base"),
                    "--limit", str(public_limit),
                    "--shuffle-seed", str(shuffle_seed),
                    "--max-tokens", "1024",
                ]
                print(f"[tier:{tier_name}] Step 3/3 Public eval {bench} (n={public_limit})...", flush=True)
                p_res = subprocess.run(pub_cmd, cwd=str(pimini_repo), env=env, text=True)
                public_rcs[bench] = p_res.returncode

        vram_peak = query_gpu_vram_mib()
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

    speed = extract_speed_telemetry(tier_out_dir, log_path)
    log_text = log_path.read_text(errors="replace") if log_path.is_file() else ""
    lora_load_errors = [
        ln for ln in log_text.splitlines()
        if "lora" in ln.lower() and any(w in ln.lower() for w in ("error", "fail", "does not exist", "mismatch"))
    ]

    report = {
        "generated_at_cst": now_cst_iso(),
        "tier": tier_name,
        "model_name": model_name,
        "arms": arms,
        "lora_path": str(lora_path) if lora_path else None,
        "lora_load_errors": lora_load_errors,
        "prepared": prepared,
        "fairness_audit_pass": fairness_ok,
        "calibration_rc": cal_rc,
        "public_rcs": public_rcs,
        "warmup": warmup_info,
        "vram_after_load": vram_load,
        "vram_peak_sample": vram_peak,
        "host_ram": ram_load,
        "speed_telemetry": speed,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    (tier_out_dir / f"tier_report_{tier_name}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    archive_tier_outputs(tier_out_dir, archive_path)
    print(f"[tier:{tier_name}] Archived atomically -> {archive_path}", flush=True)
    print(
        f"[pull-hint] ~/.local/bin/colab-alt download -s <SESSION> {archive_path} runs/exp06/{archive_path.name}",
        flush=True,
    )
    if pull_hook_cmd:
        subprocess.run(
            pull_hook_cmd.format(tier=tier_name, archive=str(archive_path), out_dir=str(tier_out_dir)),
            shell=True,
            check=False,
        )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run EXP-06 Qwen4-35B-A3B 4-tier quant cliff matrix on Colab.")
    p.add_argument(
        "--tiers",
        default=",".join(DEFAULT_TIER_ORDER),
        help="Comma-separated quant tiers (subset of UD-IQ2_S,UD-IQ3_S,UD-IQ4_XS,UD-Q4_K_M).",
    )
    p.add_argument("--anchor-quant", default="UD-IQ3_S", choices=sorted(QWEN4_QUANT_TIERS))
    p.add_argument("--models-dir", default="/content/models/qwen4_gguf")
    p.add_argument("--out-dir", default="/content/out/exp06_quant_matrix")
    p.add_argument("--pimini-repo", default=str(PIMINI_REMOTE_REPO))
    p.add_argument("--llama-bin", default=DEFAULT_LLAMA_BIN)
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--ctx-size", type=int, default=32768)
    p.add_argument("--reasoning-budget", type=int, default=512)
    p.add_argument("--public-benchmarks", default=",".join(DEFAULT_PUBLIC_BENCHMARKS))
    p.add_argument("--public-limit", type=int, default=100)
    p.add_argument("--shuffle-seed", type=int, default=42)
    p.add_argument("--fairness-limit", type=int, default=12)
    p.add_argument("--lora", default=None, help="Optional F16 GGUF LoRA path for Q1 live multi-quant verification.")
    p.add_argument("--lora-scale", type=float, default=1.0)
    p.add_argument("--keep-previous-trunk", action="store_true", help="Do not delete prior trunk (uses more disk).")
    p.add_argument("--pull-hook-cmd", default=None, help="Optional shell hook executed after each tier archive.")
    p.add_argument("--plan-only", action="store_true", help="Print disk budget and execution plan without downloading.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    for t in tiers:
        if t not in QWEN4_QUANT_TIERS:
            raise ValueError(f"Unknown quant tier '{t}'. Valid: {sorted(QWEN4_QUANT_TIERS)}")
    public_benches = validate_benchmarks_list(args.public_benchmarks.split(","))
    budget = plan_quant_matrix_disk_budget(tiers, keep_previous_trunk=args.keep_previous_trunk)
    if not budget["within_colab_236gb_limit"]:
        raise RuntimeError(f"Disk plan exceeds 236 GB Colab VM ceiling: {budget}")

    if args.plan_only:
        print(json.dumps({"disk_budget": budget, "public_benchmarks": public_benches}, indent=2))
        return 0

    models_dir = pathlib.Path(args.models_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lora_path = pathlib.Path(args.lora) if args.lora else None

    tier_reports: dict[str, Any] = {}
    prev_tier: str | None = None
    skip_gate: dict[str, Any] | None = None

    for tier in tiers:
        prepared = prepare_quant_with_ple_dedup(
            tier,
            models_dir,
            previous_tier=prev_tier,
            keep_previous_trunk=args.keep_previous_trunk,
        )
        prev_tier = tier

        if lora_path is not None:
            # llama-server serves the mounted --lora adapter, so record strictly under arm3_pimini_tuned.
            arms = ["arm3_pimini_tuned"]
        else:
            arms = ["arm0_bare", "arm2_pimini"] if tier == args.anchor_quant else ["arm2_pimini"]

        tier_out = out_dir / tier
        arc_path = out_dir / f"exp06_{tier.lower()}{'_lora' if lora_path else '_base'}.tar.gz"
        rep = run_single_tier(
            tier_name=tier,
            prepared=prepared,
            tier_out_dir=tier_out,
            archive_path=arc_path,
            arms=arms,
            public_benchmarks=public_benches,
            public_limit=args.public_limit,
            shuffle_seed=args.shuffle_seed,
            pimini_repo=pathlib.Path(args.pimini_repo),
            port=args.port,
            ctx_size=args.ctx_size,
            reasoning_budget=args.reasoning_budget,
            lora_path=lora_path,
            lora_scale=args.lora_scale,
            llama_bin=args.llama_bin,
            fairness_limit=args.fairness_limit,
            pull_hook_cmd=args.pull_hook_cmd,
        )
        tier_reports[tier] = rep

        if tier == args.anchor_quant and lora_path is None:
            cal_sum = tier_out / "summary_calibration.json"
            if cal_sum.is_file():
                sdata = json.loads(cal_sum.read_text(encoding="utf-8"))
                arm2 = (sdata.get("arms") or {}).get("arm2_pimini")
                if arm2:
                    skip_gate = evaluate_exp06_skip_gate(arm2)

    matrix_summary = {
        "experiment_id": "EXP-06",
        "generated_at_cst": now_cst_iso(),
        "gguf_repo": QWEN4_GGUF_REPO,
        "anchor_quant": args.anchor_quant,
        "lora_path": str(lora_path) if lora_path else None,
        "disk_budget": budget,
        "conditional_skip_training_gate": skip_gate,
        "tiers": tier_reports,
    }
    (out_dir / "quant_matrix_summary.json").write_text(
        json.dumps(matrix_summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    all_ok = all(r["fairness_audit_pass"] and r["calibration_rc"] == 0 for r in tier_reports.values())
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
