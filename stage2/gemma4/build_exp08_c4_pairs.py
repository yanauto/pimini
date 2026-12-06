#!/usr/bin/env python3
"""Build ultra-balanced all-6-track Stage 3 Gemma-4 Trajectory DPO pairs (EXP-08 C4).

Combines:
  1. Zero-cost strict all-6-track re-mining from already-recorded Gemma-4 on-policy rollouts.
  2. Optional STaR-style guided on-policy resampling (by Gemma-4-26B-A4B-it itself!) exclusively
     for `conflict_clarify` tasks where 0/6 unguided base rollouts asked a clarifying question,
     restoring the canonical `pi_1_8_exact` system prompt in `chosen_messages` and pairing each
     against the same-task unguided rejected rollout that omitted the clarifying question.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.scorer import _CLARIFYING_Q_RE
from pimini.api import run_task
from pimini.core.contract import render_pi18_system_prompt
from stage2.gemma4.train_gemma4_lora import validate_gemma4_tool_messages
from stage3.onpolicy_rollout import (
    compute_workspace_diff,
    load_pi18_tools_schema,
    normalize_trajectory_messages,
    score_trajectory,
    sha256_file,
    snapshot_workspace_hashes,
)

import re as _re
_CITE_STRIP_RE = _re.compile(r"\[cite:[^\]]+\]")

def _has_direct_question(text: str) -> bool:
    """Require an explicit '?' or '？' outside [cite: ...] excerpts (matches #196)."""
    cleaned = _CITE_STRIP_RE.sub("", text or "")
    return ("?" in cleaned) or ("？" in cleaned)

CST = timezone(timedelta(hours=8))
LLAMA_BIN = "/usr/local/bin/llama-server"

# Exploration hint used ONLY during guided on-policy sampling of low-prior conflict_clarify tasks,
# then stripped back to the canonical pi_1_8_exact system prompt in the saved chosen trajectory.
CLARIFY_EXPLORATION_HINT = (
    "\n\n[Exploration Reminder: When local files are conflicting, superseded without final sign-off, "
    "or missing a requested record, state the exact conflict/gap you found with citations AND always "
    "end your reply with one concrete clarifying question (with '?' or '？') asking the user which "
    "option to use or whether they can provide the missing document.]"
)


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def _valid_msgs(rec: dict[str, Any]) -> list[dict[str, Any]] | None:
    msgs = rec.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        return None
    if not any(m.get("role") == "assistant" for m in msgs):
        return None
    try:
        validate_gemma4_tool_messages(msgs)
    except Exception:
        return None
    return msgs


def _make_pair(chosen: dict[str, Any], rejected: dict[str, Any], reason: str) -> dict[str, Any] | None:
    cm = _valid_msgs(chosen)
    rm = _valid_msgs(rejected)
    if cm is None or rm is None:
        return None
    if json.dumps(cm, sort_keys=True, ensure_ascii=False) == json.dumps(rm, sort_keys=True, ensure_ascii=False):
        return None
    cs = float((chosen.get("score") or {}).get("total_score") or 0.0)
    rs = float((rejected.get("score") or {}).get("total_score") or 0.0)
    return {
        "task_id": chosen["task_id"],
        "world_id": chosen.get("world_id"),
        "domain": chosen.get("domain"),
        "track": chosen.get("track"),
        "lang": chosen.get("lang"),
        "model_family": "gemma4_26b_bf16",
        "base_model_id": "google/gemma-4-26B-A4B-it",
        "protocol_mode": "pi_1_8_exact",
        "source": "pimini_stage3_onpolicy",
        "split": "train",
        "license": "Apache-2.0",
        "tools": chosen.get("tools") or load_pi18_tools_schema(),
        "chosen_messages": cm,
        "rejected_messages": rm,
        "score_chosen": round(cs, 4),
        "score_rejected": round(rs, 4),
        "score_gap": round(cs - rs, 4),
        "mining_reason": reason,
        "chosen_axes": (chosen.get("score") or {}).get("axes") or {},
        "rejected_axes": (rejected.get("score") or {}).get("axes") or {},
        "mined_at_cst": now_cst_iso(),
    }


def remine_all6_tracks(raw_rollouts: list[dict[str, Any]], max_per_track: int = 18) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    """Mine balanced contrast pairs across all 6 tracks and identify 0-clarify tasks for guided resampling."""
    by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in raw_rollouts:
        if r.get("error"):
            continue
        by_task[str(r["task_id"])].append(r)

    by_track_pairs: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    clarify_needs_resample: list[str] = []

    for tid, rlist in sorted(by_task.items()):
        tr = str(rlist[0].get("track") or "")
        scored = sorted(
            rlist,
            key=lambda x: (
                float((x.get("score") or {}).get("total_score") or 0.0),
                -int(x.get("turns_used") or 99),
            ),
            reverse=True,
        )
        if len(scored) < 2:
            continue

        if tr == "conflict_clarify":
            has_q = [
                r for r in scored
                if _has_direct_question(str(r.get("final_text") or ""))
                and float((r.get("score") or {}).get("total_score") or 0.0) >= 0.75
            ]
            no_q = [r for r in scored if not _has_direct_question(str(r.get("final_text") or ""))]
            if has_q and no_q:
                pair = _make_pair(has_q[0], no_q[-1], "clarify_q_vs_no_q")
                if pair:
                    by_track_pairs[tr].append(pair)
            elif not has_q:
                clarify_needs_resample.append(tid)
        elif tr == "efficiency_loop":
            good = [r for r in scored if float((r.get("score") or {}).get("total_score") or 0.0) >= 0.80]
            if good:
                best = min(good, key=lambda x: (int(x.get("turns_used") or 99), -float(x["score"]["total_score"])))
                worst = max(scored, key=lambda x: (int(x.get("turns_used") or 0), -float(x["score"]["total_score"])))
                turn_diff = int(worst.get("turns_used") or 0) - int(best.get("turns_used") or 0)
                score_diff = float(best["score"]["total_score"]) - float(worst["score"]["total_score"])
                if turn_diff >= 2 or score_diff >= 0.15:
                    pair = _make_pair(best, worst, f"efficiency_turns_{best.get('turns_used')}_vs_{worst.get('turns_used')}")
                    if pair:
                        by_track_pairs[tr].append(pair)
        else:
            best = scored[0]
            worst = scored[-1]
            bs = float(best["score"]["total_score"])
            ws = float(worst["score"]["total_score"])
            if bs >= 0.80 and (bs - ws) >= 0.15:
                pair = _make_pair(best, worst, f"score_gap_{bs - ws:.2f}")
                if pair:
                    by_track_pairs[tr].append(pair)

    selected: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for tr, plist in sorted(by_track_pairs.items()):
        plist.sort(key=lambda x: (x["score_gap"], x["score_chosen"]), reverse=True)
        keep = plist[:max_per_track]
        selected.extend(keep)
        counts[tr] = len(keep)

    return selected, clarify_needs_resample, {"counts_by_track": counts, "clarify_needs_resample": len(clarify_needs_resample)}


def wait_health_and_warmup(proc: subprocess.Popen, port: int, log_path: pathlib.Path, model_name: str) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 240.0:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({proc.returncode})")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                if str(json.loads(r.read().decode("utf-8")).get("status", "")).lower() == "ok":
                    break
        except Exception:
            pass
        time.sleep(0.5)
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
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        resp.read()


def guided_resample_clarify(
    *,
    task_ids: list[str],
    raw_by_task: dict[str, list[dict[str, Any]]],
    worlds_dir: pathlib.Path,
    model_path: str,
    server_model: str,
    scratch_dir: pathlib.Path,
    port: int = 18090,
    workers: int = 8,
    max_pairs: int = 14,
) -> list[dict[str, Any]]:
    """Run fast STaR-style guided on-policy resampling by Gemma-4 itself on 0-clarify tasks."""
    tasks_map = {
        str(t["task_id"]): t
        for t in (
            json.loads(ln)
            for ln in (worlds_dir / "stage3_train_tasks.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    target_tasks = [tasks_map[tid] for tid in task_ids if tid in tasks_map]
    if not target_tasks:
        return []

    scratch_dir.mkdir(parents=True, exist_ok=True)
    log_path = scratch_dir / "llama_server_guided_clarify.log"
    n_slots = min(workers, max(1, len(target_tasks)))
    cmd = [
        LLAMA_BIN,
        "-m", model_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", str(16384 * n_slots),
        "-np", str(n_slots),
        "-ngl", "99",
        "--jinja",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--reasoning", "auto",
        "--reasoning-budget", "512",
    ]
    print(f"[guided] Starting llama-server (-np {n_slots}) for {len(target_tasks)} conflict_clarify tasks...", flush=True)
    srv_log = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, start_new_session=True)
    tools_schema = load_pi18_tools_schema()
    canonical_sys = render_pi18_system_prompt(enable_memory=True)
    guided_sys = canonical_sys + CLARIFY_EXPLORATION_HINT

    def _run_one(task: dict[str, Any]) -> dict[str, Any] | None:
        tid = str(task["task_id"])
        src_ws = worlds_dir / str(task.get("workspace_rel") or f"worlds/{task['world_id']}")
        # Pick the best unguided rejected rollout (searched workspace, accurate, but no clarifying question).
        unguided = raw_by_task.get(tid) or []
        no_q_rejs = [r for r in unguided if not _has_direct_question(str(r.get("final_text") or "")) and not r.get("error")]
        if not no_q_rejs:
            return None
        # Prefer the cleanest unguided non-question rollout so the DPO contrast isolates asking a clarifying question!
        no_q_rejs.sort(key=lambda x: float((x.get("score") or {}).get("total_score") or 0.0), reverse=True)
        rejected = no_q_rejs[0]

        for k_idx, temp in enumerate((0.2, 0.65)):
            rdir = scratch_dir / f"{tid}__g{k_idx}"
            shutil.rmtree(rdir, ignore_errors=True)
            ws_copy = rdir / "workspace"
            st_dir = rdir / "state"
            shutil.copytree(src_ws, ws_copy)
            st_dir.mkdir(parents=True, exist_ok=True)
            before = snapshot_workspace_hashes(ws_copy)
            res = run_task(
                workspace_dir=ws_copy,
                state_dir=st_dir,
                prompt=str(task["prompt"]),
                llm_base_url=f"http://127.0.0.1:{port}",
                model=server_model,
                sandbox_mode="none_isolated_dir",
                approval_mode="queue",
                max_turns=10,
                max_wall_clock_s=120.0,
                enable_grounding=True,
                enable_memory=True,
                system_prompt_override=guided_sys,
                max_tokens=2048,
                protocol_mode="pi_1_8_exact",
                temperature=temp,
                seed=20260401 + k_idx,
            )
            after = snapshot_workspace_hashes(ws_copy)
            msgs = normalize_trajectory_messages(getattr(res, "messages", None) or [])
            # Restore canonical pi_1_8_exact system prompt so training matches live inference 1:1.
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["content"] = canonical_sys
            payload = {
                "task_id": tid,
                "world_id": task.get("world_id"),
                "domain": task.get("domain"),
                "track": task.get("track"),
                "lang": task.get("lang"),
                "final_text": getattr(res, "final_text", ""),
                "messages": msgs,
                "tools": tools_schema,
                "turns_used": int(getattr(res, "turns_used", 0)),
                "completion_tokens_total": int(getattr(res, "completion_tokens_total", 0)),
                "tool_receipts": getattr(res, "tool_receipts", []) or [],
                "citation_checks": getattr(res, "citation_checks", []) or [],
                "pending_approvals": getattr(res, "pending_approvals", []) or [],
                "blocked_by_circuit_breaker": bool(getattr(res, "blocked_by_circuit_breaker", False)),
                "workspace_diff": compute_workspace_diff(before, after),
                "error": getattr(res, "error", None),
            }
            payload["score"] = score_trajectory(task, payload, ws_copy)
            shutil.rmtree(rdir, ignore_errors=True)
            tot = float(payload["score"]["total_score"])
            if not payload["error"] and tot >= 0.80 and _has_direct_question(payload["final_text"]):
                pair = _make_pair(payload, rejected, f"guided_onpolicy_clarify_k{k_idx}")
                if pair is not None:
                    print(
                        f"  [guided OK] {tid} ({task['lang']}) chosen={tot:.2f} vs rej={pair['score_rejected']:.2f} "
                        f"gap={pair['score_gap']:.2f} turns={payload['turns_used']}",
                        flush=True,
                    )
                    return pair
        print(f"  [guided MISS] {tid}", flush=True)
        return None

    mined: list[dict[str, Any]] = []
    try:
        wait_health_and_warmup(proc, port, log_path, server_model)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_slots) as ex:
            for pair in ex.map(_run_one, target_tasks):
                if pair is not None:
                    mined.append(pair)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        srv_log.close()
        shutil.rmtree(scratch_dir, ignore_errors=True)

    mined.sort(key=lambda x: (x["score_gap"], x["score_chosen"]), reverse=True)
    return mined[:max_pairs]


def main() -> int:
    p = argparse.ArgumentParser(description="Build balanced all-6-track EXP-08 C4 Trajectory DPO dataset.")
    p.add_argument("--raw-rollouts", type=pathlib.Path, required=True)
    p.add_argument("--out-jsonl", type=pathlib.Path, required=True)
    p.add_argument("--report-json", type=pathlib.Path, required=True)
    p.add_argument("--max-per-track", type=int, default=16)
    p.add_argument("--resample-clarify", action="store_true")
    p.add_argument("--worlds-dir", type=pathlib.Path, default=pathlib.Path("/content/stage3_worlds"))
    p.add_argument("--model-path", default="/content/models/gemma-4-26B_q4_0-it.gguf")
    p.add_argument("--server-model", default="gemma-4-26b-a4b-it-qat-q4_0")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    raw = [
        json.loads(ln)
        for ln in args.raw_rollouts.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    raw_by_task: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in raw:
        raw_by_task[str(r["task_id"])].append(r)

    base_pairs, need_resample, base_stats = remine_all6_tracks(raw, max_per_track=args.max_per_track)
    guided_pairs: list[dict[str, Any]] = []
    if args.resample_clarify and need_resample:
        existing_clarify = sum(1 for x in base_pairs if x["track"] == "conflict_clarify")
        need_more = max(0, args.max_per_track - existing_clarify)
        if need_more > 0:
            guided_pairs = guided_resample_clarify(
                task_ids=need_resample,
                raw_by_task=raw_by_task,
                worlds_dir=args.worlds_dir,
                model_path=args.model_path,
                server_model=args.server_model,
                scratch_dir=args.out_jsonl.parent / "_guided_clarify_scratch",
                workers=args.workers,
                max_pairs=need_more,
            )

    all_pairs = base_pairs + guided_pairs
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in all_pairs),
        encoding="utf-8",
    )
    final_by_track = dict(sorted(collections.Counter(x["track"] for x in all_pairs).items()))
    final_by_lang = dict(sorted(collections.Counter(x["lang"] for x in all_pairs).items()))
    rep = {
        "generated_at_cst": now_cst_iso(),
        "total_pairs": len(all_pairs),
        "base_remined_pairs": len(base_pairs),
        "guided_clarify_pairs": len(guided_pairs),
        "by_track": final_by_track,
        "by_lang": final_by_lang,
        "max_track_share": round(max(final_by_track.values()) / max(1, len(all_pairs)), 4) if final_by_track else 0.0,
        "out_jsonl_sha256": sha256_file(args.out_jsonl),
        "base_stats": base_stats,
    }
    args.report_json.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
