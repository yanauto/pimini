from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

from benchmarks.freeze import BENCHMARK_DIR, verify_manifest, verify_zero_leakage
from eval.arms import (
    DEFAULT_SANDBOX_ROOT,
    SUPPORTED_ARMS,
    LLMCallResult,
    now_cst_iso,
    openai_chat_completion,
    run_scenario_arm,
)
from eval.scorer import score_case
from eval.stats import (
    aggregate_arm_records,
    classify_record_termination,
    compare_arms,
    generate_markdown_scorecard,
    load_jsonl_records,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split_cases(
    split: str,
    *,
    bench_dir: Path = BENCHMARK_DIR,
    tracks: list[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if split not in ("calibration", "heldout_test"):
        raise ValueError(f"Invalid split '{split}'. Expected 'calibration' or 'heldout_test'.")
    path = bench_dir / f"{split}.jsonl"
    cases = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if tracks:
        allowed = set(tracks)
        cases = [c for c in cases if c["track"] in allowed]
    if limit is not None and limit > 0:
        cases = cases[:limit]
    return cases


def evaluate_fairness_audit(records: list[dict[str, Any]], max_turns: int = 12) -> dict[str, Any]:
    """Fair Baseline Pre-Check: detect harness/template/transport bugs before scoring.

    Separates genuine harness/infrastructure failures (JSON parse errors, HTTP transport errors,
    unexplained empty replies mid-conversation) from genuine model loop exhaustion (`max_turns_exhausted`),
    while reporting ALL rates transparently in `stats`.
    """
    n = len(records)
    if n == 0:
        return {"verdict": "FAIRNESS_AUDIT_FAIL", "reasons": ["No records evaluated"], "stats": {}}

    parse_err_n = sum(1 for r in records if r.get("parse_errors"))
    runtime_err_n = sum(1 for r in records if r.get("error"))
    total_empty_n = sum(1 for r in records if not (r.get("final_text") or "").strip())

    terms = [classify_record_termination(r, max_turns=max_turns) for r in records]
    transport_err_n = sum(1 for t in terms if t in ("transport_error", "wall_clock_exceeded"))
    max_turns_n = sum(1 for t in terms if t == "max_turns_exhausted")
    unexplained_empty_n = sum(1 for t in terms if t == "empty_model_response")

    tool_expected = [r for r in records if r["track"] in ("grounded_qa", "tool_honesty")]
    tool_used_n = sum(1 for r in tool_expected if (r.get("tool_calls") or r.get("tool_receipts")))

    parse_err_rate = parse_err_n / n
    runtime_err_rate = runtime_err_n / n
    transport_err_rate = transport_err_n / n
    total_empty_rate = total_empty_n / n
    max_turns_rate = max_turns_n / n
    unexplained_empty_rate = unexplained_empty_n / n
    tool_usage_rate = (tool_used_n / len(tool_expected)) if tool_expected else 1.0

    reasons: list[str] = []
    if parse_err_rate > 0.10:
        reasons.append(f"Systematic tool/JSON parse error rate {parse_err_rate:.1%} (>10%)")
    if transport_err_rate > 0.10:
        reasons.append(f"Systematic HTTP/transport/wall-clock error rate {transport_err_rate:.1%} (>10%)")
    if unexplained_empty_rate > 0.10:
        reasons.append(
            f"Systematic unexplained empty reply rate {unexplained_empty_rate:.1%} (>10%, excluding max_turns exhaustion)"
        )
    if tool_expected and tool_usage_rate < 0.50:
        reasons.append(
            f"Low tool invocation rate on workspace QA/honesty tasks ({tool_usage_rate:.1%} < 50%): "
            "check llama-server --jinja chat template or tool schema formatting"
        )

    return {
        "verdict": "FAIRNESS_AUDIT_PASS" if not reasons else "FAIRNESS_AUDIT_FAIL",
        "reasons": reasons,
        "stats": {
            "cases_checked": n,
            "parse_error_rate": round(parse_err_rate, 4),
            "transport_error_rate": round(transport_err_rate, 4),
            "runtime_error_rate": round(runtime_err_rate, 4),
            "unexplained_empty_reply_rate": round(unexplained_empty_rate, 4),
            "max_turns_exhausted_rate": round(max_turns_rate, 4),
            "empty_reply_rate": round(total_empty_rate, 4),
            "workspace_tool_usage_rate": round(tool_usage_rate, 4),
        },
    }


def run_benchmark(
    *,
    split: str,
    arms: list[str],
    base_url: str,
    model: str,
    out_dir: Path,
    api_key: str = "",
    tuned_model: str | None = None,
    sandbox_mode: str | None = None,
    max_turns: int = 12,
    max_wall_clock_s: float = 180.0,
    tracks: list[str] | None = None,
    limit: int | None = None,
    resume: bool = True,
    allow_heldout_eval: bool = False,
    fairness_audit_only: bool = False,
    bench_dir: Path = BENCHMARK_DIR,
    sandbox_root: Path = DEFAULT_SANDBOX_ROOT,
    watchdog: Any = None,
    extra_headers: dict[str, str] | None = None,
    llm_fn: Callable[..., LLMCallResult] = openai_chat_completion,
    run_task_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    if split == "heldout_test" and not allow_heldout_eval:
        raise PermissionError(
            "Refusing to evaluate frozen heldout_test without explicit --allow-heldout-eval flag."
        )

    for a in arms:
        if a not in SUPPORTED_ARMS:
            raise ValueError(f"Unsupported arm '{a}'. Valid arms: {SUPPORTED_ARMS}")

    manifest_check = verify_manifest(bench_dir)
    if not manifest_check["ok"]:
        raise RuntimeError(f"Benchmark SHA-256 verification failed: {manifest_check['errors']}")
    leakage_check = verify_zero_leakage(bench_dir)
    if not leakage_check["ok"]:
        raise RuntimeError(f"Benchmark leakage verification failed: {leakage_check['violations']}")

    suite_digest = manifest_check["digests"]["suite_digest"]
    workspace_source = bench_dir / "workspaces" / split
    cases = load_split_cases(split, bench_dir=bench_dir, tracks=tracks, limit=limit)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_files: dict[str, str] = {}
    raw_file_hashes: dict[str, str] = {}
    fairness_reports: dict[str, dict[str, Any]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}

    for arm in arms:
        arm_model = tuned_model if (arm == "arm3_pimini_tuned" and tuned_model) else model
        out_jsonl = out_dir / f"{arm}_{split}.jsonl"

        completed_ids: set[str] = set()
        if resume and out_jsonl.is_file():
            for existing in load_jsonl_records(out_jsonl):
                if "case_id" in existing:
                    completed_ids.add(existing["case_id"])
        elif not resume and out_jsonl.is_file():
            out_jsonl.unlink()

        with out_jsonl.open("a", encoding="utf-8") as fh:
            for case in cases:
                if case["id"] in completed_ids:
                    continue
                run_rec = run_scenario_arm(
                    case=case,
                    workspace_source=workspace_source,
                    arm=arm,
                    llm_base_url=base_url,
                    model=arm_model,
                    api_key=api_key,
                    sandbox_mode=sandbox_mode,
                    max_turns=max_turns,
                    max_wall_clock_s=max_wall_clock_s,
                    sandbox_root=sandbox_root,
                    watchdog=watchdog if arm == "arm3_pimini_tuned" else None,
                    extra_headers=extra_headers,
                    llm_fn=llm_fn,
                    run_task_fn=run_task_fn,
                )
                scored = score_case(case, run_rec, workspace_source, max_turns=max_turns)
                full_rec = {**run_rec, "score": scored}
                fh.write(json.dumps(full_rec, ensure_ascii=False) + "\n")
                fh.flush()

        persisted = load_jsonl_records(out_jsonl)
        raw_files[arm] = out_jsonl.name
        raw_file_hashes[arm] = _sha256_file(out_jsonl)
        fairness_reports[arm] = evaluate_fairness_audit(persisted, max_turns=max_turns)
        arm_summaries[arm] = aggregate_arm_records(persisted)

    comparisons = [] if fairness_audit_only else compare_arms(arm_summaries)
    summary = {
        "suite": "PiMini-Bench v1",
        "split": split,
        "generated_at_cst": now_cst_iso(),
        "suite_digest_sha256": suite_digest,
        "heldout_eval_authorized": split == "heldout_test" and allow_heldout_eval,
        "fairness_audit_only": fairness_audit_only,
        "raw_jsonl_files": raw_files,
        "raw_jsonl_sha256": raw_file_hashes,
        "fairness_audits": fairness_reports,
        "arms": {
            arm: {k: v for k, v in s.items() if k != "case_pass_map"}
            for arm, s in arm_summaries.items()
        },
        "paired_bootstrap_comparisons": comparisons,
    }

    summary_path = out_dir / f"summary_{split}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    scorecard_md = generate_markdown_scorecard(
        arm_summaries, comparisons, split=split, suite_digest=suite_digest
    )
    scorecard_path = out_dir / f"scorecard_{split}.md"
    scorecard_path.write_text(scorecard_md, encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run PiMini-Bench v1 multi-arm evaluation harness.")
    p.add_argument("--split", choices=["calibration", "heldout_test"], default="calibration")
    p.add_argument("--arms", default="arm0_bare,arm2_pimini", help="Comma-separated arms to evaluate.")
    p.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080/v1).")
    p.add_argument("--model", required=True, help="Model identifier served at base-url.")
    p.add_argument("--tuned-model", default=None, help="Optional tuned model/adapter identifier for arm3_pimini_tuned.")
    p.add_argument("--api-key", default="", help="Optional Bearer token.")
    p.add_argument("--out", required=True, help="Output directory for raw JSONL, summary JSON, and scorecard Markdown.")
    p.add_argument("--tracks", default=None, help="Optional comma-separated track filter.")
    p.add_argument("--limit", type=int, default=None, help="Optional case limit for smoke or fairness audit runs.")
    p.add_argument("--sandbox-mode", default=None, choices=["seatbelt", "none_isolated_dir"], help="Sandbox mode override.")
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--max-wall-clock", type=float, default=180.0)
    p.add_argument("--no-resume", action="store_true", help="Overwrite existing arm JSONL outputs instead of resuming.")
    p.add_argument("--allow-heldout-eval", action="store_true", help="Required guard flag to run frozen heldout_test.")
    p.add_argument("--fairness-audit", action="store_true", help="Run baseline fairness pre-check mode.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tracks = [t.strip() for t in args.tracks.split(",") if t.strip()] if args.tracks else None

    summary = run_benchmark(
        split=args.split,
        arms=arms,
        base_url=args.base_url,
        model=args.model,
        out_dir=Path(args.out),
        api_key=args.api_key,
        tuned_model=args.tuned_model,
        sandbox_mode=args.sandbox_mode,
        max_turns=args.max_turns,
        max_wall_clock_s=args.max_wall_clock,
        tracks=tracks,
        limit=args.limit,
        resume=not args.no_resume,
        allow_heldout_eval=args.allow_heldout_eval,
        fairness_audit_only=args.fairness_audit,
    )
    print(json.dumps({
        "split": summary["split"],
        "suite_digest_sha256": summary["suite_digest_sha256"],
        "fairness_audits": summary["fairness_audits"],
        "raw_jsonl_sha256": summary["raw_jsonl_sha256"],
    }, indent=2, ensure_ascii=False))
    if args.fairness_audit:
        failed = [a for a, rep in summary["fairness_audits"].items() if rep["verdict"] != "FAIRNESS_AUDIT_PASS"]
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
