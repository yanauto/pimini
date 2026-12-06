#!/usr/bin/env python3
"""Audit Stage 3 Gemma-4 mined trajectory pairs for track balance (#166) and exact token lengths."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import random
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def balance_pairs_by_track(
    rows: list[dict[str, Any]],
    *,
    max_track_share: float = 0.35,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Enforce #166 track-balance guard so no single track dominates > max_track_share."""
    if not rows:
        return [], {"input_rows": 0, "output_rows": 0, "before_by_track": {}, "after_by_track": {}}

    rng = random.Random(seed)
    by_track: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_track[str(r.get("track") or "unknown")].append(r)

    before_counts = {k: len(v) for k, v in sorted(by_track.items())}

    # Sort each track's pairs by largest score_gap first so downsampling keeps the strongest contrasts.
    for k in by_track:
        by_track[k].sort(
            key=lambda x: (float(x.get("score_gap") or 0.0), float(x.get("score_chosen") or 0.0)),
            reverse=True,
        )

    n_tracks = len(by_track)
    if n_tracks <= 1 or max_track_share >= 1.0:
        kept = list(rows)
    else:
        # Iteratively cap the largest track until every track share <= max_track_share (or n_tracks * max_track_share < 1).
        eff_share = max(max_track_share, 1.0 / n_tracks + 0.02)
        counts = {k: len(v) for k, v in by_track.items()}
        for _ in range(32):
            tot = sum(counts.values())
            if tot == 0:
                break
            over = [(k, c) for k, c in counts.items() if c / tot > eff_share]
            if not over:
                break
            for k, c in over:
                other = tot - c
                cap = max(1, int((eff_share * other) / max(1e-6, 1.0 - eff_share)))
                counts[k] = min(c, cap)
        kept = []
        for k in sorted(by_track):
            kept.extend(by_track[k][: counts[k]])

    rng.shuffle(kept)
    after_counts = dict(sorted(collections.Counter(str(r.get("track") or "unknown") for r in kept).items()))
    return kept, {
        "input_rows": len(rows),
        "output_rows": len(kept),
        "max_track_share_target": max_track_share,
        "before_by_track": before_counts,
        "after_by_track": after_counts,
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Audit Stage 3 Gemma-4 trajectory DPO pairs for token lengths & track balance.")
    p.add_argument("--in-jsonl", type=pathlib.Path, required=True)
    p.add_argument("--out-jsonl", type=pathlib.Path, required=True)
    p.add_argument("--report-json", type=pathlib.Path, required=True)
    p.add_argument("--base-model-id", default="google/gemma-4-26B-A4B-it")
    p.add_argument("--max-seq-len", type=int, default=3072)
    p.add_argument("--max-tool-chars", type=int, default=3000)
    p.add_argument("--max-track-share", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    from transformers import AutoProcessor
    from stage3.train_trajectory_dpo import FAMILY_GEMMA4, tokenize_multiturn_trajectory_with_mask

    raw_rows = [
        json.loads(ln)
        for ln in args.in_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    balanced, bal_stats = balance_pairs_by_track(raw_rows, max_track_share=args.max_track_share, seed=args.seed)

    processor = AutoProcessor.from_pretrained(args.base_model_id)
    tokenizer = getattr(processor, "tokenizer", processor)

    kept_clean: list[dict[str, Any]] = []
    c_lens: list[int] = []
    r_lens: list[int] = []
    c_asst: list[int] = []
    r_asst: list[int] = []
    trunc_c = 0
    trunc_r = 0
    dropped_err = 0
    dropped_ident = 0

    for row in balanced:
        tools = row.get("tools") or None
        try:
            ct = tokenize_multiturn_trajectory_with_mask(
                tokenizer,
                row["chosen_messages"],
                family=FAMILY_GEMMA4,
                tools=tools,
                max_seq_len=args.max_seq_len,
                max_tool_chars=args.max_tool_chars,
            )
            rt = tokenize_multiturn_trajectory_with_mask(
                tokenizer,
                row["rejected_messages"],
                family=FAMILY_GEMMA4,
                tools=tools,
                max_seq_len=args.max_seq_len,
                max_tool_chars=args.max_tool_chars,
            )
        except Exception:
            dropped_err += 1
            continue
        if ct["input_ids"] == rt["input_ids"]:
            dropped_ident += 1
            continue
        c_lens.append(ct["total_tokens"])
        r_lens.append(rt["total_tokens"])
        c_asst.append(ct["assistant_tokens"])
        r_asst.append(rt["assistant_tokens"])
        if ct["truncated"]:
            trunc_c += 1
        if rt["truncated"]:
            trunc_r += 1
        kept_clean.append(row)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.out_jsonl.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_clean),
        encoding="utf-8",
    )

    def _quantiles(vals: list[int]) -> dict[str, float]:
        if not vals:
            return {"min": 0, "p50": 0, "p90": 0, "max": 0, "mean": 0.0}
        s = sorted(vals)
        return {
            "min": s[0],
            "p50": s[len(s) // 2],
            "p90": s[min(len(s) - 1, int(0.9 * len(s)))],
            "max": s[-1],
            "mean": round(sum(s) / len(s), 1),
        }

    report = {
        "in_jsonl": str(args.in_jsonl),
        "out_jsonl": str(args.out_jsonl),
        "out_sha256": sha256_file(args.out_jsonl),
        "max_seq_len": args.max_seq_len,
        "max_tool_chars": args.max_tool_chars,
        "balance": bal_stats,
        "kept_clean_rows": len(kept_clean),
        "dropped_tokenize_errors": dropped_err,
        "dropped_identical": dropped_ident,
        "truncated_chosen_count": trunc_c,
        "truncated_rejected_count": trunc_r,
        "chosen_total_tokens": _quantiles(c_lens),
        "rejected_total_tokens": _quantiles(r_lens),
        "chosen_asst_tokens": _quantiles(c_asst),
        "rejected_asst_tokens": _quantiles(r_asst),
        "by_lang": dict(sorted(collections.Counter(str(r.get("lang") or "?") for r in kept_clean).items())),
        "by_track_final": dict(sorted(collections.Counter(str(r.get("track") or "?") for r in kept_clean).items())),
    }
    args.report_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
