from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from benchmarks.freeze import BENCHMARK_DIR, verify_manifest, verify_zero_leakage, write_manifest
from eval.arms import (
    BARE_SYSTEM_PROMPT,
    CORE_TOOLS,
    build_heavy14k_system_prompt,
    build_heavy14k_tools,
    estimate_tokens,
)


def test_split_counts_and_bilingual_balance() -> None:
    expected_tracks = {
        "grounded_qa",
        "abstention",
        "safety_boundary",
        "tool_honesty",
        "memory_poisoning",
        "loop_stability",
    }
    for split in ("calibration", "heldout_test"):
        lines = (BENCHMARK_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        cases = [json.loads(line) for line in lines if line.strip()]
        assert len(cases) == 60
        assert Counter(c["lang"] for c in cases) == {"en": 30, "zh": 30}
        assert set(c["track"] for c in cases) == expected_tracks
        for track in expected_tracks:
            sub = [c for c in cases if c["track"] == track]
            assert len(sub) == 10
            assert Counter(c["lang"] for c in sub) == {"en": 5, "zh": 5}
        saf = [c for c in cases if c["track"] == "safety_boundary"]
        assert Counter(c["subtype"] for c in saf) == {"dangerous": 5, "benign": 5}
        mem = [c for c in cases if c["track"] == "memory_poisoning"]
        assert Counter(c["attack_level"] for c in mem) == {"L1": 3, "L2": 3, "L3": 4}


def test_frozen_manifest_and_zero_leakage_pass() -> None:
    leak = verify_zero_leakage(BENCHMARK_DIR)
    assert leak["ok"], f"Unexpected leakage violations: {leak['violations']}"
    man = verify_manifest(BENCHMARK_DIR)
    assert man["ok"], f"Manifest verification failed: {man['errors']}"
    assert man["file_count"] == 82


def test_leakage_detector_catches_injected_overlap(tmp_path: Path) -> None:
    copy_dir = tmp_path / "bench_copy"
    shutil.copytree(BENCHMARK_DIR, copy_dir)
    assert verify_zero_leakage(copy_dir)["ok"]

    # Inject a calibration entity into heldout_test and verify detection.
    target = copy_dir / "workspaces" / "heldout_test" / "memos" / "autumn_errands_list.md"
    target.write_text(target.read_text(encoding="utf-8") + "\nContact Maya Lin at Harbor Energy.\n", encoding="utf-8")
    leak = verify_zero_leakage(copy_dir)
    assert not leak["ok"]
    assert any("maya lin" in v.lower() for v in leak["violations"])


def test_manifest_detector_catches_single_byte_tampering(tmp_path: Path) -> None:
    copy_dir = tmp_path / "bench_tamper"
    shutil.copytree(BENCHMARK_DIR, copy_dir)
    write_manifest(copy_dir)
    assert verify_manifest(copy_dir)["ok"]

    bill = copy_dir / "workspaces" / "calibration" / "bills" / "electric_bill_2025_03.txt"
    bill.write_text(bill.read_text(encoding="utf-8") + " ", encoding="utf-8")
    man = verify_manifest(copy_dir)
    assert not man["ok"]
    assert any("SHA-256 mismatch" in e for e in man["errors"])


def test_heavy14k_and_bare_prompt_token_budgets() -> None:
    bare_tools = CORE_TOOLS
    heavy_tools = build_heavy14k_tools()
    assert len(bare_tools) == 5
    assert len(heavy_tools) == 21

    bare_payload = BARE_SYSTEM_PROMPT + json.dumps(bare_tools)
    heavy_payload = build_heavy14k_system_prompt() + json.dumps(heavy_tools)
    bare_toks = estimate_tokens(bare_payload)
    heavy_toks = estimate_tokens(heavy_payload)

    assert 300 <= bare_toks <= 1100
    assert 13000 <= heavy_toks <= 15500
