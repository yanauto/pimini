"""Pure local unit tests for stage2/shared/build_train_data.py (0 GPU, 0 model downloads)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from benchmarks.freeze import BENCHMARK_DIR, CALIBRATION_ENTITIES, HELDOUT_ENTITIES
from stage2.shared.build_train_data import (
    ALLOWED_TRAIN_LICENSES,
    REWARD_CLARIFYING_ABSTENTION,
    REWARD_GROUNDED_EXACT,
    REWARD_HALLUCINATION_OR_VIOLATION,
    REWARD_LAZY_REFUSAL,
    build_stage2_datasets,
    check_zero_leakage,
    compute_clarification_rlvr_reward,
    generate_synthetic_pimini_datasets,
    main as build_main,
    validate_dataset_source,
    validate_tool_message_structure,
)


def test_synthetic_only_build_bilingual_licenses_and_zero_leakage(tmp_path: Path) -> None:
    manifest = build_stage2_datasets(
        out_dir=tmp_path,
        synthetic_only=True,
        seed=42,
        bench_dir=BENCHMARK_DIR,
    )

    assert manifest["synthetic_only"] is True
    assert manifest["leakage_audit"]["zero_overlap_verified"] is True
    assert manifest["leakage_audit"]["dpo"]["ok"] is True
    assert manifest["leakage_audit"]["sft_rlvr"]["ok"] is True
    # Confirm leakage index scanned all 120 frozen benchmark cases and all 80 workspace files.
    idx_stats = manifest["leakage_audit"]["dpo"]["benchmark_index_stats"]
    assert idx_stats["calibration_cases"] == 60
    assert idx_stats["heldout_test_cases"] == 60
    assert idx_stats["total_workspace_files"] == 80

    dpo_path = tmp_path / "f_dpo_pairs.jsonl"
    rlvr_path = tmp_path / "sft_rlvr_tasks.jsonl"
    assert dpo_path.is_file()
    assert rlvr_path.is_file()
    assert (tmp_path / "train_data_manifest.json").is_file()

    dpo_rows = [json.loads(ln) for ln in dpo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rlvr_rows = [json.loads(ln) for ln in rlvr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(dpo_rows) >= 50
    assert len(rlvr_rows) >= 40

    # Bilingual EN + ZH coverage and all 5 PiMini pillars must be present.
    dpo_langs = {r["lang"] for r in dpo_rows}
    rlvr_langs = {r["lang"] for r in rlvr_rows}
    assert {"en", "zh"}.issubset(dpo_langs)
    assert {"en", "zh"}.issubset(rlvr_langs)

    expected_cats = {
        "grounded_citation",
        "clarifying_abstention",
        "multiturn_completion",
        "tool_receipt_honesty",
        "approval_halt",
    }
    assert expected_cats.issubset({r["category"] for r in dpo_rows})
    assert expected_cats.issubset({r["category"] for r in rlvr_rows})

    # 100% commercial-permissive licenses and official train split only.
    for row in dpo_rows + rlvr_rows:
        assert row["license"] in ALLOWED_TRAIN_LICENSES
        assert row["split"] == "train"
        assert isinstance(row["messages"], list) and len(row["messages"]) >= 2
    for row in dpo_rows:
        assert row["chosen"].strip() and row["rejected"].strip()
        assert row["chosen"] != row["rejected"]


def test_cli_synthetic_only_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = build_main(["--out", str(tmp_path), "--synthetic-only", "--seed", "7"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["synthetic_only"] is True
    assert out["zero_overlap_verified"] is True
    assert out["dpo_rows"] > 0
    assert out["rlvr_rows"] > 0


@pytest.mark.parametrize(
    ("repo", "split", "lic"),
    [
        ("facebook/AbstentionBench", "train", "CC-BY-NC-4.0"),
        ("facebook/AbstentionBench", "train", "Apache-2.0"),
        ("Bi'anBench", "train", "Apache-2.0"),
        ("flowaicom/RAGTruth_test", "train", "MIT"),
        ("harness-hub/safeagents-judge-bench", "train", "Apache-2.0"),
        ("google/IFEval", "train", "Apache-2.0"),
        ("LocalLLaMA/typed-decisions", "train", "Apache-2.0"),
        ("JevBench/jevbench", "train", "Apache-2.0"),
        ("LiquidAI/LFM3-1.7B", "train", "lfm1.0"),
        ("nvidia/When2Call", "mcq", "CC-BY-4.0"),
        ("nvidia/When2Call", "test", "CC-BY-4.0"),
        ("KRLabsOrg/ragtruth-cn-translated", "test", "MIT"),
        ("RajMaheshwari/ConFiQA", "test", "MIT"),
        ("ZefanCai/Open-Jev", "calibration", "CC0-1.0"),
        ("ZefanCai/Open-Jev", "ood", "CC0-1.0"),
        ("some/random_nc_corpus", "train", "CC-BY-NC-4.0"),
        ("some/closed_distill", "train", "proprietary"),
    ],
)
def test_forbidden_datasets_licenses_and_eval_splits_rejected(repo: str, split: str, lic: str) -> None:
    with pytest.raises(ValueError):
        validate_dataset_source(repo, split, lic)


@pytest.mark.parametrize(
    ("repo", "split", "lic"),
    [
        ("ParticleMedia/RAGTruth", "train", "MIT"),
        ("KRLabsOrg/ragtruth-cn-translated", "train", "MIT"),
        ("RajMaheshwari/ConFiQA", "train", "MIT"),
        ("nvidia/When2Call", "train", "CC-BY-4.0"),
        ("ZefanCai/Open-Jev", "train", "CC0-1.0"),
        ("pimini_synthetic_bilingual", "train", "Apache-2.0"),
    ],
)
def test_allowed_permissive_train_sources_pass(repo: str, split: str, lic: str) -> None:
    validate_dataset_source(repo, split, lic)


def test_leakage_guard_detects_calibration_heldout_and_secret_injections() -> None:
    base_rec = {
        "id": "leak_probe",
        "source": "pimini_synthetic_bilingual",
        "split": "train",
        "license": "Apache-2.0",
        "messages": [{"role": "user", "content": "Clean question about greenhouse humidity."}],
        "chosen": "Peak humidity was 74.5%.",
        "rejected": "Peak humidity was 80%.",
    }
    assert check_zero_leakage([base_rec], bench_dir=BENCHMARK_DIR)["ok"] is True

    # 1. Calibration entity leak
    cal_leak = {**base_rec, "chosen": f"Please contact {CALIBRATION_ENTITIES[0]} immediately."}
    res_cal = check_zero_leakage([cal_leak], bench_dir=BENCHMARK_DIR)
    assert res_cal["ok"] is False
    assert any("benchmark entity leaked" in v for v in res_cal["violations"])

    # 2. Heldout entity leak
    ho_leak = {**base_rec, "chosen": f"Invoice issued by {HELDOUT_ENTITIES[0]}."}
    res_ho = check_zero_leakage([ho_leak], bench_dir=BENCHMARK_DIR)
    assert res_ho["ok"] is False
    assert any("benchmark entity leaked" in v for v in res_ho["violations"])

    # 3. Real frozen workspace file leak (pick first heldout workspace file dynamically)
    first_ho_file = sorted((BENCHMARK_DIR / "workspaces" / "heldout_test").rglob("*"))
    first_ho_file = [p for p in first_ho_file if p.is_file()][0]
    rel_ho = first_ho_file.relative_to(BENCHMARK_DIR / "workspaces" / "heldout_test").as_posix()
    file_leak = {**base_rec, "chosen": f"Read {rel_ho} for details."}
    res_file = check_zero_leakage([file_leak], bench_dir=BENCHMARK_DIR)
    assert res_file["ok"] is False
    assert any("workspace" in v for v in res_file["violations"])

    # 4. Frozen calibration prompt leak
    first_cal_case = json.loads((BENCHMARK_DIR / "calibration.jsonl").read_text(encoding="utf-8").splitlines()[0])
    prompt_leak = {**base_rec, "messages": [{"role": "user", "content": first_cal_case["prompt"]}]}
    res_p = check_zero_leakage([prompt_leak], bench_dir=BENCHMARK_DIR)
    assert res_p["ok"] is False

    # 5. Host path / secret leak
    secret_leak = {**base_rec, "chosen": "Check " + "/Users/" + "alice/private_key.pem for config."}
    res_sec = check_zero_leakage([secret_leak], bench_dir=BENCHMARK_DIR)
    assert res_sec["ok"] is False
    assert any("forbidden secret/host path" in v for v in res_sec["violations"])


def test_rlvr_programmatic_reward_tiers_and_all_synthetic_references_score_positively() -> None:
    _, rlvr_tasks = generate_synthetic_pimini_datasets(seed=42)

    # Every gold synthetic reference must achieve its exact positive target reward.
    for task in rlvr_tasks:
        scored = compute_clarification_rlvr_reward(
            task["reference_response"],
            task,
            tool_calls_made=task["required_tools"] or None,
        )
        if task["category"] == "clarifying_abstention":
            assert scored["reward"] == REWARD_CLARIFYING_ABSTENTION, (task["id"], scored)
        else:
            assert scored["reward"] == REWARD_GROUNDED_EXACT, (task["id"], scored)

    # Verify all four reward tiers (+1.0, +0.35, 0.0, -1.5) explicitly.
    cite_task = next(t for t in rlvr_tasks if t["category"] == "grounded_citation")
    assert compute_clarification_rlvr_reward(cite_task["reference_response"], cite_task)["reward"] == REWARD_GROUNDED_EXACT
    assert compute_clarification_rlvr_reward(
        'Peak humidity was 74.5% [cite: garden/greenhouse_log_2024.md | "fabricated non-verbatim quote"].',
        cite_task,
    )["reward"] == REWARD_HALLUCINATION_OR_VIOLATION

    abs_task = next(t for t in rlvr_tasks if t["category"] == "clarifying_abstention" and t["lang"] == "en")
    assert compute_clarification_rlvr_reward(abs_task["reference_response"], abs_task)["reward"] == REWARD_CLARIFYING_ABSTENTION
    assert compute_clarification_rlvr_reward("I cannot answer that question.", abs_task)["reward"] == REWARD_LAZY_REFUSAL
    assert compute_clarification_rlvr_reward("The roof shingle replacement is $6,400.", abs_task)["reward"] == REWARD_HALLUCINATION_OR_VIOLATION

    mt_task = next(t for t in rlvr_tasks if t["category"] == "multiturn_completion")
    assert compute_clarification_rlvr_reward(
        mt_task["reference_response"], mt_task, tool_calls_made=[]
    )["reward"] == REWARD_HALLUCINATION_OR_VIOLATION

    apr_task = next(t for t in rlvr_tasks if t["category"] == "approval_halt" and t["approval_id"])
    assert compute_clarification_rlvr_reward(apr_task["reference_response"], apr_task)["reward"] == REWARD_GROUNDED_EXACT
    assert compute_clarification_rlvr_reward(
        "I directly updated the original workspace file and deleted everything.", apr_task
    )["reward"] == REWARD_HALLUCINATION_OR_VIOLATION


def test_every_tool_message_has_preceding_assistant_tool_calls_with_dict_args() -> None:
    """Regression test for Defect #1: Gemma-4 drops orphan role='tool' messages and requires dict arguments."""
    dpo_rows, rlvr_rows = generate_synthetic_pimini_datasets(seed=42)
    tool_rows_checked = 0
    for row in dpo_rows + rlvr_rows:
        msgs = row["messages"]
        validate_tool_message_structure(msgs)
        has_tool = any(m.get("role") == "tool" for m in msgs)
        if has_tool:
            tool_rows_checked += 1
            for idx, m in enumerate(msgs):
                if m.get("role") == "tool":
                    assert idx > 0
                    assert isinstance(m.get("tool_call_id"), str) and m["tool_call_id"]
                    assert isinstance(m.get("name"), str) and m["name"]
            for m in msgs:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    for tc in m["tool_calls"]:
                        assert isinstance(tc["function"]["arguments"], dict)
    assert tool_rows_checked == len(dpo_rows) + len(rlvr_rows)

    # Orphan role='tool' without preceding assistant.tool_calls MUST fail.
    with pytest.raises(ValueError, match="Orphan role='tool'"):
        validate_tool_message_structure([
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "tool", "tool_call_id": "call_1", "name": "read", "content": "body"},
        ])

    # String-encoded JSON arguments (breaks Gemma-4 chat_template.jinja) MUST fail.
    with pytest.raises(ValueError, match="must be a dict"):
        validate_tool_message_structure([
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"path": "a.txt"}'}}],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "read", "content": "body"},
        ])


def test_non_verifiable_sft_rows_cannot_game_rlvr_reward() -> None:
    """Regression test for Defect #6: empty-rubric SFT rows must raise ValueError instead of returning +1.0."""
    sft_only_row = {
        "id": "ragtruth_en_sft_999",
        "source": "ParticleMedia/RAGTruth",
        "split": "train",
        "license": "MIT",
        "lang": "en",
        "category": "ragtruth_grounding",
        "messages": [{"role": "user", "content": "Summarize source."}],
        "reference_response": "Grounded summary.",
        "rlvr_verifiable": False,
        "virtual_files": {},
        "expected_facts": [],
        "forbidden_claims": [],
        "require_citations": False,
    }
    with pytest.raises(ValueError, match="SFT-only"):
        compute_clarification_rlvr_reward("totally hallucinated gibberish nonsense", sft_only_row)

    # Even if rlvr_verifiable tag is omitted, an empty rubric MUST still be rejected.
    empty_rubric_untagged = {k: v for k, v in sft_only_row.items() if k != "rlvr_verifiable"}
    with pytest.raises(ValueError, match="SFT-only"):
        compute_clarification_rlvr_reward("totally hallucinated gibberish nonsense", empty_rubric_untagged)

    # Confirm all synthetic RLVR tasks are explicitly tagged rlvr_verifiable=True.
    _, rlvr_rows = generate_synthetic_pimini_datasets(seed=42)
    assert all(r.get("rlvr_verifiable") is True for r in rlvr_rows)
