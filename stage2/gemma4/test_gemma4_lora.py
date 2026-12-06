"""Zero-GPU local unit tests for EXP-05 Gemma-4-26B LoRA trainer, governance, truncation, and CLI flags."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from stage2.gemma4.build_g2_antila_data import generate_antila_pairs
from stage2.gemma4.train_gemma4_lora import (
    align_completion_to_prompt,
    audit_saved_adapter_keys,
    build_lora_server_args,
    build_prompt_completion_ids,
    compute_clarification_rlvr_reward,
    enable_gradient_checkpointing_for_peft,
    filter_rows_for_mode,
    format_gemma4_prompt,
    select_gemma4_26b_safe_modules,
    validate_gemma4_tool_messages,
    verify_dataset_governance,
)
from stage2.shared.build_train_data import check_zero_leakage, generate_synthetic_pimini_datasets


def _synthetic_gemma4_26b_module_tree() -> list[str]:
    names = [
        "model.language_model.embed_tokens",
        "lm_head",
        "model.multi_modal_projector.linear",
    ]
    for vl in range(27):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            names.append(f"model.vision_tower.encoder.layers.{vl}.self_attn.{proj}")
        for proj in ("fc1", "fc2"):
            names.append(f"model.vision_tower.encoder.layers.{vl}.mlp.{proj}")
    full_layers = {5, 11, 17, 23, 29}
    for layer in range(30):
        for proj in ("q_proj", "k_proj", "o_proj"):
            names.append(f"model.language_model.layers.{layer}.self_attn.{proj}")
        if layer not in full_layers:
            names.append(f"model.language_model.layers.{layer}.self_attn.v_proj")
        for proj in ("gate_proj", "up_proj", "down_proj"):
            names.append(f"model.language_model.layers.{layer}.mlp.{proj}")
        names.append(f"model.language_model.layers.{layer}.router.proj")
        names.append(f"model.language_model.layers.{layer}.experts.gate_up_proj")
        names.append(f"model.language_model.layers.{layer}.experts.down_proj")
    return names


class _FakeGemma4Tokenizer:
    eos_token_id = 1
    unk_token_id = 3

    def __init__(self, *, leak_unclosed_thought: bool = False, fail_template: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.leak_unclosed_thought = leak_unclosed_thought
        self.fail_template = fail_template

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, enable_thinking=True):
        self.calls.append({"messages": messages, "enable_thinking": enable_thinking})
        if self.fail_template:
            raise ValueError("Simulated jinja TemplateError")
        parts = [f"<{m['role']}>{m.get('content', '')}" for m in messages]
        if self.leak_unclosed_thought or enable_thinking:
            return "\n".join(parts) + "\n<|turn>model\n<|channel>thought\n"
        return "\n".join(parts) + "\n<|turn>model\n<|channel>thought\n<channel|>"

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 106 if tok == "<turn|>" else self.unk_token_id

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Word-level deterministic IDs >= 1000 so token counts are exact and predictable.
        return [1000 + (abs(hash(w)) % 50000) for w in text.split()]


def test_select_exact_205_text_modules_zero_forbidden():
    mods = select_gemma4_26b_safe_modules(_synthetic_gemma4_26b_module_tree())
    assert len(mods) == 205
    assert all(m.startswith("model.language_model.layers.") for m in mods)
    assert not any(
        bad in m
        for m in mods
        for bad in ("lm_head", "embed_tokens", "vision_tower", "experts", "router")
    )
    assert sum(m.endswith(".v_proj") for m in mods) == 25
    assert sum(m.endswith(".q_proj") for m in mods) == 30
    assert sum(m.endswith(".mlp.gate_proj") for m in mods) == 30


def test_audit_saved_adapter_keys_strict_410():
    mods = select_gemma4_26b_safe_modules(_synthetic_gemma4_26b_module_tree())
    good_keys = []
    for m in mods:
        good_keys.append(f"base_model.model.{m}.lora_A.weight")
        good_keys.append(f"base_model.model.{m}.lora_B.weight")
    rep = audit_saved_adapter_keys(good_keys)
    assert rep == {"total_tensors": 410, "lora_a_modules": 205, "lora_b_modules": 205}

    with pytest.raises(AssertionError):
        audit_saved_adapter_keys(good_keys + ["base_model.model.lm_head.lora_A.weight"])
    with pytest.raises(AssertionError):
        audit_saved_adapter_keys(good_keys + ["base_model.model.language_model.layers.0.self_attn.q_proj.bias"])
    with pytest.raises(AssertionError):
        audit_saved_adapter_keys(good_keys[:-2])


def test_dataset_governance_blocks_nc_proprietary_and_test_splits(tmp_path: Path):
    good = tmp_path / "good.jsonl"
    good.write_text(
        json.dumps({
            "source": "ParticleMedia/RAGTruth",
            "split": "train",
            "license": "MIT",
            "messages": [{"role": "user", "content": "hi"}],
            "chosen": "ok",
            "rejected": "bad",
        }) + "\n",
        encoding="utf-8",
    )
    assert verify_dataset_governance(good, mode="f_dpo")["rows"] == 1

    for bad_name, row in [
        ("nc", {"source": "facebook/AbstentionBench", "split": "train", "license": "CC-BY-NC-4.0"}),
        ("prop", {"source": "acme/private", "split": "train", "license": "proprietary"}),
        ("test_split", {"source": "nvidia/When2Call", "split": "test", "license": "CC-BY-4.0"}),
        ("cal_split", {"source": "pimini_synthetic_bilingual", "split": "calibration", "license": "Apache-2.0"}),
    ]:
        p = tmp_path / f"{bad_name}.jsonl"
        p.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(PermissionError):
            verify_dataset_governance(p, mode="f_dpo")


def test_format_gemma4_prompt_disables_thinking_and_raises_loudly():
    tok = _FakeGemma4Tokenizer()
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "read a.txt"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.txt"}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "hello"},
    ]
    out = format_gemma4_prompt(tok, msgs)
    assert tok.calls[0]["enable_thinking"] is False
    assert out.endswith("<|channel>thought\n<channel|>")

    with pytest.raises(ValueError):
        format_gemma4_prompt(_FakeGemma4Tokenizer(leak_unclosed_thought=True), msgs)
    with pytest.raises(ValueError):
        format_gemma4_prompt(_FakeGemma4Tokenizer(fail_template=True), msgs)


def test_separate_prompt_completion_truncation_preserves_dpo_completions():
    tok = _FakeGemma4Tokenizer()
    long_prompt = " ".join(f"word{i}" for i in range(1200))
    p_c, c_ids = build_prompt_completion_ids(
        tok, long_prompt, "verified grounded answer with quote", max_seq_len=512, min_completion_tokens=128
    )
    p_r, r_ids = build_prompt_completion_ids(
        tok, long_prompt, "fabricated hallucinated guess", max_seq_len=512, min_completion_tokens=128
    )
    assert p_c == p_r
    assert len(p_c) == 384
    assert c_ids != r_ids
    assert c_ids[-1] == 106 and r_ids[-1] == 106  # Gemma-4 <turn|> close token
    assert len(p_c) + len(c_ids) <= 512


def test_sft_and_dpo_consume_shared_synthetic_records_cleanly(tmp_path: Path):
    dpo_rows, rlvr_rows = generate_synthetic_pimini_datasets(seed=42)
    dpo_path = tmp_path / "f_dpo_pairs.jsonl"
    rlvr_path = tmp_path / "sft_rlvr_tasks.jsonl"
    dpo_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in dpo_rows) + "\n", encoding="utf-8")
    rlvr_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rlvr_rows) + "\n", encoding="utf-8")

    assert verify_dataset_governance(dpo_path, mode="f_dpo")["rows"] == len(dpo_rows)
    assert verify_dataset_governance(rlvr_path, mode="sft")["rows"] == len(rlvr_rows)
    assert verify_dataset_governance(rlvr_path, mode="rlvr")["rlvr_verifiable_rows"] == len(rlvr_rows)

    tok = _FakeGemma4Tokenizer()
    # Every SFT record from build_train_data.py must produce valid prompt + non-empty target reference_response.
    for row in filter_rows_for_mode(rlvr_rows, "sft"):
        prompt_str = format_gemma4_prompt(tok, row["messages"])
        target = str(row.get("reference_response") or "")
        assert target.strip()
        p_ids, c_ids = build_prompt_completion_ids(tok, prompt_str, target, max_seq_len=2048, min_completion_tokens=256)
        assert len(p_ids) > 0 and len(c_ids) >= 2 and c_ids[-1] == 106


def test_enable_gradient_checkpointing_for_peft_both_paths():
    class _ModelWithMethod:
        def __init__(self) -> None:
            self.gc = False
            self.req = False

        def gradient_checkpointing_enable(self, **kwargs) -> None:
            self.gc = True

        def enable_input_require_grads(self) -> None:
            self.req = True

    m1 = _ModelWithMethod()
    enable_gradient_checkpointing_for_peft(m1)
    assert m1.gc and m1.req

    class _Emb:
        def __init__(self) -> None:
            self.hooks = []

        def register_forward_hook(self, fn) -> None:
            self.hooks.append(fn)

    class _ModelFallback:
        def __init__(self) -> None:
            self.emb = _Emb()
            self.gc = False

        def gradient_checkpointing_enable(self) -> None:
            self.gc = True

        def get_input_embeddings(self) -> _Emb:
            return self.emb

    m2 = _ModelFallback()
    enable_gradient_checkpointing_for_peft(m2)
    assert m2.gc and len(m2.emb.hooks) == 1


def test_lora_scaled_single_token_and_rlvr_guards():
    assert build_lora_server_args("/tmp/a.gguf", 1.0) == ["--lora", "/tmp/a.gguf"]
    assert build_lora_server_args("/tmp/a.gguf", 0.75) == ["--lora-scaled", "/tmp/a.gguf:0.7500"]

    with pytest.raises(ValueError):
        compute_clarification_rlvr_reward("arbitrary gibberish", task={"id": "pub_sft", "rlvr_verifiable": False})
    with pytest.raises(ValueError):
        compute_clarification_rlvr_reward("arbitrary gibberish", is_unanswerable=False)


def test_gemma4_tool_message_validator():
    orphan = [{"role": "user", "content": "hi"}, {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "x"}]
    with pytest.raises(ValueError):
        validate_gemma4_tool_messages(orphan)
    str_args = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
    ]
    with pytest.raises(ValueError):
        validate_gemma4_tool_messages(str_args)


def test_g2_antila_pairs_zero_leakage_and_thinking_alignment():
    pairs = generate_antila_pairs()
    assert len(pairs) == 52
    audit = check_zero_leakage(pairs)
    assert audit["ok"] is True, f"Leakage violations: {audit['violations']}"

    tok = _FakeGemma4Tokenizer()
    for p in pairs:
        prompt = format_gemma4_prompt(tok, p["messages"], enable_thinking=True)
        chosen = align_completion_to_prompt(prompt, p["chosen"])
        rejected = align_completion_to_prompt(prompt, p["rejected"])
        assert not chosen.startswith("<|channel>thought\n")
        assert "<channel|>" in chosen
        assert chosen != rejected
