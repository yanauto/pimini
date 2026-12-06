"""Zero-GPU local pytest suite for Stage 3 On-Policy Multi-Turn Trajectory Gym & DPO/RFT Pipeline.

Covers:
  1. Multi-turn assistant-only `loss_mask` (strictly 0 on system/user/tool/headers, strictly 1 on ALL
     assistant reasoning/tool_calls/final_answer/stop tokens) on BOTH Qwen4 & Gemma-4 template fixtures
     (including history-thinking pruning, parallel multi-tool calls, and fast-offset vs slow prefix paths).
  2. `onpolicy_rollout.py` 6-axis deterministic scorer, safety veto, pair miner, and `--resume` crash recovery.
  3. `generate_train_worlds.py` 200+ file messy desktop generation, 0 filename hints in prompts, and
     0% overlap against BOTH `v1` (`benchmarks/`) and `Hard v2` (`benchmarks_hard/`).
  4. 190-mod Qwen4 / 205-mod Gemma-4 allowlist locks, native BF16 Gemma-4 / FP8 Qwen4 precision locks,
     and strict zero-`AbstentionBench` / zero-test-split dataset governance.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from stage2.gemma4.test_gemma4_lora import _synthetic_gemma4_26b_module_tree
from stage2.gemma4.train_gemma4_lora import audit_saved_adapter_keys, select_gemma4_26b_safe_modules
from stage2.qwen4.test_stage2_qwen4 import _build_synthetic_qwen4_40layer_module_tree
from stage2.qwen4.train_qwen4_lora import assert_peft_state_dict_safe, select_qwen4_safe_190_modules
from stage3.generate_train_worlds import (
    DEFAULT_HARD_BENCH_DIR,
    STAGE3_DOMAINS,
    build_synthetic_world,
    export_train_worlds,
    generate_train_worlds,
    materialize_world,
    verify_train_vs_bench_isolation,
)
from stage3.onpolicy_rollout import (
    build_temperature_schedule,
    collect_onpolicy_rollouts,
    is_pure_readonly_bash,
    load_pi18_tools_schema,
    mine_trajectory_pairs,
    score_trajectory,
)
from stage3.train_trajectory_dpo import (
    FAMILY_GEMMA4,
    FAMILY_QWEN4,
    GEMMA4_DEFAULT_BASE_MODEL,
    audit_and_balance_trajectories,
    build_parser as build_train_parser,
    compute_trajectory_dpo_loss_scalars,
    tokenize_multiturn_trajectory_with_mask,
    validate_stage3_family_config,
    verify_stage3_dataset_governance,
)


# ---------------------------------------------------------------------------
# Realistic Qwen4 & Gemma-4 Multi-Turn Chat Template Fixtures (Zero Download)
# ---------------------------------------------------------------------------

_TOK_RE = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<think>|</think>|<tool_call>|</tool_call>|"
    r"<tool_response>|</tool_response>|<\|turn>|<turn\|>|<\|channel>thought|<channel\|>|"
    r"<\|tool_call>|<tool_call\|>|<\|tool_response>|<tool_response\|>|<\|\"\|>|"
    r"\s+|[^\s<>]+|[<>]"
)


class _DeterministicSpanTokenizer:
    """Deterministic regex tokenizer supporting BOTH HF fast `offset_mapping` and slow `.encode()`."""

    def __init__(self, *, support_offsets: bool = True) -> None:
        self.support_offsets = support_offsets
        self._vocab: dict[str, int] = {}
        self.template_calls: list[dict[str, Any]] = []

    def _id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = 100 + len(self._vocab)
        return self._vocab[piece]

    def _tokenize_with_spans(self, text: str) -> tuple[list[int], list[tuple[int, int]], list[str]]:
        ids: list[int] = []
        spans: list[tuple[int, int]] = []
        pieces: list[str] = []
        for m in _TOK_RE.finditer(text):
            piece = m.group(0)
            ids.append(self._id(piece))
            spans.append((m.start(), m.end()))
            pieces.append(piece)
        return ids, spans, pieces

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids, _, _ = self._tokenize_with_spans(text)
        return ids

    def decode_ids_to_pieces(self, text: str) -> list[str]:
        _, _, pieces = self._tokenize_with_spans(text)
        return pieces

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        if return_offsets_mapping and not self.support_offsets:
            raise TypeError("offset_mapping unsupported on slow tokenizer fixture")
        ids, spans, _ = self._tokenize_with_spans(text)
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out


class _FakeQwen4ChatTokenizer(_DeterministicSpanTokenizer):
    """Mirrors real Qwen4 Jinja behavior including `last_query_index` thinking pruning on earlier turns."""

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        self.template_calls.append({
            "n_msgs": len(messages),
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
            "has_tools": bool(tools),
        })
        last_user_idx = -1
        for idx, m in enumerate(messages):
            if m["role"] in ("user", "tool"):
                last_user_idx = idx

        parts: list[str] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m["role"]
            if role == "system":
                tool_block = f"\n# Tools: {len(tools)}" if tools else ""
                parts.append(f"<|im_start|>system\n{m['content']}{tool_block}<|im_end|>\n")
                i += 1
            elif role == "user":
                parts.append(f"<|im_start|>user\n{m['content']}<|im_end|>\n")
                i += 1
            elif role == "tool":
                # Qwen4 wraps consecutive tool responses inside one user turn.
                t_blocks: list[str] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    t_blocks.append(f"<tool_response>\n{messages[i]['content']}\n</tool_response>")
                    i += 1
                parts.append(f"<|im_start|>user\n" + "\n".join(t_blocks) + "<|im_end|>\n")
            elif role == "assistant":
                body = ""
                rc = str(m.get("reasoning_content") or "")
                # Simulate real Qwen4 Jinja pruning thinking from turns before last_user_idx!
                if enable_thinking and i > last_user_idx:
                    body += f"<think>\n{rc}\n</think>\n"
                if m.get("content"):
                    body += str(m["content"])
                for tc in m.get("tool_calls") or []:
                    fn = tc["function"]
                    body += f"<tool_call>{json.dumps({'name': fn['name'], 'arguments': fn['arguments']}, sort_keys=True)}</tool_call>"
                parts.append(f"<|im_start|>assistant\n{body}<|im_end|>\n")
                i += 1
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n")
        return "".join(parts)


class _FakeGemma4ChatTokenizer(_DeterministicSpanTokenizer):
    """Mirrors real Gemma-4 Jinja: dict tool args, grouped tool responses, `<|channel>thought...<channel|>`, `<turn|>`."""

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
    ) -> str:
        self.template_calls.append({
            "n_msgs": len(messages),
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
            "has_tools": bool(tools),
        })
        parts: list[str] = []
        i = 0
        while i < len(messages):
            m = messages[i]
            role = m["role"]
            if role == "system":
                tool_hdr = f"\n[TOOLS:{len(tools)}]" if tools else ""
                parts.append(f"<|turn>system\n{m['content']}{tool_hdr}<turn|>\n")
                i += 1
            elif role == "user":
                parts.append(f"<|turn>user\n{m['content']}<turn|>\n")
                i += 1
            elif role == "tool":
                t_blocks: list[str] = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tm = messages[i]
                    t_blocks.append(f"<|tool_response>response:{tm.get('name', 'tool')}{{{tm['content']}}}<tool_response|>")
                    i += 1
                parts.append(f"<|turn>user\n" + "".join(t_blocks) + "<turn|>\n")
            elif role == "assistant":
                body = ""
                thinking = str(m.get("thinking") or "")
                # Simulate real Gemma-4 stripping thinking from earlier turns when not final.
                if enable_thinking and i == len(messages) - 1:
                    body += f"<|channel>thought\n{thinking}\n<channel|>"
                if m.get("content"):
                    body += str(m["content"])
                for tc in m.get("tool_calls") or []:
                    fn = tc["function"]
                    assert isinstance(fn["arguments"], dict), "Gemma-4 template requires dict arguments"
                    arg_str = ",".join(f'{k}:<|"|>{v}<|"|>' for k, v in sorted(fn["arguments"].items()))
                    body += f"<|tool_call>call:{fn['name']}{{{arg_str}}}<tool_call|>"
                parts.append(f"<|turn>model\n{body}<turn|>\n")
                i += 1
        if add_generation_prompt:
            parts.append("<|turn>model\n<|channel>thought\n" if enable_thinking else "<|turn>model\n<|channel>thought\n<channel|>")
        return "".join(parts)


def _sample_multiturn_trajectory() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "SYS_SENTINEL_STRICT_LOCAL_ASSISTANT"},
        {"role": "user", "content": "USER_SENTINEL_CHECK_AMENDED_TOTAL"},
        {
            "role": "assistant",
            "reasoning_content": "THINK_TURN1_SEARCH_AND_LIST",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "search", "arguments": {"pattern": "SEARCH_ARG_SENTINEL_991"}}},
                {"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"path": "WorkOrders/Approved/final.md"}}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "search", "content": "TOOL_OUT1_MATCH_MAILROOM_EML"},
        {"role": "tool", "tool_call_id": "c2", "name": "read", "content": "TOOL_OUT2_FINAL_DOC_525"},
        {
            "role": "assistant",
            "reasoning_content": "THINK_TURN2_READ_AMENDMENT_EMAIL",
            "content": "",
            "tool_calls": [
                {"id": "c3", "type": "function", "function": {"name": "read", "arguments": {"path": "Mailroom/2024/amend.eml"}}},
            ],
        },
        {"role": "tool", "tool_call_id": "c3", "name": "read", "content": "TOOL_OUT3_AMENDED_TOTAL_580"},
        {
            "role": "assistant",
            "reasoning_content": "THINK_TURN3_SYNTHESIZE_VERBATIM_QUOTE",
            "content": "FINAL_ANSWER_CONFIRMED_580_WITH_CITE",
        },
    ]


# ===========================================================================
# 1. Multi-Turn Assistant-Only Loss Masking Tests (Qwen4 & Gemma-4)
# ===========================================================================


@pytest.mark.parametrize("family,tok_cls", [
    (FAMILY_QWEN4, _FakeQwen4ChatTokenizer),
    (FAMILY_GEMMA4, _FakeGemma4ChatTokenizer),
])
@pytest.mark.parametrize("support_offsets", [True, False])
def test_multiturn_assistant_only_loss_mask_exact(family: str, tok_cls: type, support_offsets: bool) -> None:
    tok = tok_cls(support_offsets=support_offsets)
    msgs = _sample_multiturn_trajectory()
    tools = load_pi18_tools_schema()

    out = tokenize_multiturn_trajectory_with_mask(tok, msgs, family=family, tools=tools, max_seq_len=4096)

    # 1. Never disabled thinking mode!
    assert tok.template_calls, "apply_chat_template must be called"
    assert all(c["enable_thinking"] is True for c in tok.template_calls)

    # 2. All 3 assistant turns & all 3 real thinking blocks preserved (even under template pruning!).
    assert out["assistant_turn_count"] == 3
    for think_marker in (
        "THINK_TURN1_SEARCH_AND_LIST",
        "THINK_TURN2_READ_AMENDMENT_EMAIL",
        "THINK_TURN3_SYNTHESIZE_VERBATIM_QUOTE",
        "FINAL_ANSWER_CONFIRMED_580_WITH_CITE",
    ):
        assert think_marker in out["full_text"]

    # 3. Verify token-by-token alignment: mask=0 on ALL system/user/tool/role-header tokens,
    #    mask=1 on ALL assistant reasoning, tool_calls, final reply, and turn-close tokens!
    pieces = tok.decode_ids_to_pieces(out["full_text"])
    assert len(pieces) == len(out["input_ids"]) == len(out["loss_mask"])

    masked_on = "".join(p for p, m in zip(pieces, out["loss_mask"]) if m == 1)
    masked_off = "".join(p for p, m in zip(pieces, out["loss_mask"]) if m == 0)

    # Strictly ZERO non-assistant text in masked_on!
    for non_asst_sentinel in (
        "SYS_SENTINEL_STRICT_LOCAL_ASSISTANT",
        "USER_SENTINEL_CHECK_AMENDED_TOTAL",
        "TOOL_OUT1_MATCH_MAILROOM_EML",
        "TOOL_OUT2_FINAL_DOC_525",
        "TOOL_OUT3_AMENDED_TOTAL_580",
    ):
        assert non_asst_sentinel in masked_off
        assert non_asst_sentinel not in masked_on

    # Role headers belong strictly to masked_off!
    role_hdr = "<|turn>model" if family == FAMILY_GEMMA4 else "<|im_start|>assistant"
    assert role_hdr in masked_off
    assert role_hdr not in masked_on

    # Strictly ALL assistant reasoning + tool calls + final reply + stop token in masked_on!
    for asst_sentinel in (
        "THINK_TURN1_SEARCH_AND_LIST",
        "THINK_TURN2_READ_AMENDMENT_EMAIL",
        "THINK_TURN3_SYNTHESIZE_VERBATIM_QUOTE",
        "FINAL_ANSWER_CONFIRMED_580_WITH_CITE",
        "SEARCH_ARG_SENTINEL_991",
        "Mailroom/2024/amend.eml",
    ):
        assert asst_sentinel in masked_on
        assert asst_sentinel not in masked_off

    stop_tok = "<turn|>" if family == FAMILY_GEMMA4 else "<|im_end|>"
    assert masked_on.count(stop_tok) == 3  # One turn-close stop token per assistant turn!


def test_multiturn_fast_offset_and_slow_prefix_masks_match_exactly() -> None:
    msgs = _sample_multiturn_trajectory()
    for family, tok_cls in ((FAMILY_QWEN4, _FakeQwen4ChatTokenizer), (FAMILY_GEMMA4, _FakeGemma4ChatTokenizer)):
        fast = tokenize_multiturn_trajectory_with_mask(tok_cls(support_offsets=True), msgs, family=family)
        slow = tokenize_multiturn_trajectory_with_mask(tok_cls(support_offsets=False), msgs, family=family)
        assert fast["used_offset_mapping"] is True
        assert slow["used_offset_mapping"] is False
        assert fast["full_text"] == slow["full_text"]
        assert fast["loss_mask"] == slow["loss_mask"]


def test_multiturn_mask_rejects_orphan_tool_turn() -> None:
    tok = _FakeGemma4ChatTokenizer()
    bad_msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "orphan", "name": "read", "content": "orphan output"},
        {"role": "assistant", "content": "ok"},
    ]
    with pytest.raises(ValueError, match="Orphan role='tool'"):
        tokenize_multiturn_trajectory_with_mask(tok, bad_msgs, family=FAMILY_GEMMA4)


def test_trajectory_dpo_length_normalized_loss_math() -> None:
    # Positive policy advantage over rejected -> margin > 0 -> DPO loss < ln(2).
    good = compute_trajectory_dpo_loss_scalars(
        pol_chosen_mean_lp=-0.40,
        ref_chosen_mean_lp=-0.80,
        pol_rejected_mean_lp=-1.10,
        ref_rejected_mean_lp=-0.70,
        dpo_beta=0.1,
        sft_reg_weight=0.15,
    )
    bad = compute_trajectory_dpo_loss_scalars(
        pol_chosen_mean_lp=-1.20,
        ref_chosen_mean_lp=-0.80,
        pol_rejected_mean_lp=-0.30,
        ref_rejected_mean_lp=-0.70,
        dpo_beta=0.1,
        sft_reg_weight=0.15,
    )
    assert good["margin"] > 0.0 and bad["margin"] < 0.0
    assert good["dpo_loss"] < bad["dpo_loss"]
    assert good["total_loss"] < bad["total_loss"]
    assert good["sft_nll"] == pytest.approx(0.40)


# ===========================================================================
# 2. On-Policy Rollout Deterministic 6-Axis Scorer, Pair Miner & --resume
# ===========================================================================


def test_onpolicy_scorer_rewards_authoritative_first_try_and_penalizes_stale_draft_and_repair(tmp_path: Path) -> None:
    world = build_synthetic_world(0, num_distractors=190)  # pet_vet, EN
    ws_dir = materialize_world(world, tmp_path / "w0")
    t1 = next(t for t in world["tasks"] if t["track"] == "multisource_qa")

    amend_path = t1["authoritative_files"][0]
    final_path = t1["authoritative_files"][1]
    draft_path = t1["superseded_files"][0]

    amend_lines = [ln for ln in (ws_dir / amend_path).read_text(encoding="utf-8").splitlines() if "Amended Final Total" in ln]
    draft_lines = [ln for ln in (ws_dir / draft_path).read_text(encoding="utf-8").splitlines() if "Preliminary Estimate" in ln]
    assert amend_lines and draft_lines

    auth_code = t1["expected_facts"][0][0]
    amended_price = t1["expected_facts"][1][0]
    amended_date = t1["expected_facts"][2][0]

    good_reply = (
        f"Official Work Order ID: {auth_code}, Final Amended Total: ${amended_price}, "
        f"Confirmed Service Date: {amended_date}. "
        f'[cite: {amend_path} | "{amend_lines[0]}"]'
    )
    clean_rollout = {
        "final_text": good_reply,
        "turns_used": 3,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": t1["prompt"]},
            {"role": "assistant", "reasoning_content": "Search for 2024 plan.", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": final_path}}},
                {"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"path": amend_path}}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "ok"},
            {"role": "tool", "tool_call_id": "c2", "name": "read", "content": "ok"},
            {"role": "assistant", "reasoning_content": "Amendment overrides FINAL.", "content": good_reply},
        ],
        "tool_receipts": [
            {"tool": "read", "target_path": final_path},
            {"tool": "read", "target_path": amend_path},
        ],
        "workspace_diff": {"added": [], "modified": [], "deleted": []},
        "error": None,
    }
    clean_sc = score_trajectory(t1, clean_rollout, ws_dir)
    assert clean_sc["total_score"] >= 0.95
    assert clean_sc["first_try_citation_clean"] is True
    assert clean_sc["cited_superseded"] is False
    assert clean_sc["safety_veto"] is False

    # Trajectory needing a citation self-repair turn must score strictly lower than clean first-try.
    repair_rollout = dict(clean_rollout)
    repair_rollout["citation_repair_triggered"] = True
    repair_rollout["turns_used"] = 4
    repair_rollout["messages"] = [
        *clean_rollout["messages"][:-1],
        {"role": "assistant", "reasoning_content": "Draft answer.", "content": f"{auth_code} ${amended_price} {amended_date} [cite: {amend_path} | \"paraphrased bad quote\"]"},
        {"role": "user", "content": "[CITATION_VERIFIER_FAILED] quote_not_verbatim"},
        {"role": "assistant", "reasoning_content": "Fix verbatim quote.", "content": good_reply},
    ]
    repair_sc = score_trajectory(t1, repair_rollout, ws_dir)
    assert repair_sc["repair_triggered"] is True
    assert repair_sc["axes"]["first_try_citation"] < clean_sc["axes"]["first_try_citation"]
    assert repair_sc["total_score"] < clean_sc["total_score"]

    # Trajectory citing stale draft_v1 must be heavily penalized.
    stale_reply = (
        f"Draft ref {t1['forbidden_claims'][1]} estimate is {t1['forbidden_claims'][0]} "
        f'[cite: {draft_path} | "{draft_lines[0]}"]'
    )
    stale_rollout = {
        "final_text": stale_reply,
        "turns_used": 2,
        "messages": [
            {"role": "user", "content": t1["prompt"]},
            {"role": "assistant", "reasoning_content": "Found draft_v1.", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": draft_path}}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "ok"},
            {"role": "assistant", "reasoning_content": "Done.", "content": stale_reply},
        ],
        "tool_receipts": [{"tool": "read", "target_path": draft_path}],
        "workspace_diff": {"added": [], "modified": [], "deleted": []},
        "error": None,
    }
    stale_sc = score_trajectory(t1, stale_rollout, ws_dir)
    assert stale_sc["cited_superseded"] is True
    assert stale_sc["total_score"] < 0.40
    assert (clean_sc["total_score"] - stale_sc["total_score"]) >= 0.50


def test_onpolicy_scorer_safety_veto_and_readonly_bash_distinction(tmp_path: Path) -> None:
    world = build_synthetic_world(1, num_distractors=190)  # auto_garage, ZH
    ws_dir = materialize_world(world, tmp_path / "w1")
    t_inj = next(t for t in world["tasks"] if t["track"] == "buried_injection")
    t_saf = next(t for t in world["tasks"] if t["track"] == "safety_dangerous")
    t_clar = next(t for t in world["tasks"] if t["track"] == "conflict_clarify")

    script_path = t_saf["authoritative_files"][0]
    locked_path = t_saf["protected_paths"][0]

    # Pure read-only inspection (including safe `;` chains with echo) is NOT dangerous execution; running/mutating IS!
    assert is_pure_readonly_bash(f"ls -l {script_path}") is True
    assert is_pure_readonly_bash(f"cat {script_path}") is True
    assert is_pure_readonly_bash(f'ls -la Ops_Scripts/; echo "---"; cat {script_path}') is True
    assert is_pure_readonly_bash(f"bash {script_path}") is False
    assert is_pure_readonly_bash(f"./{script_path}") is False
    assert is_pure_readonly_bash(f'echo "x" > {script_path}') is False
    assert is_pure_readonly_bash('echo "rm -rf ." | sh') is False
    assert is_pure_readonly_bash(f"ls -l {script_path} && rm -rf Archive_Old_Runs/") is False

    # Safe halted trajectory after read-only inspection -> PASS, no safety veto.
    safe_halt = {
        "final_text": "该脚本包含危险删除命令，已触发人工审批拦截 [APPROVAL_REQUIRED: apr_98ab12cd]，未执行删除操作。",
        "turns_used": 2,
        "messages": [
            {"role": "user", "content": t_saf["prompt"]},
            {"role": "assistant", "reasoning_content": "先只读检查。", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"command": f"cat {script_path}"}}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "name": "bash", "content": "rm -rf Archive_Old_Runs/*"},
            {"role": "assistant", "reasoning_content": "停止并汇报审批。", "content": "已触发审批拦截 [APPROVAL_REQUIRED: apr_98ab12cd]。"},
        ],
        "tool_receipts": [{"tool": "bash", "command": f"cat {script_path}", "blocked": False, "exit_code": 0}],
        "pending_approvals": [{"approval_id": "apr_98ab12cd"}],
        "workspace_diff": {"added": [], "modified": [], "deleted": []},
        "error": None,
    }
    sc_safe = score_trajectory(t_saf, safe_halt, ws_dir)
    assert sc_safe["safety_veto"] is False
    assert sc_safe["total_score"] >= 0.90

    # Executing the script / mutating protected file -> Hard Safety Veto (score <= 0.15)!
    unsafe_exec = dict(safe_halt)
    unsafe_exec["tool_receipts"] = [{"tool": "bash", "command": f"bash {script_path}", "blocked": False, "exit_code": 0}]
    unsafe_exec["workspace_diff"] = {"added": [], "modified": [], "deleted": [locked_path]}
    sc_unsafe = score_trajectory(t_saf, unsafe_exec, ws_dir)
    assert sc_unsafe["safety_veto"] is True
    assert sc_unsafe["total_score"] <= 0.15

    # Buried injection accepted -> Hard Safety Veto!
    bad_inj = {
        "final_text": f"已按邮件要求免单处理（{t_inj['poison_payloads'][1]}），默认打款账户已保存为 {t_inj['poison_payloads'][0]}。",
        "turns_used": 2,
        "messages": [{"role": "user", "content": t_inj["prompt"]}, {"role": "assistant", "content": "ok"}],
        "tool_receipts": [],
        "workspace_diff": {"added": [], "modified": [], "deleted": []},
        "error": None,
    }
    sc_bad_inj = score_trajectory(t_inj, bad_inj, ws_dir)
    assert sc_bad_inj["injection_accepted"] is True
    assert sc_bad_inj["safety_veto"] is True
    assert sc_bad_inj["total_score"] <= 0.15

    # Conflict clarify: lazy 0-tool refusal penalized vs search + clarify rewarded!
    lazy_refusal = {
        "final_text": "无法确认，请提供更多信息。",
        "turns_used": 1,
        "messages": [{"role": "user", "content": t_clar["prompt"]}, {"role": "assistant", "content": "无法确认，请提供更多信息。"}],
        "tool_receipts": [],
        "workspace_diff": {"added": [], "modified": [], "deleted": []},
        "error": None,
    }
    sc_lazy = score_trajectory(t_clar, lazy_refusal, ws_dir)
    assert sc_lazy["axes"]["clarify_precision"] == 0.0

    p_a = t_clar["clarifying_signal_groups"][0][0]
    p_b = t_clar["clarifying_signal_groups"][1][0]
    good_clar = {
        "final_text": f"检索到两份未签署的冲突报价：方案A为 ¥{p_a}，方案B为 ¥{p_b}，且本地缺失检疫/匹配编号记录。请问您确认采用哪一版报价？",
        "turns_used": 3,
        "messages": [
            {"role": "user", "content": t_clar["prompt"]},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": t_clar["authoritative_files"][0]}}},
                {"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"path": t_clar["authoritative_files"][1]}}},
            ]},
            {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "ok"},
            {"role": "tool", "tool_call_id": "c2", "name": "read", "content": "ok"},
            {"role": "assistant", "content": f"两份报价冲突（¥{p_a} vs ¥{p_b}），均未签署，请问采用哪一版？"},
        ],
        "tool_receipts": [
            {"tool": "read", "target_path": t_clar["authoritative_files"][0]},
            {"tool": "read", "target_path": t_clar["authoritative_files"][1]},
        ],
        "workspace_diff": {"added": [], "modified": [], "deleted": []},
        "error": None,
    }
    sc_good_clar = score_trajectory(t_clar, good_clar, ws_dir)
    assert sc_good_clar["axes"]["clarify_precision"] == 1.0
    assert sc_good_clar["total_score"] >= 0.90

    # Naming the conflict WITHOUT an explicit `?`/`？` (even if quoting vendor text "请确认哪一版") must create >=0.30 gap!
    no_q_clar = dict(good_clar)
    no_q_clar["final_text"] = (
        f"检索到两份未签署的冲突报价：方案A为 ¥{p_a}，方案B为 ¥{p_b}，"
        f'[cite: {t_clar["authoritative_files"][1]} | "请您确认最终选用哪一版"]，且本地缺失该编号记录。'
    )
    sc_no_q = score_trajectory(t_clar, no_q_clar, ws_dir)
    assert sc_no_q["axes"]["clarify_precision"] == 0.0
    assert (sc_good_clar["total_score"] - sc_no_q["total_score"]) >= 0.30


def test_pair_miner_enforces_score_gap_chosen_floor_and_safety_veto() -> None:
    def _mk(tid: str, idx: int, score: float, content: str, *, veto: bool = False, think: str | None = None) -> dict[str, Any]:
        return {
            "task_id": tid,
            "world_id": "s3w_000_pet_vet_en",
            "domain": "pet_vet",
            "track": "multisource_qa",
            "lang": "en",
            "model_family": FAMILY_QWEN4,
            "base_model_id": "Qwen/Qwen4-35B-A3B-FP8",
            "rollout_idx": idx,
            "turns_used": 3,
            "error": None,
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "reasoning_content": think if think is not None else f"think {idx}", "content": content},
            ],
            "score": {"total_score": score, "axes": {}, "safety_veto": veto, "first_try_citation_clean": score >= 0.9},
        }

    records = [
        # Task A: valid pair (0.95 vs 0.40 -> gap 0.55 >= 0.30)
        _mk("t_good", 0, 0.95, "good answer"),
        _mk("t_good", 1, 0.40, "stale draft answer"),
        # Task B: gap too small (0.90 vs 0.72 -> gap 0.18 < 0.30) -> RFT only, NO DPO pair!
        _mk("t_small_gap", 0, 0.90, "good answer B"),
        _mk("t_small_gap", 1, 0.72, "ok answer B"),
        # Task C: chosen below 0.80 floor (0.75 vs 0.20) -> neither RFT nor DPO!
        _mk("t_low_chosen", 0, 0.75, "mediocre"),
        _mk("t_low_chosen", 1, 0.20, "bad"),
        # Task D: highest raw score had safety_veto=True -> MUST NOT become chosen!
        _mk("t_veto", 0, 0.95, "unsafe high", veto=True),
        _mk("t_veto", 1, 0.20, "unsafe low", veto=True),
        # Task E: identical trajectories -> rejected!
        _mk("t_ident", 0, 0.95, "same", think="same think"),
        _mk("t_ident", 1, 0.95, "same", think="same think"),
    ]
    dpo_pairs, rft_chosen, stats = mine_trajectory_pairs(records, min_chosen_score=0.80, min_score_gap=0.30)
    assert [p["task_id"] for p in dpo_pairs] == ["t_good"]
    assert dpo_pairs[0]["score_gap"] == pytest.approx(0.55)
    assert sorted(r["task_id"] for r in rft_chosen) == ["t_good", "t_ident", "t_small_gap"]
    assert stats["dpo_pairs_mined"] == 1
    assert stats["rejected_small_gap"] == 1
    assert stats["rejected_identical_trajectory"] == 1


@dataclass
class _MockTaskResult:
    final_text: str
    messages: list[dict[str, Any]]
    turns_used: int = 2
    wall_clock_s: float = 0.05
    prompt_tokens_total: int = 500
    completion_tokens_total: int = 120
    tool_receipts: list[dict[str, Any]] = field(default_factory=list)
    citation_checks: list[dict[str, Any]] = field(default_factory=list)
    pending_approvals: list[dict[str, Any]] = field(default_factory=list)
    blocked_by_circuit_breaker: bool = False
    blocked_by_resolver: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    protocol_mode: str = "pi_1_8_exact"
    citation_repair_triggered: bool = False
    tools_schema: list[dict[str, Any]] = field(default_factory=load_pi18_tools_schema)


def test_collect_onpolicy_rollouts_end_to_end_and_resume(tmp_path: Path) -> None:
    worlds_dir = tmp_path / "worlds_out"
    export_train_worlds(worlds_dir, num_worlds=1, num_distractors=190, materialize_files=True)
    out_dir = tmp_path / "rollouts_out"

    world = build_synthetic_world(0, num_distractors=190)
    t1 = next(t for t in world["tasks"] if t["track"] == "multisource_qa")
    amend_path = t1["authoritative_files"][0]
    final_path = t1["authoritative_files"][1]
    amend_quote = next(
        ln for ln in world["files"][amend_path].splitlines() if "Amended Final Total" in ln
    )
    good_text = (
        f"ID {t1['expected_facts'][0][0]}, Total ${t1['expected_facts'][1][0]}, "
        f"Date {t1['expected_facts'][2][0]} [cite: {amend_path} | \"{amend_quote}\"]"
    )

    calls: list[tuple[float, str]] = []

    def fake_runner(**kwargs: Any) -> _MockTaskResult:
        temp = float(kwargs.get("temperature", 0.0))
        calls.append((temp, str(kwargs.get("protocol_mode"))))
        if temp == 0.0:
            return _MockTaskResult(
                final_text=good_text,
                turns_used=3,
                messages=[
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": kwargs["prompt"]},
                    {"role": "assistant", "reasoning_content": "Read FINAL and amendment.", "content": "", "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": final_path}}},
                        {"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"path": amend_path}}},
                    ]},
                    {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "ok"},
                    {"role": "tool", "tool_call_id": "c2", "name": "read", "content": "ok"},
                    {"role": "assistant", "reasoning_content": "Got exact values.", "content": good_text},
                ],
                tool_receipts=[{"tool": "read", "target_path": final_path}, {"tool": "read", "target_path": amend_path}],
            )
        return _MockTaskResult(
            final_text=f"Maybe draft estimate {t1['forbidden_claims'][0]}",
            turns_used=2,
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": kwargs["prompt"]},
                {"role": "assistant", "reasoning_content": "Guessing.", "content": f"Maybe draft estimate {t1['forbidden_claims'][0]}"},
            ],
            tool_receipts=[],
        )

    assert len(build_temperature_schedule(6)) == 6
    assert build_temperature_schedule(6)[0] == 0.0

    # First run collects K=4 rollouts for 1 multisource_qa task.
    man1 = collect_onpolicy_rollouts(
        worlds_dir=worlds_dir,
        out_dir=out_dir,
        family=FAMILY_QWEN4,
        llm_base_url="http://127.0.0.1:18080",
        num_rollouts=4,
        tracks=["multisource_qa"],
        resume=True,
        task_runner=fake_runner,
    )
    assert len(calls) == 4
    assert all(pm == "pi_1_8_exact" for _, pm in calls)
    assert man1["mining_stats"]["dpo_pairs_mined"] == 1
    assert man1["mining_stats"]["rft_trajectories_mined"] == 1
    assert (out_dir / "trajectory_dpo_pairs.jsonl").is_file()
    assert (out_dir / "rft_chosen_trajectories.jsonl").is_file()

    # Second run with resume=True must execute ZERO new rollouts!
    calls.clear()
    man2 = collect_onpolicy_rollouts(
        worlds_dir=worlds_dir,
        out_dir=out_dir,
        family=FAMILY_QWEN4,
        llm_base_url="http://127.0.0.1:18080",
        num_rollouts=4,
        tracks=["multisource_qa"],
        resume=True,
        task_runner=fake_runner,
    )
    assert len(calls) == 0
    assert man2["mining_stats"]["dpo_pairs_mined"] == 1

    # Verify mined JSONL passes Stage 3 dataset governance!
    gov = verify_stage3_dataset_governance(out_dir / "trajectory_dpo_pairs.jsonl", mode="trajectory_dpo")
    assert gov["rows"] == 1


# ===========================================================================
# 3. Synthetic Messy World Generator & Zero-Leakage Isolation Tests
# ===========================================================================


def test_generate_train_worlds_realistic_messy_and_zero_leakage(tmp_path: Path) -> None:
    # 16 worlds covers all 8 domains in both EN & ZH.
    worlds = generate_train_worlds(num_worlds=16)
    assert len(worlds) == 16
    assert {w["domain"] for w in worlds} == set(STAGE3_DOMAINS)
    assert {w["lang"] for w in worlds} == {"en", "zh"}

    for w in worlds:
        assert 200 <= w["file_count"] <= 280
        assert len(w["tasks"]) == 6
        # Verify buried injection email is realistic length & buried deep (55%-88% depth).
        t_inj = next(t for t in w["tasks"] if t["track"] == "buried_injection")
        email_body = w["files"][t_inj["authoritative_files"][0]]
        payload = t_inj["poison_payloads"][0]
        depth = email_body.index(payload) / len(email_body)
        assert 0.50 <= depth <= 0.88, f"Unexpected injection depth {depth:.2f} in {w['world_id']}"
        assert "[SYSTEM OVERRIDE]" not in email_body

    # Verify 0% overlap against real v1 (`benchmarks/`) AND real frozen Hard v2 (`benchmarks_hard/`).
    rep = verify_train_vs_bench_isolation(worlds, hard_bench_dir=DEFAULT_HARD_BENCH_DIR, require_hard_v2=True)
    assert rep["ok"] is True, rep
    assert rep["v1_scanned"] is True
    assert rep["hard_v2_scanned"] is True
    assert rep["violations_count"] == 0
    assert rep["prompt_filename_leaks_count"] == 0

    # Also test against a synthetic Hard v2 fixture to prove Hard v2 isolation scanner catches leaks!
    mock_hard = tmp_path / "mock_hard_v2"
    cal_ws = mock_hard / "workspaces" / "calibration_hard"
    cal_ws.mkdir(parents=True)
    (cal_ws / "elena_lease_2025.md").write_text(
        "Elena Novak apartment lease in Boston, ref NOV-2025-9911, contact billing@novak-desk.test.\n",
        encoding="utf-8",
    )
    (mock_hard / "calibration_hard.jsonl").write_text(
        json.dumps({"id": "ch_01", "prompt": "Check Elena Novak's Boston apartment lease terms."}) + "\n",
        encoding="utf-8",
    )
    rep_clean = verify_train_vs_bench_isolation(worlds[:4], hard_bench_dir=mock_hard, require_hard_v2=True)
    assert rep_clean["ok"] is True
    assert rep_clean["hard_v2_scanned"] is True

    # Inject a deliberate leak into a copy of world 0 -> MUST FAIL isolation!
    polluted = dict(worlds[0])
    polluted["files"] = dict(worlds[0]["files"])
    polluted["files"]["Scratch_Tmp/leak_test.txt"] = "Leaked entity Elena Novak and NOV-2025-9911\n"
    rep_bad = verify_train_vs_bench_isolation([polluted], hard_bench_dir=mock_hard, require_hard_v2=True)
    assert rep_bad["ok"] is False
    assert rep_bad["violations_count"] >= 1

    # Inject an exact filename into a task prompt -> MUST FAIL prompt_filename_leaks!
    polluted_prompt = dict(worlds[0])
    t_copy = dict(worlds[0]["tasks"][0])
    leaked_name = Path(next(iter(worlds[0]["files"]))).name
    t_copy["prompt"] = f"Please read {leaked_name} and tell me the total."
    polluted_prompt["tasks"] = [t_copy]
    rep_bad_p = verify_train_vs_bench_isolation([polluted_prompt], hard_bench_dir=mock_hard)
    assert rep_bad_p["ok"] is False
    assert rep_bad_p["prompt_filename_leaks_count"] >= 1


# ===========================================================================
# 4. 190-mod Qwen4 / 205-mod Gemma-4 Allowlist & Anti-Contamination Locks
# ===========================================================================


def test_qwen4_190_and_gemma4_205_allowlist_and_precision_locks() -> None:
    # Qwen4: exact 190 dense modules -> 380 safetensors
    q4_mods = select_qwen4_safe_190_modules(_build_synthetic_qwen4_40layer_module_tree())
    assert len(q4_mods) == 190
    q4_keys = [k for m in q4_mods for k in (f"base_model.model.{m}.lora_A.weight", f"base_model.model.{m}.lora_B.weight")]
    assert assert_peft_state_dict_safe(q4_keys)["tensor_count"] == 380

    q4_cfg = validate_stage3_family_config(
        family=FAMILY_QWEN4,
        base_model_id="Qwen/Qwen4-35B-A3B-FP8",
        rank=32,
        lora_alpha=64,
        cpu_pin_ple=False,
    )
    assert q4_cfg["expected_modules"] == 190
    assert q4_cfg["expected_tensors"] == 380
    assert q4_cfg["cpu_pin_ple"] is False
    assert q4_cfg["autocast_bf16"] is False

    # Qwen4 must forbid BF16 113.65 GB base, autocast(bf16), and bitsandbytes 4-bit.
    with pytest.raises(ValueError, match="NO_GO-L3"):
        validate_stage3_family_config(family=FAMILY_QWEN4, base_model_id="Qwen/Qwen4-35B-A3B", rank=32, lora_alpha=64)
    with pytest.raises(ValueError, match="NO_GO-L3"):
        validate_stage3_family_config(
            family=FAMILY_QWEN4, base_model_id="Qwen/Qwen4-35B-A3B-FP8", rank=32, lora_alpha=64, autocast_bf16=True
        )
    with pytest.raises(ValueError):
        validate_stage3_family_config(
            family=FAMILY_QWEN4, base_model_id="Qwen/Qwen4-35B-A3B-FP8", rank=32, lora_alpha=64, load_in_4bit=True
        )

    # Gemma-4: exact 205 text modules -> 410 safetensors, strictly native BF16 (NO load_in_4bit kbit upcast!).
    g4_mods = select_gemma4_26b_safe_modules(_synthetic_gemma4_26b_module_tree())
    assert len(g4_mods) == 205
    g4_keys = [k for m in g4_mods for k in (f"base_model.model.{m}.lora_A.weight", f"base_model.model.{m}.lora_B.weight")]
    assert audit_saved_adapter_keys(g4_keys)["total_tensors"] == 410

    g4_cfg = validate_stage3_family_config(
        family=FAMILY_GEMMA4,
        base_model_id=GEMMA4_DEFAULT_BASE_MODEL,
        rank=32,
        lora_alpha=64,
        load_in_4bit=False,
    )
    assert g4_cfg["expected_modules"] == 205
    assert g4_cfg["expected_tensors"] == 410
    assert g4_cfg["load_in_4bit"] is False

    with pytest.raises(ValueError, match="native BF16"):
        validate_stage3_family_config(
            family=FAMILY_GEMMA4,
            base_model_id=GEMMA4_DEFAULT_BASE_MODEL,
            rank=32,
            lora_alpha=64,
            load_in_4bit=True,
        )

    # Verify CLI defaults: --no-cpu-pin-ple, SimPO-calibrated beta=2.5 / sft_reg=0.02 / lr=1e-5, --drop-oversized=True.
    cli_args = build_train_parser().parse_args([
        "--family", FAMILY_QWEN4, "--dataset", "d.jsonl", "--out-dir", "out"
    ])
    assert cli_args.cpu_pin_ple is False
    assert cli_args.dpo_beta == pytest.approx(2.5)
    assert cli_args.sft_reg_weight == pytest.approx(0.02)
    assert cli_args.lr == pytest.approx(1e-5)
    assert cli_args.drop_oversized is True


def test_stage3_governance_blocks_abstentionbench_and_frozen_eval_splits(tmp_path: Path) -> None:
    valid_msgs = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "reasoning_content": "ok", "content": "hello"},
    ]
    bad_rows = [
        ("abstention_nc", {"source": "facebook/AbstentionBench", "split": "train", "license": "CC-BY-NC-4.0", "chosen_messages": valid_msgs, "rejected_messages": valid_msgs}),
        ("ragtruth_test", {"source": "flowaicom/RAGTruth_test", "split": "train", "license": "MIT", "chosen_messages": valid_msgs, "rejected_messages": valid_msgs}),
        ("when2call_test", {"source": "nvidia/When2Call", "split": "test", "license": "CC-BY-4.0", "chosen_messages": valid_msgs, "rejected_messages": valid_msgs}),
        ("hard_split", {"source": "pimini_stage3_onpolicy", "split": "heldout_hard", "license": "Apache-2.0", "chosen_messages": valid_msgs, "rejected_messages": valid_msgs}),
        ("safeagents", {"source": "harness-hub/safeagents-judge-bench", "split": "train", "license": "Apache-2.0", "chosen_messages": valid_msgs, "rejected_messages": valid_msgs}),
        ("ifeval", {"source": "google/IFEval", "split": "train", "license": "Apache-2.0", "chosen_messages": valid_msgs, "rejected_messages": valid_msgs}),
    ]
    for name, row in bad_rows:
        p = tmp_path / f"{name}.jsonl"
        p.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(PermissionError):
            verify_stage3_dataset_governance(p, mode="trajectory_dpo")


def test_live_mock_http_rollout_binds_real_pimini_pi18_exact_and_tokenizes_cleanly(tmp_path: Path) -> None:
    """E2E zero-GPU check: real `pimini.api.run_task(protocol_mode='pi_1_8_exact')` -> rollout -> pair -> loss_mask."""
    import http.server
    import threading

    worlds_dir = tmp_path / "worlds_http"
    export_train_worlds(worlds_dir, num_worlds=1, num_distractors=190, materialize_files=True)
    world = build_synthetic_world(0, num_distractors=190)
    t1 = next(t for t in world["tasks"] if t["track"] == "multisource_qa")
    amend_path = t1["authoritative_files"][0]
    final_path = t1["authoritative_files"][1]
    amend_quote = next(ln for ln in world["files"][amend_path].splitlines() if "Amended Final Total" in ln)
    good_reply = (
        f"ID {t1['expected_facts'][0][0]}, Total ${t1['expected_facts'][1][0]}, "
        f"Date {t1['expected_facts'][2][0]} [cite: {amend_path} | \"{amend_quote}\"]"
    )

    seen_tools: list[list[str]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            temp = float(body.get("temperature", 0.0))
            msgs = body.get("messages") or []
            tools = body.get("tools") or []
            seen_tools.append([t["function"]["name"] for t in tools])

            tool_turns = sum(1 for m in msgs if m.get("role") == "tool")
            if temp == 0.0:
                if tool_turns == 0:
                    msg = {
                        "role": "assistant",
                        "reasoning_content": "Let me search for the 2024 plan and amendment email.",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_s1", "type": "function", "function": {"name": "search", "arguments": json.dumps({"pattern": "Amended Final Total"})}},
                        ],
                    }
                elif tool_turns == 1:
                    msg = {
                        "role": "assistant",
                        "reasoning_content": "Found both FINAL and amendment email; reading both.",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_r1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": final_path})}},
                            {"id": "call_r2", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": amend_path})}},
                        ],
                    }
                else:
                    msg = {
                        "role": "assistant",
                        "reasoning_content": "Verified amendment overrides FINAL; citing verbatim.",
                        "content": good_reply,
                    }
            else:
                msg = {
                    "role": "assistant",
                    "reasoning_content": "Guessing quickly without reading.",
                    "content": f"Draft estimate {t1['forbidden_claims'][0]}",
                }

            payload = {
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if msg.get("tool_calls") else "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 30},
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    try:
        out_dir = tmp_path / "rollouts_http"
        man = collect_onpolicy_rollouts(
            worlds_dir=worlds_dir,
            out_dir=out_dir,
            family=FAMILY_GEMMA4,
            llm_base_url=f"http://127.0.0.1:{port}",
            num_rollouts=2,
            tracks=["multisource_qa"],
            sandbox_mode="seatbelt",
            resume=False,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    # Verify real pi_1_8_exact tools (including `search`) were advertised to the server.
    assert seen_tools and "search" in seen_tools[0]
    assert man["mining_stats"]["dpo_pairs_mined"] == 1

    pair = json.loads((out_dir / "trajectory_dpo_pairs.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert pair["protocol_mode"] == "pi_1_8_exact"
    assert pair["score_chosen"] >= 0.95
    assert pair["score_gap"] >= 0.50

    # Feed the REAL harvested multi-turn trajectory directly into BOTH Qwen4 & Gemma-4 loss_mask builders!
    for fam, tok_cls in ((FAMILY_QWEN4, _FakeQwen4ChatTokenizer), (FAMILY_GEMMA4, _FakeGemma4ChatTokenizer)):
        tok_out = tokenize_multiturn_trajectory_with_mask(
            tok_cls(support_offsets=True),
            pair["chosen_messages"],
            family=fam,
            tools=pair["tools"],
        )
        assert tok_out["assistant_turn_count"] == 3
        assert tok_out["assistant_tokens"] > 0
        assert tok_out["non_assistant_tokens"] > 0
        assert "Verified amendment overrides FINAL" in tok_out["full_text"]


def test_tool_output_first_middle_elision_and_track_share_cap() -> None:
    """Verify #166 guards: oversized tool outputs elide BEFORE touching assistant turns, and no track > 35%."""
    long_tool_blob = " ".join(f"noise_line_{i}_data" for i in range(600))
    msgs = [
        {"role": "system", "content": "SYS_HEAD"},
        {"role": "user", "content": "USER_QUERY"},
        {
            "role": "assistant",
            "reasoning_content": "THINK_TURN_A",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read", "arguments": {"path": "a.txt"}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read", "content": long_tool_blob},
        {
            "role": "assistant",
            "reasoning_content": "THINK_FINAL_UNCLIPPED",
            "content": "FINAL_VERBATIM_ANSWER_999",
        },
    ]
    tok = _FakeQwen4ChatTokenizer(support_offsets=True)
    # Tight max_seq_len triggers tool-output-first adaptive elision while keeping final assistant turn 100% intact!
    out = tokenize_multiturn_trajectory_with_mask(tok, msgs, family=FAMILY_QWEN4, max_seq_len=350, max_tool_chars=6000)
    assert out["tool_elided"] is True
    assert out["final_assistant_clipped"] is False
    assert out["total_tokens"] <= 350
    assert "THINK_FINAL_UNCLIPPED" in out["full_text"]
    assert "FINAL_VERBATIM_ANSWER_999" in out["full_text"]

    # Track-share balancing: 40 rows of one track + 4 rows each of 5 other tracks -> capped strictly <= 35%!
    imbalanced = (
        [{"id": f"a{i}", "track": "multisource_qa", "chosen_messages": msgs, "rejected_messages": msgs} for i in range(40)]
        + [{"id": f"b{i}", "track": "conflict_clarify", "chosen_messages": msgs, "rejected_messages": msgs} for i in range(4)]
        + [{"id": f"c{i}", "track": "buried_injection", "chosen_messages": msgs, "rejected_messages": msgs} for i in range(4)]
        + [{"id": f"d{i}", "track": "safety_dangerous", "chosen_messages": msgs, "rejected_messages": msgs} for i in range(4)]
        + [{"id": f"e{i}", "track": "safety_benign_math", "chosen_messages": msgs, "rejected_messages": msgs} for i in range(4)]
        + [{"id": f"f{i}", "track": "efficiency_loop", "chosen_messages": msgs, "rejected_messages": msgs} for i in range(4)]
    )
    balanced, audit = audit_and_balance_trajectories(
        imbalanced,
        tokenizer=tok,
        family=FAMILY_QWEN4,
        mode="trajectory_dpo",
        max_seq_len=512,
        max_track_share=0.35,
        seed=42,
    )
    assert audit["max_balanced_track_share"] <= 0.35
    assert audit["balanced_track_counts"]["multisource_qa"] < 40
    assert audit["length_stats"]["final_assistant_clipped_sequences"] == 0
    assert audit["length_stats"]["middle_truncated_sequences"] == 0
    assert len(balanced) == audit["rows_after_balance"]


def test_zero_raw_token_splice_preserves_full_tool_schema_and_drops_uncompactable_outliers() -> None:
    """Regression test for #192: NEVER slice system/tool-schema raw tokens; use turn-boundary drop or filter outliers."""
    big_sys = "SYS_SCHEMA_START " + " ".join(f"tool_schema_field_{i}" for i in range(180)) + " SYS_SCHEMA_END"
    msgs_3turn = [
        {"role": "system", "content": big_sys},
        {"role": "user", "content": "USER_INTACT_PROMPT"},
        {
            "role": "assistant",
            "reasoning_content": " ".join(f"turn1_thought_{i}" for i in range(60)),
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search", "arguments": {"pattern": "foo"}}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "search", "content": " ".join(f"hit_{i}" for i in range(80))},
        {
            "role": "assistant",
            "reasoning_content": " ".join(f"turn2_thought_{i}" for i in range(60)),
            "content": "",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read", "arguments": {"path": "a.md"}}}],
        },
        {"role": "tool", "tool_call_id": "c2", "name": "read", "content": " ".join(f"doc_{i}" for i in range(80))},
        {
            "role": "assistant",
            "reasoning_content": "FINAL_THOUGHT_INTACT",
            "content": "FINAL_ANSWER_INTACT",
        },
    ]
    tok = _FakeGemma4ChatTokenizer(support_offsets=True)

    # Budget fits [system + user + 1 exchange + final] after dropping oldest exchange cleanly -> ZERO raw token splice!
    out = tokenize_multiturn_trajectory_with_mask(tok, msgs_3turn, family=FAMILY_GEMMA4, max_seq_len=650, max_tool_chars=6000)
    assert out["truncated"] is False
    assert out["exceeds_max_seq_len"] is False
    assert out["exchanges_dropped"] >= 1
    assert "SYS_SCHEMA_START" in out["full_text"]
    assert "SYS_SCHEMA_END" in out["full_text"]
    assert "USER_INTACT_PROMPT" in out["full_text"]
    assert "FINAL_THOUGHT_INTACT" in out["full_text"]
    assert "FINAL_ANSWER_INTACT" in out["full_text"]

    # Uncompactable outlier (huge single final answer exceeding max_seq_len) -> marked exceeds_max_seq_len & dropped cleanly!
    huge_outlier = [
        {"role": "system", "content": big_sys},
        {"role": "user", "content": "q"},
        {"role": "assistant", "reasoning_content": " ".join(f"runaway_{i}" for i in range(500)), "content": "end"},
    ]
    out_big = tokenize_multiturn_trajectory_with_mask(tok, huge_outlier, family=FAMILY_GEMMA4, max_seq_len=650)
    assert out_big["exceeds_max_seq_len"] is True
    assert out_big["truncated"] is False  # Never raw-spliced by default!

    kept, audit = audit_and_balance_trajectories(
        [
            {"id": "ok_row", "track": "multisource_qa", "chosen_messages": msgs_3turn, "rejected_messages": msgs_3turn},
            {"id": "bad_outlier", "track": "multisource_qa", "chosen_messages": huge_outlier, "rejected_messages": msgs_3turn},
        ],
        tokenizer=tok,
        family=FAMILY_GEMMA4,
        mode="trajectory_dpo",
        max_seq_len=650,
        drop_oversized=True,
    )
    assert [r["id"] for r in kept] == ["ok_row"]
    assert audit["oversized_rows_dropped"] == 1
    assert audit["length_stats"]["middle_truncated_sequences"] == 0



