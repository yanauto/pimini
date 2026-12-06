#!/usr/bin/env python3
"""Stage 3 Multi-Turn Trajectory DPO + RFT (SFT-reg) Trainer for BOTH P0 Dual Flagships.

Supported families (exact GGUF-safe LoRA allowlists reused from Stage 2):
  - `--family qwen4_35b_fp8`:
      * Base: `Qwen/Qwen4-35B-A3B-FP8` (60.18 GB FP8, NEVER 113.65 GB BF16)
      * Modules: EXACT 190 safe dense modules (`select_qwen4_safe_190_modules`) -> 380 tensors -> 43.15 MB F16 GGUF
      * Runtime: `--no-cpu-pin-ple` default on 96 GB G4 (optional `--cpu-pin-ple`), `autocast(bf16)` strictly disabled
  - `--family gemma4_26b_bf16`:
      * Base: `google/gemma-4-26B-A4B-it` in native BF16 strictly (NO 4-bit kbit FP32 MoE expert upcast!)
      * Modules: EXACT 205 safe text modules (`select_gemma4_26b_safe_modules`) -> 410 tensors -> 70.93 MB F16 GGUF
      * Runtime: Strict `assistant(tool_calls)` dict-args -> `tool` turn validation & `<turn|>` close token

Core Stage 3 structural fix vs Stage 2 off-policy single-turn DPO:
  1. Preserves REAL multi-turn thinking blocks (`<think>...</think>` / `<|channel>thought...<channel|>`)
     and structured `tool_calls` using `enable_thinking=True` (zero thinking-mode mismatch!).
  2. Builds an exact token-level `loss_mask`: `1` ONLY on assistant-generated tokens across ALL turns
     (reasoning + tool calls + final reply + turn stop token) and `0` strictly on `system`/`user`/`tool`
     and role-header tokens.
  3. Computes length-normalized multi-turn Trajectory DPO log-ratios (`policy` vs `disable_adapter()` ref)
     plus `sft_reg_weight` RFT/NLL anchor on `chosen` assistant tokens (or pure `rft_sft` mode).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from stage2.gemma4.train_gemma4_lora import (
    ALLOWED_LICENSES,
    EXPECTED_26B_GGUF_TENSOR_COUNT,
    EXPECTED_26B_TEXT_MODULE_COUNT,
    audit_saved_adapter_keys,
    build_lora_config as build_gemma4_lora_config,
    enable_gradient_checkpointing_for_peft as enable_gemma4_gc,
    export_adapter_to_gguf as export_gemma4_gguf,
    select_gemma4_26b_safe_modules,
    validate_gemma4_tool_messages,
    verify_gguf_lora_live as verify_gemma4_gguf_live,
)
from stage2.qwen4.train_qwen4_lora import (
    DEFAULT_BASE_MODEL_ID as QWEN4_DEFAULT_BASE_MODEL,
    DEFAULT_CONVERTER,
    EXPECTED_SAFE_MODULE_COUNT as QWEN4_SAFE_MODULE_COUNT,
    _enable_gradient_checkpointing_for_peft as enable_qwen4_gc,
    _save_verified_peft_adapter as save_qwen4_verified_adapter,
    assert_peft_state_dict_safe as audit_qwen4_adapter_keys,
    build_qwen4_device_map,
    convert_peft_to_gguf_f16 as export_qwen4_gguf,
    select_qwen4_safe_190_modules,
    validate_training_config as validate_qwen4_config,
    verify_live_llama_server_lora as verify_qwen4_gguf_live,
)
from stage2.shared.build_train_data import validate_dataset_source

CST = timezone(timedelta(hours=8))

FAMILY_QWEN4 = "qwen4_35b_fp8"
FAMILY_GEMMA4 = "gemma4_26b_bf16"
SUPPORTED_FAMILIES: tuple[str, ...] = (FAMILY_QWEN4, FAMILY_GEMMA4)

GEMMA4_DEFAULT_BASE_MODEL = "google/gemma-4-26B-A4B-it"
QWEN4_EXPECTED_TENSORS = QWEN4_SAFE_MODULE_COUNT * 2  # 380
GEMMA4_EXPECTED_TENSORS = EXPECTED_26B_GGUF_TENSOR_COUNT  # 410

STAGE3_FORBIDDEN_SOURCES: tuple[str, ...] = (
    "abstentionbench",
    "heldout_test",
    "heldout_hard",
    "calibration.jsonl",
    "calibration_hard",
    "bianbench",
    "bi'anbench",
    "safeagents",
    "ragtruth_test",
    "when2call_test",
    "ifeval",
    "typed-decisions",
    "jevbench",
)
STAGE3_FORBIDDEN_SPLITS: frozenset[str] = frozenset({
    "test",
    "mcq",
    "heldout_test",
    "heldout_hard",
    "calibration",
    "calibration_hard",
    "validation",
    "val",
    "dev",
    "eval",
    "eval_only",
})


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def validate_stage3_family_config(
    *,
    family: str,
    base_model_id: str,
    rank: int,
    lora_alpha: int,
    use_rslora: bool = False,
    use_dora: bool = False,
    bias: str = "none",
    autocast_bf16: bool = False,
    load_in_4bit: bool = False,
    cpu_pin_ple: bool = False,
) -> dict[str, Any]:
    """Enforce strict hardware, precision, and GGUF-LoRA invariants for both Stage 3 flagships."""
    if family not in SUPPORTED_FAMILIES:
        raise ValueError(f"Unsupported family {family!r}; expected one of {SUPPORTED_FAMILIES}")
    if use_rslora or use_dora or bias != "none":
        raise ValueError("Standard LoRA only (use_rslora=False, use_dora=False, bias='none') required for GGUF export.")
    if rank <= 0 or lora_alpha <= 0:
        raise ValueError(f"rank ({rank}) and lora_alpha ({lora_alpha}) must be positive.")

    if family == FAMILY_QWEN4:
        if load_in_4bit:
            raise ValueError("Qwen4-35B-A3B-FP8 must load natively in FP8, never bitsandbytes 4-bit.")
        cfg = validate_qwen4_config(
            base_model_id=base_model_id,
            rank=rank,
            lora_alpha=lora_alpha,
            use_rslora=use_rslora,
            use_dora=use_dora,
            bias=bias,
            add_special_tokens=False,
            autocast_bf16=autocast_bf16,
        )
        return {
            **cfg,
            "family": family,
            "expected_modules": QWEN4_SAFE_MODULE_COUNT,
            "expected_tensors": QWEN4_EXPECTED_TENSORS,
            "cpu_pin_ple": bool(cpu_pin_ple),
            "load_in_4bit": False,
        }

    # Gemma-4-26B-A4B-it: MUST train on native BF16 base (NO 4-bit kbit FP32 MoE expert upcast!).
    if load_in_4bit:
        raise ValueError(
            "Stage 3 hard guardrail: Gemma-4-26B-A4B-it MUST use native BF16 base "
            "(load_in_4bit / prepare_model_for_kbit_training causes FP32 MoE expert upcast OOM)."
        )
    if "gemma-4-26b" not in base_model_id.lower():
        raise ValueError(f"Expected google/gemma-4-26B-A4B-it for {FAMILY_GEMMA4}, got {base_model_id!r}")
    return {
        "family": family,
        "base_model_id": base_model_id,
        "rank": rank,
        "lora_alpha": lora_alpha,
        "use_rslora": False,
        "use_dora": False,
        "bias": "none",
        "autocast_bf16": False,
        "load_in_4bit": False,
        "expected_modules": EXPECTED_26B_TEXT_MODULE_COUNT,
        "expected_tensors": GEMMA4_EXPECTED_TENSORS,
    }


def _normalize_message_args(messages: list[dict[str, Any]], *, max_tool_chars: int = 6000) -> list[dict[str, Any]]:
    """Normalize tool_calls arguments to dicts and bound oversized tool outputs cleanly before rendering."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        m = dict(msg)
        role = str(m.get("role") or "")
        if role == "assistant" and m.get("tool_calls"):
            fixed_tcs: list[dict[str, Any]] = []
            for tc in m["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {"raw": args}
                    except json.JSONDecodeError:
                        fn["arguments"] = {"raw": args}
                elif not isinstance(args, dict):
                    fn["arguments"] = {}
                # Drop auxiliary non-template keys like arguments_json so Jinja only sees standard OpenAI fields.
                fn.pop("arguments_json", None)
                tc_copy["function"] = fn
                fixed_tcs.append(tc_copy)
            m["tool_calls"] = fixed_tcs
        elif role == "tool":
            txt = str(m.get("content") or "")
            if len(txt) > max_tool_chars:
                head = max_tool_chars * 2 // 3
                tail = max_tool_chars - head - 32
                m["content"] = txt[:head] + "\n...[TOOL_OUTPUT_ELIDED]...\n" + txt[-max(16, tail):]
        out.append(m)
    return out


def verify_stage3_dataset_governance(dataset_path: pathlib.Path, *, mode: str = "trajectory_dpo") -> dict[str, Any]:
    """Fail closed on any non-commercial, AbstentionBench, test-split, or malformed tool-turn record."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Stage 3 training dataset not found: {dataset_path}")

    rows_checked = 0
    licenses: dict[str, int] = {}
    sources: dict[str, int] = {}

    for lineno, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        rows_checked += 1

        src_raw = str(row.get("source") or row.get("dataset") or "unknown")
        src_low = src_raw.lower()
        lic = str(row.get("license") or "unknown")
        split = str(row.get("split") or "train").lower()

        try:
            validate_dataset_source(src_raw, split, lic)
        except ValueError as exc:
            raise PermissionError(f"Row {lineno} failed shared governance: {exc}") from exc
        if lic not in ALLOWED_LICENSES:
            raise PermissionError(f"Row {lineno} carries disallowed license {lic!r}")
        if split in STAGE3_FORBIDDEN_SPLITS or split != "train":
            raise PermissionError(f"Row {lineno} uses forbidden split {split!r}")
        for bad in STAGE3_FORBIDDEN_SOURCES:
            if bad in src_low:
                raise PermissionError(f"Row {lineno} references forbidden source {src_raw!r}")

        chosen_msgs = row.get("chosen_messages") or row.get("messages")
        if not isinstance(chosen_msgs, list) or not chosen_msgs:
            raise ValueError(f"Row {lineno} missing non-empty chosen_messages.")
        validate_gemma4_tool_messages(_normalize_message_args(chosen_msgs))
        if not any(m.get("role") == "assistant" for m in chosen_msgs):
            raise ValueError(f"Row {lineno} chosen_messages has zero assistant turns.")

        if mode == "trajectory_dpo":
            rej_msgs = row.get("rejected_messages")
            if not isinstance(rej_msgs, list) or not rej_msgs:
                raise ValueError(f"Row {lineno} missing non-empty rejected_messages for trajectory_dpo.")
            validate_gemma4_tool_messages(_normalize_message_args(rej_msgs))
            if not any(m.get("role") == "assistant" for m in rej_msgs):
                raise ValueError(f"Row {lineno} rejected_messages has zero assistant turns.")

        licenses[lic] = licenses.get(lic, 0) + 1
        sources[src_raw] = sources.get(src_raw, 0) + 1

    if rows_checked == 0:
        raise ValueError(f"Dataset is empty: {dataset_path}")

    return {
        "path": str(dataset_path),
        "mode": mode,
        "rows": rows_checked,
        "licenses": licenses,
        "sources": sources,
    }


def _apply_template_thinking(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
    add_generation_prompt: bool,
) -> str:
    """Call native `apply_chat_template` strictly with `enable_thinking=True` (never False)."""
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("Tokenizer lacks apply_chat_template; refusing fallback formatting.")

    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
        "enable_thinking": True,
    }
    if tools:
        kwargs["tools"] = tools

    try:
        return str(tokenizer.apply_chat_template(messages, **kwargs))
    except TypeError as exc:
        err = str(exc)
        # Gracefully drop optional `tools` only if a custom/test tokenizer signature omits it; never drop enable_thinking silently if supported.
        if "tools" in err and "tools" in kwargs:
            kwargs.pop("tools", None)
            try:
                return str(tokenizer.apply_chat_template(messages, **kwargs))
            except TypeError as exc2:
                if "enable_thinking" in str(exc2):
                    kwargs.pop("enable_thinking", None)
                    return str(tokenizer.apply_chat_template(messages, **kwargs))
                raise
        if "enable_thinking" in err:
            kwargs.pop("enable_thinking", None)
            return str(tokenizer.apply_chat_template(messages, **kwargs))
        raise


def _format_msg_for_template(msg: dict[str, Any], *, family: str, include_thinking: bool) -> dict[str, Any]:
    """Build a single template-ready message dict for Qwen4 or Gemma-4."""
    role = str(msg.get("role") or "")
    out: dict[str, Any] = {"role": role, "content": str(msg.get("content") or "")}
    if role == "assistant":
        reasoning = str(msg.get("reasoning_content") or msg.get("thinking") or "").strip()
        if include_thinking and reasoning:
            if family == FAMILY_GEMMA4:
                out["thinking"] = reasoning
            else:
                out["reasoning_content"] = reasoning
        if msg.get("tool_calls"):
            out["tool_calls"] = msg["tool_calls"]
    elif role == "tool":
        out["tool_call_id"] = str(msg.get("tool_call_id") or "")
        if msg.get("name"):
            out["name"] = str(msg["name"])
    return out


def _strip_role_header_prefix(asst_delta: str, gen_header: str, *, family: str) -> tuple[str, str]:
    """Split an assistant turn's rendered chunk into (prompt_header_mask0, assistant_body_mask1).

    The role header (e.g. `<|im_start|>assistant\\n` or `<|turn>model\\n`) is host-supplied prompt (`mask=0`),
    while everything the assistant generates — including `<think>...</think>` / `<|channel>thought...<channel|>`,
    tool calls, final answer, and stop token (`<|im_end|>` / `<turn|>`) — receives `mask=1`.
    """
    # Identify the pure role-turn header without swallowing `<think>` or `<|channel>thought` into mask=0,
    # so the thinking opener and reasoning tokens are supervised as assistant output.
    think_markers = ("<think>", "<|channel>thought")
    pure_header = gen_header
    for marker in think_markers:
        pos = pure_header.find(marker)
        if pos != -1:
            pure_header = pure_header[:pos]

    if pure_header and asst_delta.startswith(pure_header):
        return pure_header, asst_delta[len(pure_header):]

    # Fallback: match longest common prefix up to the first newline after assistant/model header.
    lcp = 0
    for a, b in zip(gen_header, asst_delta):
        if a != b:
            break
        lcp += 1
    if lcp > 0:
        header = asst_delta[:lcp]
        for marker in think_markers:
            pos = header.find(marker)
            if pos != -1:
                header = header[:pos]
        return header, asst_delta[len(header):]
    return "", asst_delta


def _split_trailing_turn_newline(asst_body: str, *, family: str) -> tuple[str, str]:
    """Keep `<|im_end|>` / `<turn|>` inside assistant mask=1, but put trailing inter-turn `\\n` into mask=0."""
    stop_tok = "<turn|>" if family == FAMILY_GEMMA4 else "<|im_end|>"
    idx = asst_body.rfind(stop_tok)
    if idx != -1:
        end_pos = idx + len(stop_tok)
        return asst_body[:end_pos], asst_body[end_pos:]
    stripped = asst_body.rstrip("\n")
    return stripped, asst_body[len(stripped):]


def _ensure_reasoning_preserved(asst_body: str, reasoning: str, *, family: str) -> str:
    """If a template omitted `reasoning_content`/`thinking` even on the final turn, preserve it natively."""
    r = reasoning.strip()
    if not r:
        return asst_body
    if r in asst_body:
        return asst_body
    if family == FAMILY_GEMMA4:
        if "<|channel>thought" in asst_body:
            # Fill empty `<|channel>thought\n<channel|>` cleanly without doubling tags.
            return asst_body.replace("<|channel>thought\n<channel|>", f"<|channel>thought\n{r}\n<channel|>", 1)
        return f"<|channel>thought\n{r}\n<channel|>{asst_body}"
    # Qwen4
    if "<think>" in asst_body:
        return asst_body.replace("<think>\n</think>", f"<think>\n{r}\n</think>", 1).replace(
            "<think></think>", f"<think>\n{r}\n</think>", 1
        )
    return f"<think>\n{r}\n</think>\n{asst_body}"


def _extract_turn_delta(
    prev_plain: str,
    cur_plain: str,
    *,
    family: str,
    context_label: str,
) -> str:
    """Extract the newly rendered suffix between `prev_plain` and `cur_plain`.

    Handles BOTH strictly monotonic templates and real Qwen4/Gemma-4 Jinja templates that
    prune empty `<think>\\n\\n</think>` / `<|channel>thought\\n<channel|>` from an earlier
    assistant turn as soon as a subsequent user/tool turn shifts `last_query_index`.
    """
    if not prev_plain:
        return cur_plain
    if cur_plain.startswith(prev_plain):
        return cur_plain[len(prev_plain):]

    stop_tok = "<turn|>" if family == FAMILY_GEMMA4 else "<|im_end|>"
    prev_count = prev_plain.count(stop_tok)
    if prev_count > 0 and cur_plain.count(stop_tok) >= prev_count:
        pos = -1
        for _ in range(prev_count):
            pos = cur_plain.find(stop_tok, pos + 1)
            if pos == -1:
                break
        if pos != -1:
            cut = pos + len(stop_tok)
            if prev_plain.endswith("\n") and cut < len(cur_plain) and cur_plain[cut] == "\n":
                cut += 1
            return cur_plain[cut:]

    raise RuntimeError(
        f"Non-monotonic chat template rendering at {context_label}: "
        "cannot align exact loss_mask boundaries safely."
    )


def build_multiturn_segments(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    family: str,
    tools: list[dict[str, Any]] | None = None,
    max_tool_chars: int = 6000,
) -> list[tuple[str, bool]]:
    """Render a multi-turn trajectory into exact `(text_segment, is_assistant)` segments.

    Guarantees:
      - Uses the model's exact native chat template with `enable_thinking=True`.
      - Preserves EVERY assistant turn's real `<think>` / `<|channel>thought` block, even when
        the Jinja template normally prunes thinking from earlier turns in multi-turn histories.
      - Marks `is_assistant=True` ONLY on assistant-generated content (reasoning + tool calls +
        final text + stop token), and `False` strictly on system/user/tool/role-header segments.
    """
    norm_msgs = _normalize_message_args(messages, max_tool_chars=max_tool_chars)
    validate_gemma4_tool_messages(norm_msgs)

    # Render prefixes using stripped-thinking history so incremental slicing stays aligned,
    # while each assistant turn `i` is rendered WITH its own thinking as the final turn.
    stripped_msgs = [_format_msg_for_template(m, family=family, include_thinking=False) for m in norm_msgs]

    segments: list[tuple[str, bool]] = []
    prev_plain = ""
    i = 0
    n = len(norm_msgs)

    while i < n:
        role = str(norm_msgs[i].get("role") or "")
        if role != "assistant":
            # Group contiguous non-assistant turns (e.g. system+user, or parallel tool_1+tool_2 responses)
            # because Gemma-4/Qwen4 Jinja templates wrap parallel tool responses inside a single user block.
            j = i + 1
            while j < n and str(norm_msgs[j].get("role") or "") != "assistant":
                j += 1
            cur_plain = _apply_template_thinking(
                tokenizer,
                stripped_msgs[:j],
                tools=tools,
                add_generation_prompt=False,
            )
            delta = _extract_turn_delta(
                prev_plain, cur_plain, family=family, context_label=f"non-assistant turns [{i}:{j}]"
            )
            if delta:
                segments.append((delta, False))
            prev_plain = cur_plain
            i = j
            continue

        raw_msg = norm_msgs[i]
        # Assistant turn: render generation header + full turn WITH real thinking preserved.
        gen_plain = _apply_template_thinking(
            tokenizer,
            stripped_msgs[:i],
            tools=tools,
            add_generation_prompt=True,
        )
        asst_with_think = _format_msg_for_template(raw_msg, family=family, include_thinking=True)
        cur_with_think = _apply_template_thinking(
            tokenizer,
            [*stripped_msgs[:i], asst_with_think],
            tools=tools,
            add_generation_prompt=False,
        )
        cur_plain = _apply_template_thinking(
            tokenizer,
            stripped_msgs[: i + 1],
            tools=tools,
            add_generation_prompt=False,
        )

        gen_header = _extract_turn_delta(
            prev_plain, gen_plain, family=family, context_label=f"assistant gen header turn {i}"
        )
        asst_delta = _extract_turn_delta(
            prev_plain, cur_with_think, family=family, context_label=f"assistant body turn {i}"
        )
        header_part, body_part = _strip_role_header_prefix(asst_delta, gen_header, family=family)

        reasoning = str(raw_msg.get("reasoning_content") or raw_msg.get("thinking") or "").strip()
        body_part = _ensure_reasoning_preserved(body_part, reasoning, family=family)
        supervised_body, trailing_sep = _split_trailing_turn_newline(body_part, family=family)

        if header_part:
            segments.append((header_part, False))
        if supervised_body:
            segments.append((supervised_body, True))
        if trailing_sep:
            segments.append((trailing_sep, False))

        prev_plain = cur_plain
        i += 1

    return segments


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    if hasattr(tokenizer, "encode"):
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
    out = tokenizer(text, add_special_tokens=False, truncation=False)
    return [int(x) for x in out["input_ids"]]


def _tokenize_segments_once(
    tokenizer: Any,
    segments: list[tuple[str, bool]],
) -> tuple[list[int], list[int], str, bool]:
    """Tokenize rendered segments into aligned `(input_ids, loss_mask, full_text, used_offsets)`."""
    full_text = "".join(seg for seg, _ in segments)
    if not full_text.strip():
        raise ValueError("Rendered multi-turn trajectory is empty.")

    asst_char_spans: list[tuple[int, int]] = []
    cursor = 0
    for seg_text, is_asst in segments:
        nxt = cursor + len(seg_text)
        if is_asst and nxt > cursor:
            asst_char_spans.append((cursor, nxt))
        cursor = nxt

    if not asst_char_spans:
        raise ValueError("Trajectory has zero assistant character spans to supervise.")

    input_ids: list[int] = []
    loss_mask: list[int] = []
    used_offsets = False

    if callable(tokenizer):
        try:
            enc = tokenizer(
                full_text,
                add_special_tokens=False,
                truncation=False,
                return_offsets_mapping=True,
            )
            if "offset_mapping" in enc and enc["offset_mapping"]:
                input_ids = [int(x) for x in enc["input_ids"]]
                offsets = enc["offset_mapping"]
                span_idx = 0
                for tok_s, tok_e in offsets:
                    while span_idx < len(asst_char_spans) and asst_char_spans[span_idx][1] <= tok_s:
                        span_idx += 1
                    is_in_asst = False
                    if span_idx < len(asst_char_spans):
                        sp_s, sp_e = asst_char_spans[span_idx]
                        # Strict containment guarantees no system/user/tool character ever leaks into mask=1.
                        if tok_e > tok_s and tok_s >= sp_s and tok_e <= sp_e:
                            is_in_asst = True
                        elif tok_e == tok_s and sp_s <= tok_s < sp_e:
                            is_in_asst = True
                    loss_mask.append(1 if is_in_asst else 0)
                used_offsets = True
        except (TypeError, NotImplementedError):
            used_offsets = False

    if not used_offsets:
        cum_text = ""
        prev_ids: list[int] = []
        for seg_text, is_asst in segments:
            cum_text += seg_text
            cur_ids = _encode_no_special(tokenizer, cum_text)
            if len(cur_ids) < len(prev_ids):
                seg_ids = _encode_no_special(tokenizer, seg_text)
                input_ids.extend(seg_ids)
                loss_mask.extend([1 if is_asst else 0] * len(seg_ids))
                prev_ids = list(input_ids)
            else:
                new_ids = cur_ids[len(prev_ids):]
                input_ids.extend(new_ids)
                loss_mask.extend([1 if is_asst else 0] * len(new_ids))
                prev_ids = cur_ids

    if len(input_ids) != len(loss_mask):
        raise RuntimeError(f"input_ids ({len(input_ids)}) and loss_mask ({len(loss_mask)}) length mismatch.")
    return input_ids, loss_mask, full_text, used_offsets


def _drop_oldest_middle_tool_exchange(messages: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    """Drop the oldest middle `assistant(tool_calls) + tool...` exchange at exact turn boundaries.

    Never touches leading `[system, user]` (preserving the full `pi 1.8.0` tool schema intact)
    and never drops the final assistant turn. Returns None if no droppable middle exchange exists.
    """
    n = len(messages)
    # Locate the first assistant index and last assistant index.
    asst_indices = [idx for idx, m in enumerate(messages) if m.get("role") == "assistant"]
    if len(asst_indices) < 2:
        return None
    first_asst = asst_indices[0]
    last_asst = asst_indices[-1]
    if first_asst >= last_asst:
        return None

    # Find end of the exchange starting at `first_asst` (assistant + all immediately following tool responses).
    end_idx = first_asst + 1
    while end_idx < last_asst and messages[end_idx].get("role") == "tool":
        end_idx += 1
    if end_idx >= last_asst:
        return None

    # Ensure we only drop a tool-calling exchange so Gemma-4 tool-turn invariants remain strictly valid.
    if not messages[first_asst].get("tool_calls"):
        return None

    compacted = [*messages[:first_asst], *messages[end_idx:]]
    # Defense-in-depth: validate Gemma-4 assistant(tool_calls)->tool pairing stays 100% valid.
    validate_gemma4_tool_messages(compacted)
    return compacted


def tokenize_multiturn_trajectory_with_mask(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    family: str,
    tools: list[dict[str, Any]] | None = None,
    max_seq_len: int = 4096,
    max_tool_chars: int = 6000,
    allow_raw_token_splice: bool = False,
) -> dict[str, Any]:
    """Tokenize a full multi-turn trajectory and return exact aligned `(input_ids, loss_mask)`.

    Structural guards (#166 / #192):
      1. NEVER splice raw `input_ids` through the `system` + `pi 1.8.0` tool schema or mid-tag!
      2. First, progressively middle-elide ONLY `role='tool'` output bodies at message level
         (`max_tool_chars` -> `3000 -> 1500 -> 800 -> 400 -> 200`) so ALL assistant turns survive.
      3. Second, if still over `max_seq_len`, drop oldest middle `assistant(tool_calls)+tool`
         exchanges at exact turn boundaries while keeping `[system, user]` and final assistant turn
         100% intact.
      4. If STILL over `max_seq_len`, mark `exceeds_max_seq_len=True` (so `audit_and_balance_trajectories`
         cleanly skips the outlier rather than corrupting the tool schema with raw token splicing).
    """
    tool_caps = [max_tool_chars]
    for cap in (3000, 1500, 800, 400, 200):
        if cap < max_tool_chars:
            tool_caps.append(cap)

    tool_elided = False
    exchanges_dropped = 0
    chosen_cap = max_tool_chars
    working_msgs = list(messages)
    segments: list[tuple[str, bool]] = []
    input_ids: list[int] = []
    loss_mask: list[int] = []
    full_text = ""
    used_offsets = False

    # Pass 1: Message-level tool-output-only middle-elision (preserves 100% of assistant turns & tool schema).
    for idx_cap, cap in enumerate(tool_caps):
        segments = build_multiturn_segments(
            tokenizer,
            working_msgs,
            family=family,
            tools=tools,
            max_tool_chars=cap,
        )
        input_ids, loss_mask, full_text, used_offsets = _tokenize_segments_once(tokenizer, segments)
        chosen_cap = cap
        if idx_cap > 0:
            tool_elided = True
        if max_seq_len <= 0 or len(input_ids) <= max_seq_len:
            break

    # Pass 2: Exact turn-boundary compaction (drop oldest middle tool exchange cleanly; zero mid-schema splicing!).
    while max_seq_len > 0 and len(input_ids) > max_seq_len:
        smaller = _drop_oldest_middle_tool_exchange(working_msgs)
        if smaller is None:
            break
        working_msgs = smaller
        exchanges_dropped += 1
        segments = build_multiturn_segments(
            tokenizer,
            working_msgs,
            family=family,
            tools=tools,
            max_tool_chars=chosen_cap,
        )
        input_ids, loss_mask, full_text, used_offsets = _tokenize_segments_once(tokenizer, segments)

    exceeds_max_seq_len = max_seq_len > 0 and len(input_ids) > max_seq_len
    truncated = False
    final_assistant_clipped = False

    if exceeds_max_seq_len and allow_raw_token_splice:
        # Only used if caller explicitly opts into raw fallback; still protects full leading non-assistant header.
        truncated = True
        first_asst_tok = next((idx for idx, m in enumerate(loss_mask) if m == 1), 0)
        final_asst_end = len(loss_mask) - 1
        while final_asst_end >= 0 and loss_mask[final_asst_end] == 0:
            final_asst_end -= 1
        final_asst_start = final_asst_end
        while final_asst_start > 0 and loss_mask[final_asst_start - 1] == 1:
            final_asst_start -= 1
        final_asst_tail_needed = len(loss_mask) - max(0, final_asst_start)

        head_keep = min(first_asst_tok, max_seq_len // 2)
        tail_keep = max_seq_len - head_keep
        if final_asst_tail_needed > tail_keep:
            final_assistant_clipped = True
        input_ids = input_ids[:head_keep] + input_ids[-tail_keep:]
        loss_mask = loss_mask[:head_keep] + loss_mask[-tail_keep:]

    asst_tokens = sum(loss_mask)
    if asst_tokens <= 0:
        raise ValueError("Trajectory tokenized to 0 supervised assistant tokens after masking/truncation.")

    return {
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "full_text": full_text,
        "segments": segments,
        "total_tokens": len(input_ids),
        "assistant_tokens": asst_tokens,
        "non_assistant_tokens": len(input_ids) - asst_tokens,
        "assistant_turn_count": sum(1 for _, is_a in segments if is_a),
        "truncated": truncated,
        "exceeds_max_seq_len": exceeds_max_seq_len,
        "tool_elided": tool_elided,
        "exchanges_dropped": exchanges_dropped,
        "effective_tool_cap_chars": chosen_cap,
        "final_assistant_clipped": final_assistant_clipped,
        "used_offset_mapping": used_offsets,
    }


def audit_and_balance_trajectories(
    rows: Sequence[dict[str, Any]],
    *,
    tokenizer: Any | None = None,
    family: str = FAMILY_QWEN4,
    mode: str = "trajectory_dpo",
    max_seq_len: int = 4096,
    max_tool_chars: int = 6000,
    max_track_share: float = 0.35,
    drop_oversized: bool = True,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter oversized/corrupt trajectories cleanly (0 raw token splices), enforce track cap, and audit lengths."""
    filtered_rows: list[dict[str, Any]] = []
    oversized_dropped = 0
    non_monotonic_dropped = 0
    lengths: list[int] = []
    asst_lens: list[int] = []
    tool_elided_n = 0
    exchanges_dropped_n = 0
    raw_spliced_n = 0
    final_clipped_n = 0

    if tokenizer is not None:
        for r in rows:
            tools = r.get("tools") or None
            seqs = [r.get("chosen_messages") or r.get("messages")]
            if mode == "trajectory_dpo" and r.get("rejected_messages"):
                seqs.append(r["rejected_messages"])
            row_ok = True
            row_toks: list[dict[str, Any]] = []
            for msgs in seqs:
                try:
                    t_out = tokenize_multiturn_trajectory_with_mask(
                        tokenizer,
                        msgs,
                        family=family,
                        tools=tools,
                        max_seq_len=max_seq_len,
                        max_tool_chars=max_tool_chars,
                        allow_raw_token_splice=not drop_oversized,
                    )
                except (RuntimeError, ValueError):
                    row_ok = False
                    non_monotonic_dropped += 1
                    break
                if drop_oversized and t_out["exceeds_max_seq_len"]:
                    row_ok = False
                    oversized_dropped += 1
                    break
                row_toks.append(t_out)
            if not row_ok:
                continue
            filtered_rows.append(r)
            for t_out in row_toks:
                lengths.append(t_out["total_tokens"])
                asst_lens.append(t_out["assistant_tokens"])
                if t_out["tool_elided"]:
                    tool_elided_n += 1
                if t_out["exchanges_dropped"] > 0:
                    exchanges_dropped_n += 1
                if t_out["truncated"]:
                    raw_spliced_n += 1
                if t_out["final_assistant_clipped"]:
                    final_clipped_n += 1
    else:
        filtered_rows = list(rows)

    rng = random.Random(seed)
    by_track: dict[str, list[dict[str, Any]]] = {}
    for r in filtered_rows:
        trk = str(r.get("track") or "unknown")
        by_track.setdefault(trk, []).append(r)

    raw_counts = {k: len(v) for k, v in sorted(by_track.items())}
    balanced: list[dict[str, Any]] = []

    # Only enforce per-track cap when >=3 distinct tracks exist (e.g. full 6-track Stage 3 dataset).
    if 0.0 < max_track_share < 1.0 and len(by_track) >= 3:
        pools = {k: list(v) for k, v in sorted(by_track.items())}
        for v in pools.values():
            rng.shuffle(v)
        while True:
            total = sum(len(v) for v in pools.values())
            if total == 0:
                break
            over = [
                (k, len(v))
                for k, v in pools.items()
                if len(v) > max(1, int(math.floor(max_track_share * total)))
            ]
            if not over:
                break
            top_k = max(over, key=lambda kv: kv[1])[0]
            other_total = total - len(pools[top_k])
            allowed = max(1, int(math.floor((max_track_share / (1.0 - max_track_share)) * other_total)))
            if allowed >= len(pools[top_k]):
                break
            pools[top_k] = pools[top_k][:allowed]
        for v in pools.values():
            balanced.extend(v)
        rng.shuffle(balanced)
    else:
        balanced = list(filtered_rows)

    bal_counts: dict[str, int] = {}
    for r in balanced:
        trk = str(r.get("track") or "unknown")
        bal_counts[trk] = bal_counts.get(trk, 0) + 1

    length_stats: dict[str, Any] = {}
    if lengths:
        lengths.sort()
        asst_lens.sort()
        n_seq = len(lengths)
        length_stats = {
            "sequences_audited": n_seq,
            "tokens_p50": lengths[n_seq // 2],
            "tokens_p95": lengths[min(n_seq - 1, int(0.95 * n_seq))],
            "tokens_max": lengths[-1],
            "asst_tokens_p50": asst_lens[n_seq // 2],
            "tool_elided_sequences": tool_elided_n,
            "turn_boundary_compacted_sequences": exchanges_dropped_n,
            "middle_truncated_sequences": raw_spliced_n,
            "oversized_rows_dropped": oversized_dropped,
            "non_monotonic_rows_dropped": non_monotonic_dropped,
            "final_assistant_clipped_sequences": final_clipped_n,
        }

    audit = {
        "rows_before_balance": len(rows),
        "rows_after_filter": len(filtered_rows),
        "rows_after_balance": len(balanced),
        "drop_oversized": drop_oversized,
        "oversized_rows_dropped": oversized_dropped,
        "non_monotonic_rows_dropped": non_monotonic_dropped,
        "max_track_share": max_track_share,
        "raw_track_counts": raw_counts,
        "balanced_track_counts": dict(sorted(bal_counts.items())),
        "max_balanced_track_share": round(
            max(bal_counts.values()) / max(1, len(balanced)), 4
        ) if bal_counts else 0.0,
        "length_stats": length_stats,
    }
    return balanced, audit


def compute_trajectory_dpo_loss_scalars(
    *,
    pol_chosen_mean_lp: float,
    ref_chosen_mean_lp: float,
    pol_rejected_mean_lp: float,
    ref_rejected_mean_lp: float,
    dpo_beta: float = 0.1,
    sft_reg_weight: float = 0.15,
) -> dict[str, float]:
    """Pure-Python reference math for length-normalized Trajectory DPO + chosen RFT/SFT-reg."""
    c_ratio = pol_chosen_mean_lp - ref_chosen_mean_lp
    r_ratio = pol_rejected_mean_lp - ref_rejected_mean_lp
    margin = dpo_beta * (c_ratio - r_ratio)
    # Numerically stable -log(sigmoid(margin)) = log(1 + exp(-margin)).
    if margin >= 0:
        dpo_loss = math.log1p(math.exp(-margin))
    else:
        dpo_loss = -margin + math.log1p(math.exp(margin))
    sft_nll = -pol_chosen_mean_lp
    total = dpo_loss + sft_reg_weight * sft_nll
    return {
        "c_ratio": c_ratio,
        "r_ratio": r_ratio,
        "margin": margin,
        "dpo_loss": dpo_loss,
        "sft_nll": sft_nll,
        "total_loss": total,
    }


def _masked_sequence_mean_logprob(
    model: Any,
    input_ids_list: list[int],
    loss_mask_list: list[int],
    *,
    device: Any,
    disable_autocast: bool,
) -> tuple[Any, int]:
    """Compute differentiable mean log-probability strictly over assistant tokens (`loss_mask == 1`)."""
    import torch
    import torch.nn.functional as F

    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    loss_mask = torch.tensor([loss_mask_list], dtype=torch.float32, device=device)
    device_type = "cuda" if input_ids.is_cuda else "cpu"

    # Keep autocast disabled (required for Qwen4 FP8 on Blackwell sm_120 and clean FP32 loss on Gemma-4 BF16).
    with torch.amp.autocast(device_type=device_type, enabled=not disable_autocast):
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        shift_mask = loss_mask[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        sup_count = shift_mask.sum().clamp_min(1.0)
        mean_lp = (tok_lp * shift_mask).sum() / sup_count
        return mean_lp, int(shift_mask.sum().item())


def _load_model_and_lora(
    *,
    family: str,
    base_model_id: str,
    rank: int,
    lora_alpha: int,
    lora_dropout: float,
    cpu_pin_ple: bool,
    init_adapter: pathlib.Path | None,
) -> tuple[Any, Any, list[str]]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

    if family == FAMILY_QWEN4:
        tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        dev_map = build_qwen4_device_map(cpu_pin_ple=cpu_pin_ple)
        load_kwargs: dict[str, Any] = {
            "device_map": dev_map,
            "torch_dtype": "auto",
            "trust_remote_code": True,
            "use_kernels": False,
        }
        try:
            base_model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs)
        except TypeError:
            load_kwargs.pop("use_kernels", None)
            base_model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs)
        if hasattr(base_model, "use_kernels"):
            base_model.use_kernels = False
        base_model.config.use_cache = False
        enable_qwen4_gc(base_model)

        safe_modules = select_qwen4_safe_190_modules(n for n, _ in base_model.named_modules())
        if init_adapter is not None and init_adapter.is_dir():
            peft_model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
        else:
            lora_cfg = LoraConfig(
                r=rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                bias="none",
                use_rslora=False,
                use_dora=False,
                target_modules=safe_modules,
                task_type="CAUSAL_LM",
            )
            peft_model = get_peft_model(base_model, lora_cfg)
        trainable_keys = [
            n.replace(".default.weight", ".weight")
            for n, p in peft_model.named_parameters()
            if p.requires_grad
        ]
        audit_qwen4_adapter_keys(trainable_keys)
        return peft_model, tokenizer, safe_modules

    # Gemma-4-26B-A4B-it: STRICT native BF16 base (NO load_in_4bit / NO prepare_model_for_kbit_training!).
    processor = AutoProcessor.from_pretrained(base_model_id)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        device_map="auto",
        attn_implementation="sdpa",
        dtype=torch.bfloat16,
    )
    base_model.config.use_cache = False
    enable_gemma4_gc(base_model)

    all_linear_names = [n for n, m in base_model.named_modules() if isinstance(m, torch.nn.Linear)]
    safe_modules = select_gemma4_26b_safe_modules(all_linear_names)

    if init_adapter is not None and init_adapter.is_dir():
        peft_model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
    else:
        lora_cfg = build_gemma4_lora_config(rank=rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        peft_model = get_peft_model(base_model, lora_cfg)
    trainable_keys = [
        n.replace(".default.weight", ".weight")
        for n, p in peft_model.named_parameters()
        if p.requires_grad
    ]
    audit_saved_adapter_keys(trainable_keys)
    return peft_model, tokenizer, safe_modules


def run_trajectory_training(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open

    t0 = time.monotonic()
    family = args.family
    base_model_id = args.base_model_id or (
        QWEN4_DEFAULT_BASE_MODEL if family == FAMILY_QWEN4 else GEMMA4_DEFAULT_BASE_MODEL
    )

    cfg_audit = validate_stage3_family_config(
        family=family,
        base_model_id=base_model_id,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        use_rslora=False,
        use_dora=False,
        bias="none",
        autocast_bf16=False,
        load_in_4bit=False,
        cpu_pin_ple=args.cpu_pin_ple,
    )
    dataset_path = pathlib.Path(args.dataset)
    gov = verify_stage3_dataset_governance(dataset_path, mode=args.mode)
    print(f"[stage3-train] {now_cst_iso()} Governance PASS: {json.dumps(gov)}", flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    rows = [
        json.loads(ln)
        for ln in dataset_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    peft_model, tokenizer, safe_modules = _load_model_and_lora(
        family=family,
        base_model_id=base_model_id,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        cpu_pin_ple=args.cpu_pin_ple,
        init_adapter=pathlib.Path(args.init_adapter) if args.init_adapter else None,
    )
    peft_model.print_trainable_parameters()

    rows, pretrain_audit = audit_and_balance_trajectories(
        rows,
        tokenizer=tokenizer,
        family=family,
        mode=args.mode,
        max_seq_len=args.max_seq_len,
        max_tool_chars=args.max_tool_chars,
        max_track_share=args.max_track_share,
        drop_oversized=args.drop_oversized,
        seed=args.seed,
    )
    print(f"[stage3-train] Pretrain balance & length audit: {json.dumps(pretrain_audit)}", flush=True)
    if not rows:
        raise ValueError("Zero trainable rows remained after oversized/non-monotonic pre-audit filtering.")
    if args.mode == "trajectory_dpo" and args.dpo_beta < 0.5:
        print(
            f"[stage3-train] WARNING: mean-token Trajectory DPO with dpo_beta={args.dpo_beta} (<0.5) "
            "produces weak margins; SimPO-calibrated default is --dpo-beta 2.5 --sft-reg-weight 0.02.",
            flush=True,
        )

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    total_examples = int(math.ceil(len(rows) * args.epochs))
    total_opt_steps = max(1, total_examples // args.grad_accum)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = max(1, int(0.08 * total_opt_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    device = next(peft_model.parameters()).device

    epoch_rows: list[dict[str, Any]] = []
    for ep in range(max(1, int(math.ceil(args.epochs)))):
        copy_r = list(rows)
        random.Random(args.seed + ep).shuffle(copy_r)
        epoch_rows.extend(copy_r)
    epoch_rows = epoch_rows[: total_opt_steps * args.grad_accum]

    out_dir = pathlib.Path(args.out_dir)
    adapter_dir = out_dir / "peft_adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    peft_model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    micro_step = 0
    nan_steps = 0
    skipped_rows = 0
    acc_loss = 0.0
    acc_margin = 0.0
    acc_asst_tokens = 0
    acc_count = 0
    history: list[dict[str, Any]] = []

    for row in epoch_rows:
        if opt_step >= total_opt_steps:
            break
        tools = row.get("tools") or None
        chosen_msgs = row.get("chosen_messages") or row.get("messages")
        c_tok = tokenize_multiturn_trajectory_with_mask(
            tokenizer,
            chosen_msgs,
            family=family,
            tools=tools,
            max_seq_len=args.max_seq_len,
            max_tool_chars=args.max_tool_chars,
            allow_raw_token_splice=not args.drop_oversized,
        )
        if args.drop_oversized and c_tok["exceeds_max_seq_len"]:
            skipped_rows += 1
            continue

        if args.mode == "trajectory_dpo":
            rej_msgs = row["rejected_messages"]
            r_tok = tokenize_multiturn_trajectory_with_mask(
                tokenizer,
                rej_msgs,
                family=family,
                tools=tools,
                max_seq_len=args.max_seq_len,
                max_tool_chars=args.max_tool_chars,
                allow_raw_token_splice=not args.drop_oversized,
            )
            if (args.drop_oversized and r_tok["exceeds_max_seq_len"]) or c_tok["input_ids"] == r_tok["input_ids"]:
                skipped_rows += 1
                continue

            with torch.no_grad(), peft_model.disable_adapter():
                ref_c_lp, _ = _masked_sequence_mean_logprob(
                    peft_model, c_tok["input_ids"], c_tok["loss_mask"], device=device, disable_autocast=True
                )
                ref_r_lp, _ = _masked_sequence_mean_logprob(
                    peft_model, r_tok["input_ids"], r_tok["loss_mask"], device=device, disable_autocast=True
                )

            pol_c_lp, c_sup = _masked_sequence_mean_logprob(
                peft_model, c_tok["input_ids"], c_tok["loss_mask"], device=device, disable_autocast=True
            )
            pol_r_lp, _ = _masked_sequence_mean_logprob(
                peft_model, r_tok["input_ids"], r_tok["loss_mask"], device=device, disable_autocast=True
            )
            c_ratio = pol_c_lp - ref_c_lp
            r_ratio = pol_r_lp - ref_r_lp
            margin = args.dpo_beta * (c_ratio - r_ratio)
            dpo_loss = -F.logsigmoid(margin)
            sft_nll = -pol_c_lp
            loss = dpo_loss + args.sft_reg_weight * sft_nll
            acc_margin += float(margin.detach().item())
            acc_asst_tokens += c_sup
        else:
            pol_c_lp, c_sup = _masked_sequence_mean_logprob(
                peft_model, c_tok["input_ids"], c_tok["loss_mask"], device=device, disable_autocast=True
            )
            loss = -pol_c_lp
            acc_asst_tokens += c_sup

        if not torch.isfinite(loss):
            nan_steps += 1
            optimizer.zero_grad(set_to_none=True)
            continue

        (loss / args.grad_accum).backward()
        acc_loss += float(loss.detach().item())
        acc_count += 1
        micro_step += 1

        if micro_step % args.grad_accum == 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            if not math.isfinite(grad_norm):
                nan_steps += 1
                optimizer.zero_grad(set_to_none=True)
                continue
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1

            rec: dict[str, Any] = {
                "step": opt_step,
                "loss": round(acc_loss / max(1, acc_count), 4),
                "grad_norm": round(grad_norm, 4),
                "lr": round(float(scheduler.get_last_lr()[0]), 8),
                "avg_asst_tokens": round(acc_asst_tokens / max(1, acc_count), 1),
                "elapsed_s": round(time.monotonic() - t0, 1),
            }
            if args.mode == "trajectory_dpo":
                rec["margin"] = round(acc_margin / max(1, acc_count), 4)
            history.append(rec)
            if opt_step == 1 or opt_step % 5 == 0 or opt_step == total_opt_steps:
                print(f"[stage3 step {opt_step:03d}/{total_opt_steps:03d}] {json.dumps(rec)}", flush=True)
            acc_loss = 0.0
            acc_margin = 0.0
            acc_asst_tokens = 0
            acc_count = 0

    if nan_steps > 0:
        raise RuntimeError(f"Aborted: encountered {nan_steps} NaN/Inf steps during Stage 3 training.")

    if family == FAMILY_QWEN4:
        peft_audit = save_qwen4_verified_adapter(
            peft_model, adapter_dir, base_model_id, args.rank, args.lora_alpha
        )
    else:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)
        with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as sf:
            peft_audit = audit_saved_adapter_keys(sf.keys())

    # Free GPU VRAM before GGUF export and live llama-server --lora check.
    del peft_model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gguf_out = out_dir / f"{args.export_name}.gguf"
    if family == FAMILY_QWEN4:
        gguf_info = export_qwen4_gguf(
            base_model_id=base_model_id,
            adapter_dir=adapter_dir,
            out_gguf=gguf_out,
            converter_path=args.converter,
        )
    else:
        gguf_info = export_gemma4_gguf(base_model_id, adapter_dir, gguf_out)

    live_verify: dict[str, Any] = {}
    if args.verify_base_gguf and pathlib.Path(args.verify_base_gguf).is_file():
        if family == FAMILY_QWEN4:
            live_verify = verify_qwen4_gguf_live(
                base_gguf=pathlib.Path(args.verify_base_gguf),
                lora_gguf=gguf_out,
            )
        else:
            live_verify = verify_gemma4_gguf_live(
                pathlib.Path(args.verify_base_gguf),
                gguf_out,
                lora_scale=args.verify_lora_scale,
            )
        if live_verify.get("lora_load_errors"):
            raise RuntimeError(f"Live llama-server --lora load errors: {live_verify['lora_load_errors']}")

    receipt = {
        "schema": "pimini_stage3_trajectory_train_receipt_v1",
        "generated_at_cst": now_cst_iso(),
        "family": family,
        "mode": args.mode,
        "base_model_id": base_model_id,
        "config_audit": cfg_audit,
        "safe_modules_count": len(safe_modules),
        "opt_steps_completed": opt_step,
        "nan_steps": nan_steps,
        "skipped_identical_rows": skipped_rows,
        "dpo_beta": args.dpo_beta if args.mode == "trajectory_dpo" else None,
        "sft_reg_weight": args.sft_reg_weight if args.mode == "trajectory_dpo" else None,
        "lr": args.lr,
        "max_seq_len": args.max_seq_len,
        "max_track_share": args.max_track_share,
        "pretrain_audit": pretrain_audit,
        "dataset_governance": gov,
        "peft_audit": peft_audit,
        "gguf_export": gguf_info,
        "live_verify": live_verify,
        "loss_history_head_tail": history[:5] + history[-5:] if len(history) > 10 else history,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (out_dir / "train_receipt.json").write_text(
        json.dumps(receipt, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("[stage3-train] DONE:", json.dumps({k: v for k, v in receipt.items() if k != "loss_history_head_tail"}, indent=2), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 3 Multi-Turn Trajectory DPO + RFT trainer (Qwen4 190-mod & Gemma-4 205-mod).")
    p.add_argument("--family", choices=SUPPORTED_FAMILIES, required=True)
    p.add_argument("--mode", choices=["trajectory_dpo", "rft_sft"], default="trajectory_dpo")
    p.add_argument("--base-model-id", default=None)
    p.add_argument("--init-adapter", default=None)
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--export-name", default="pimini_stage3_traj_lora_f16")
    p.add_argument("--converter", default=DEFAULT_CONVERTER)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--dpo-beta", type=float, default=2.5, help="SimPO-calibrated beta for mean-token log-ratios (default 2.5).")
    p.add_argument("--sft-reg-weight", type=float, default=0.02, help="Gentle chosen-NLL anchor (default 0.02 so DPO dominates).")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--max-seq-len", type=int, default=4096)
    p.add_argument("--max-tool-chars", type=int, default=6000)
    p.add_argument("--max-track-share", type=float, default=0.35, help="Max share of any single track when >=3 tracks exist (prevents guardrail drift).")
    p.add_argument("--drop-oversized", dest="drop_oversized", action="store_true", default=True, help="Exclude rows still > max_seq_len after clean message-level compaction (0 raw token splices).")
    p.add_argument("--no-drop-oversized", dest="drop_oversized", action="store_false")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--cpu-pin-ple", dest="cpu_pin_ple", action="store_true", default=False)
    p.add_argument("--no-cpu-pin-ple", dest="cpu_pin_ple", action="store_false")
    p.add_argument("--verify-base-gguf", default=None)
    p.add_argument("--verify-lora-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    raise SystemExit(run_trajectory_training(build_parser().parse_args()))
