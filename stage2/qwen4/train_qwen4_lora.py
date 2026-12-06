#!/usr/bin/env python3
"""EXP-06 Qwen4-35B-A3B-FP8 190-Module GGUF-Safe Dense LoRA Trainer & Verifier.

Hard safety locks (docs/NO_GO.md L1, L2, L3):
  1. Target EXACTLY 190 unmerged dense modules on Qwen/Qwen4-35B-A3B-FP8:
       - 10 QSA full-attention layers: self_attn.{q_proj, k_proj, v_proj, o_proj} (40)
       - 30 DeltaNet layers:           linear_attn.out_proj                       (30)
       - 40 shared-expert MLPs:        mlp.shared_expert.{gate,up,down}_proj      (120)
     Hard-assert len(matched) == 190 and ZERO in_proj_{qkv,z,a,b}, hc_*, hyper_connection,
     lm_head, embed_tokens, routed mlp.experts, mlp.gate, shared_expert_gate, mtp.*, visual.*, ple.*.
  2. Standard LoRA ONLY (use_rslora=False, use_dora=False, bias="none", zero resized embeddings).
  3. Always train on Qwen/Qwen4-35B-A3B-FP8 (60.18 GB, NEVER 113.65 GB BF16); NEVER enable
     torch.amp.autocast(bfloat16) over FP8 blocks on Blackwell sm_120; optional CPU-pinned PLE
     enables safe execution on both 96 GB G4 and 80 GB A100/H100 under <236 GB disk.
  4. Auto-converts adapter via convert_lora_to_gguf.py --outtype f16 and verifies live
     llama-server --lora loading (0 tensor errors) + 1-prompt generation on UD-IQ3_S.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from stage2.qwen4.run_quant_matrix import (
    COLAB_MAX_DISK_GB,
    DEFAULT_LLAMA_BIN,
    GIB,
    build_qwen4_llama_server_argv,
    wait_health_and_1tok_warmup,
)
from stage2.shared.build_train_data import compute_clarification_rlvr_reward

CST = timezone(timedelta(hours=8))

DEFAULT_BASE_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_CONVERTER = "/content/pimini_env/llama.cpp/convert_lora_to_gguf.py"

# NO_GO-L3: 113.65 GB BF16 Qwen4-35B-A3B exhausts Colab's 236 GB disk.
FORBIDDEN_BASE_MODELS: frozenset[str] = frozenset({
    "qwen/qwen4-35b-a3b",
})

EXPECTED_SAFE_MODULE_COUNT = 190
EXPECTED_FULL_ATTN_COUNT = 40
EXPECTED_DELTANET_OUT_COUNT = 30
EXPECTED_SHARED_EXPERT_COUNT = 120
EXPECTED_NUM_LAYERS = 40

# Anchored strictly to text backbone layers 0..39 so mtp.layers.0.* and model.visual.* can never match.
QWEN4_SAFE_190_RE = re.compile(
    r"^model\.language_model\.layers\.(?P<layer>[0-9]|[1-3][0-9])\."
    r"(?P<proj>self_attn\.(?:q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.out_proj"
    r"|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))$"
)

FORBIDDEN_MODULE_FRAGMENTS: tuple[str, ...] = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "hc_",
    "hyper_connection",
    "lm_head",
    "embed_tokens",
    "mlp.experts",
    "mlp.gate",
    "shared_expert_gate",
    "mtp.",
    "visual.",
    "ple.",
    "indexer",
)

FORBIDDEN_GGUF_LORA_FRAGMENTS: tuple[str, ...] = (
    "attn_qkv_gate",
    "attn_qkv",
    "attn_gate",
    "ssm_beta_alpha",
    "ssm_beta",
    "ssm_alpha",
    "hc_",
    "token_embd",
    "ffn_gate_exps",
    "ffn_up_exps",
    "ffn_down_exps",
    "ffn_gate_inp",
    "ffn_gate_inp_shexp",
)
FORBIDDEN_GGUF_LORA_PREFIXES: tuple[str, ...] = (
    "output.",
    "token_embd.",
)


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def _strip_peft_wrapper(name: str) -> str:
    out = name
    for prefix in ("base_model.model.",):
        if out.startswith(prefix):
            out = out[len(prefix):]
    return out


def validate_selected_qwen4_modules(selected_names: Sequence[str]) -> dict[str, Any]:
    """Hard-assert that a selected module list matches the exact 190-module Qwen4 safe allowlist."""
    cleaned = [_strip_peft_wrapper(n) for n in selected_names]
    if len(cleaned) != len(set(cleaned)):
        raise AssertionError("Duplicate module names found in selected Qwen4 LoRA targets.")

    full_attn_layers: set[int] = set()
    deltanet_layers: set[int] = set()
    shared_expert_layers: set[int] = set()
    counts = {"full_attn": 0, "deltanet_out": 0, "shared_expert": 0}

    for name in cleaned:
        for bad in FORBIDDEN_MODULE_FRAGMENTS:
            if bad in name:
                raise AssertionError(
                    f"NO_GO-L1/L2 violation: forbidden fragment {bad!r} in selected module {name!r}"
                )
        m = QWEN4_SAFE_190_RE.match(name)
        if not m:
            raise AssertionError(
                f"NO_GO-L1 violation: module {name!r} is outside the 190-module Qwen4 safe allowlist."
            )
        layer_idx = int(m.group("layer"))
        proj = m.group("proj")
        if proj.startswith("self_attn."):
            counts["full_attn"] += 1
            full_attn_layers.add(layer_idx)
        elif proj == "linear_attn.out_proj":
            counts["deltanet_out"] += 1
            deltanet_layers.add(layer_idx)
        elif proj.startswith("mlp.shared_expert."):
            counts["shared_expert"] += 1
            shared_expert_layers.add(layer_idx)

    if len(cleaned) != EXPECTED_SAFE_MODULE_COUNT:
        raise AssertionError(
            f"Expected exact {EXPECTED_SAFE_MODULE_COUNT} Qwen4 safe modules, got {len(cleaned)} "
            f"(breakdown={counts})."
        )
    if counts["full_attn"] != EXPECTED_FULL_ATTN_COUNT or len(full_attn_layers) != 10:
        raise AssertionError(
            f"Expected 40 QSA full-attn projections across 10 layers, got {counts['full_attn']} across {sorted(full_attn_layers)}."
        )
    if counts["deltanet_out"] != EXPECTED_DELTANET_OUT_COUNT or len(deltanet_layers) != 30:
        raise AssertionError(
            f"Expected 30 DeltaNet linear_attn.out_proj across 30 layers, got {counts['deltanet_out']} across {len(deltanet_layers)} layers."
        )
    if counts["shared_expert"] != EXPECTED_SHARED_EXPERT_COUNT or len(shared_expert_layers) != EXPECTED_NUM_LAYERS:
        raise AssertionError(
            f"Expected 120 shared_expert projections across 40 layers, got {counts['shared_expert']} across {len(shared_expert_layers)} layers."
        )
    if full_attn_layers & deltanet_layers:
        raise AssertionError(f"Layer overlap between full_attn and deltanet: {sorted(full_attn_layers & deltanet_layers)}")
    if (full_attn_layers | deltanet_layers) != set(range(EXPECTED_NUM_LAYERS)):
        raise AssertionError("Full-attn + DeltaNet layers must partition layers 0..39 exactly.")

    return {
        "total_matched": len(cleaned),
        "full_attn_count": counts["full_attn"],
        "deltanet_out_count": counts["deltanet_out"],
        "shared_expert_count": counts["shared_expert"],
        "full_attn_layers": sorted(full_attn_layers),
        "deltanet_layers": sorted(deltanet_layers),
    }


def select_qwen4_safe_190_modules(module_names: Iterable[str]) -> list[str]:
    """Select and hard-verify the EXACT 190 GGUF-safe dense modules from a Qwen4 module tree."""
    matched: list[str] = []
    seen: set[str] = set()
    for raw in module_names:
        name = _strip_peft_wrapper(raw)
        if name in seen:
            continue
        if QWEN4_SAFE_190_RE.match(name):
            # Defense-in-depth: verify no forbidden substring can slip through.
            for bad in FORBIDDEN_MODULE_FRAGMENTS:
                if bad in name:
                    raise AssertionError(f"Forbidden fragment {bad!r} matched inside {name!r}")
            seen.add(name)
            matched.append(name)

    matched.sort()
    validate_selected_qwen4_modules(matched)
    return matched


def assert_peft_state_dict_safe(tensor_keys: Iterable[str]) -> dict[str, Any]:
    """Assert saved PEFT adapter_model.safetensors has exact 380 A/B tensors and 0 forbidden keys."""
    keys = sorted(tensor_keys)
    a_modules: list[str] = []
    b_modules: list[str] = []
    for k in keys:
        if ".lora_A." in k:
            mod = _strip_peft_wrapper(k.split(".lora_A.")[0])
            a_modules.append(mod)
        elif ".lora_B." in k:
            mod = _strip_peft_wrapper(k.split(".lora_B.")[0])
            b_modules.append(mod)
        else:
            raise AssertionError(
                f"NO_GO-L2 violation: non-LoRA tensor {k!r} found in adapter_model.safetensors "
                "(modules_to_save / bias / embedding deltas are forbidden)."
            )
    if sorted(a_modules) != sorted(b_modules):
        raise AssertionError("Mismatched lora_A and lora_B module sets in adapter_model.safetensors.")
    summary = validate_selected_qwen4_modules(a_modules)
    if len(keys) != EXPECTED_SAFE_MODULE_COUNT * 2:
        raise AssertionError(f"Expected {EXPECTED_SAFE_MODULE_COUNT * 2} LoRA tensors, got {len(keys)}")
    return {"tensor_count": len(keys), **summary}


def validate_gguf_lora_tensors(gguf_tensor_names: Sequence[str]) -> dict[str, Any]:
    """Assert converted GGUF LoRA contains exact 380 tensors and zero merged/forbidden tensors."""
    names = list(gguf_tensor_names)
    for t in names:
        if any(t.startswith(pref) for pref in FORBIDDEN_GGUF_LORA_PREFIXES):
            raise AssertionError(f"NO_GO-L2 violation: forbidden top-level GGUF LoRA tensor {t!r}")
        for bad in FORBIDDEN_GGUF_LORA_FRAGMENTS:
            if bad in t:
                raise AssertionError(f"NO_GO-L1/L2 violation: forbidden GGUF LoRA tensor {t!r} (matched {bad!r})")
    if len(names) != EXPECTED_SAFE_MODULE_COUNT * 2:
        raise AssertionError(
            f"Expected exact {EXPECTED_SAFE_MODULE_COUNT * 2} GGUF LoRA tensors (190 A + 190 B), got {len(names)}"
        )
    a_n = sum(1 for n in names if n.endswith(".lora_a"))
    b_n = sum(1 for n in names if n.endswith(".lora_b"))
    if a_n != EXPECTED_SAFE_MODULE_COUNT or b_n != EXPECTED_SAFE_MODULE_COUNT:
        raise AssertionError(f"Expected 190 lora_a and 190 lora_b tensors, got a={a_n}, b={b_n}")
    return {"gguf_tensor_count": len(names), "lora_a_count": a_n, "lora_b_count": b_n}


def validate_training_config(
    *,
    base_model_id: str,
    rank: int,
    lora_alpha: int,
    use_rslora: bool = False,
    use_dora: bool = False,
    bias: str = "none",
    add_special_tokens: bool = False,
    autocast_bf16: bool = False,
) -> dict[str, Any]:
    """Enforce NO_GO-L2 and NO_GO-L3 invariants before downloading or allocating GPU memory."""
    norm_id = base_model_id.strip().lower()
    if norm_id in FORBIDDEN_BASE_MODELS or (
        "qwen4-35b-a3b" in norm_id and "fp8" not in norm_id
    ):
        raise ValueError(
            f"NO_GO-L3: Refusing BF16 base model '{base_model_id}' (113.65 GB exceeds 236 GB Colab disk). "
            f"Use '{DEFAULT_BASE_MODEL_ID}' (60.18 GB FP8) instead."
        )
    if use_rslora:
        raise ValueError("NO_GO-L2: use_rslora=True is forbidden for llama.cpp GGUF LoRA export.")
    if use_dora:
        raise ValueError("NO_GO-L2: use_dora=True is forbidden for llama.cpp GGUF LoRA export.")
    if bias != "none":
        raise ValueError(f"NO_GO-L2: bias={bias!r} is forbidden; must be 'none'.")
    if add_special_tokens:
        raise ValueError("NO_GO-L2: Adding special tokens / resizing embeddings breaks convert_lora_to_gguf.py.")
    if autocast_bf16:
        raise ValueError("NO_GO-L3: torch.amp.autocast(bfloat16) breaks FP8 blocks on Blackwell sm_120.")
    if rank <= 0 or lora_alpha <= 0:
        raise ValueError(f"rank ({rank}) and lora_alpha ({lora_alpha}) must be positive.")

    return {
        "base_model_id": base_model_id,
        "rank": rank,
        "lora_alpha": lora_alpha,
        "use_rslora": False,
        "use_dora": False,
        "bias": "none",
        "add_special_tokens": False,
        "autocast_bf16": False,
        "target_modules_regex": QWEN4_SAFE_190_RE.pattern,
        "safe_module_count": EXPECTED_SAFE_MODULE_COUNT,
    }


def build_qwen4_device_map(
    module_names: Sequence[str] | None = None,
    *,
    cpu_pin_ple: bool = True,
    gpu_index: int = 0,
    num_layers: int = EXPECTED_NUM_LAYERS,
) -> dict[str, int | str]:
    """Build exact Qwen4-35B-A3B accelerate device_map pinning PLE/ViT/MTP to CPU when requested."""
    if not cpu_pin_ple:
        return {"": gpu_index}

    dev_map: dict[str, int | str] = {
        "model.language_model.embed_tokens": gpu_index,
        "model.language_model.rotary_emb": gpu_index,
        "model.language_model.hyper_connection_mixer": gpu_index,
        "lm_head": gpu_index,
        "model.visual": "cpu",
    }
    if module_names and any(m == "mtp" or m.startswith("mtp.") for m in module_names):
        dev_map["mtp"] = "cpu"

    # Verified from Qwen/Qwen4-35B-A3B-FP8 index: layer 1 hosts the 20.48B PLE table (`layers.1.ple`).
    ple_layers: set[int] = {1}
    if module_names:
        for m in module_names:
            match = re.match(r"^model\.language_model\.layers\.(\d+)\.ple(?:\.|$)", m)
            if match:
                ple_layers.add(int(match.group(1)))

    for i in range(num_layers):
        prefix = f"model.language_model.layers.{i}"
        if i in ple_layers:
            # Map exact verified children of PLE-hosting layers so only `.ple` resides on CPU.
            dev_map[f"{prefix}.ple"] = "cpu"
            attn_sub = "self_attn" if ((i + 1) % 4 == 0) else "linear_attn"
            dev_map[f"{prefix}.{attn_sub}"] = gpu_index
            dev_map[f"{prefix}.mlp"] = gpu_index
            dev_map[f"{prefix}.attn_hyper_connection"] = gpu_index
            dev_map[f"{prefix}.mlp_hyper_connection"] = gpu_index
        else:
            dev_map[prefix] = gpu_index
    return dev_map


def plan_qwen4_training_disk_budget(
    *,
    include_iq3s_verify_gguf: bool = True,
    checkpoint_gib: float = 2.0,
    overhead_gib: float = 10.0,
    max_vm_disk_gb: float = COLAB_MAX_DISK_GB,
) -> dict[str, Any]:
    """Verify Qwen4-35B-A3B-FP8 training + live UD-IQ3_S verification stays well under 236 GB."""
    fp8_base_gib = 60_165_780_266 / GIB
    iq3s_gguf_gib = (18_288_935_008 + 11_520_258_240) / GIB if include_iq3s_verify_gguf else 0.0
    peak_gib = fp8_base_gib + iq3s_gguf_gib + checkpoint_gib + overhead_gib
    return {
        "fp8_base_gib": round(fp8_base_gib, 2),
        "iq3s_verify_gguf_gib": round(iq3s_gguf_gib, 2),
        "checkpoint_gib": round(checkpoint_gib, 2),
        "overhead_gib": round(overhead_gib, 2),
        "peak_total_gib": round(peak_gib, 2),
        "within_exp06_200gb_killgate": peak_gib < 200.0,
        "within_colab_236gb_limit": peak_gib < max_vm_disk_gb,
    }


def _check_disk_headroom(work_dir: pathlib.Path, min_free_gib: float = 25.0) -> dict[str, float]:
    work_dir.mkdir(parents=True, exist_ok=True)
    u = shutil.disk_usage(work_dir)
    free_gib = u.free / GIB
    used_gib = u.used / GIB
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Insufficient disk on {work_dir}: free={free_gib:.2f} GiB < required={min_free_gib:.2f} GiB"
        )
    return {"free_gib": round(free_gib, 2), "used_gib": round(used_gib, 2)}


def _format_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    assistant_thinking_prefix: str | None = None,
    supervise_thinking: bool = False,
) -> str:
    """Render chat prompt via tokenizer template; supports closed-think, prefix, or full-think trajectory."""
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("Tokenizer lacks apply_chat_template; refusing silent fallback formatting.")
    if supervise_thinking and assistant_thinking_prefix is not None:
        raise ValueError("supervise_thinking and assistant_thinking_prefix are mutually exclusive.")
    if supervise_thinking:
        # Full-trajectory reasoning F-DPO/RPO: caller guarantees completions close </think> before final JSON.
        prompt = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
        if not prompt.rstrip().endswith("<think>"):
            prompt = prompt + "<think>"
        return prompt
    if assistant_thinking_prefix is not None:
        # On-policy thinking-matched DPO: keep real <think>{reasoning}</think> prefix before JSON/answer supervision.
        prompt = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
        )
        if not prompt.rstrip().endswith("<think>"):
            prompt = prompt + "<think>"
        return f"{prompt}{assistant_thinking_prefix}</think>"
    try:
        # Qwen4's encoding_qwen4.py appends an unclosed <think> tag unless enable_thinking=False.
        prompt = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError as exc:
        if "enable_thinking" not in str(exc):
            raise
        prompt = str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    if prompt.rstrip().endswith("<think>"):
        raise RuntimeError(
            "Chat template ended with an unclosed '<think>' tag; "
            "training completions would be trapped inside reasoning instead of final content."
        )
    return prompt


def build_prompt_completion_ids(
    tokenizer: Any,
    prompt_str: str,
    completion_str: str,
    *,
    max_seq_len: int = 2048,
    min_completion_tokens: int = 256,
) -> tuple[list[int], int]:
    """Tokenize prompt and completion separately so long prompts never truncate away completions."""
    if max_seq_len < 16:
        raise ValueError(f"max_seq_len must be >= 16, got {max_seq_len}")
    reserve = min(max(1, min_completion_tokens), max_seq_len // 2)
    prompt_budget = max(1, max_seq_len - reserve)
    prompt_ids = list(
        tokenizer(
            prompt_str,
            add_special_tokens=False,
            truncation=False,
        )["input_ids"]
    )
    if len(prompt_ids) > prompt_budget:
        # Middle-elide oversized contexts so system instructions and trailing assistant/<think> boundaries survive.
        head = prompt_budget // 3
        tail = prompt_budget - head
        prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]
    eos_id = getattr(tokenizer, "eos_token_id", None)
    comp_budget = max(1, max_seq_len - len(prompt_ids))
    if eos_id is not None:
        comp_ids = list(
            tokenizer(
                str(completion_str),
                add_special_tokens=False,
                truncation=True,
                max_length=max(1, comp_budget - 1),
            )["input_ids"]
        )
        if not comp_ids:
            raise ValueError("Completion tokenized to 0 tokens; refusing empty supervision target.")
        if comp_ids[-1] != int(eos_id) and len(comp_ids) < comp_budget:
            comp_ids.append(int(eos_id))
    else:
        eos = getattr(tokenizer, "eos_token", None) or ""
        comp_ids = list(
            tokenizer(
                str(completion_str) + eos,
                add_special_tokens=False,
                truncation=True,
                max_length=comp_budget,
            )["input_ids"]
        )
        if not comp_ids:
            raise ValueError("Completion tokenized to 0 tokens; refusing empty supervision target.")
    return prompt_ids + comp_ids, len(prompt_ids)


def _enable_gradient_checkpointing_for_peft(model: Any) -> str:
    """Enable gradient checkpointing AND input grad flow so frozen-base PEFT LoRA gets non-zero grads."""
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
        return "enable_input_require_grads"
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "register_forward_hook"):
            def _make_inputs_require_grad(_module: Any, _inputs: Any, output: Any) -> Any:
                if hasattr(output, "requires_grad_"):
                    output.requires_grad_(True)
                return output

            emb.register_forward_hook(_make_inputs_require_grad)
            return "embedding_forward_hook"
    raise RuntimeError("Model exposes neither enable_input_require_grads() nor get_input_embeddings().")


def filter_rows_for_training_mode(rows: Sequence[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    """Filter dataset rows strictly to valid supervision targets for the active training mode."""
    if mode == "rlvr_grpo":
        valid = [r for r in rows if r.get("rlvr_verifiable") is True]
        if not valid:
            raise ValueError(
                "No rlvr_verifiable=True rows available for rlvr_grpo (SFT-only empty-rubric rows are barred)."
            )
        return valid
    if mode == "f_dpo":
        valid = [r for r in rows if str(r.get("chosen") or "").strip() and str(r.get("rejected") or "").strip()]
        if not valid:
            raise ValueError("No valid (chosen, rejected) preference pairs available for f_dpo.")
        return valid
    valid = [r for r in rows if str(r.get("reference_response") or r.get("chosen") or "").strip()]
    if not valid:
        raise ValueError(f"No valid supervision rows available for mode={mode!r}.")
    return valid


def _sequence_logprob_sum(
    model: Any,
    input_ids: Any,
    prompt_len: int,
) -> tuple[Any, Any]:
    """Compute summed token log-prob and mean NLL strictly on completion tokens (no bf16 autocast)."""
    import torch
    import torch.nn.functional as F

    # Explicitly disable CUDA autocast so FP8 grouped GEMMs on sm_120 never get cast to bf16.
    device_type = "cuda" if input_ids.is_cuda else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        out = model(input_ids=input_ids, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = input_ids[:, 1:]
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)

        mask = torch.zeros_like(tok_lp, dtype=torch.float32)
        start = max(0, prompt_len - 1)
        mask[:, start:] = 1.0
        comp_tokens = mask.sum().clamp_min(1.0)
        lp_sum = (tok_lp * mask).sum(dim=-1)
        nll_mean = -(lp_sum / comp_tokens)
        return lp_sum.squeeze(0), nll_mean.squeeze(0)


def convert_peft_to_gguf_f16(
    *,
    base_model_id: str,
    adapter_dir: pathlib.Path,
    out_gguf: pathlib.Path,
    converter_path: str = DEFAULT_CONVERTER,
) -> dict[str, Any]:
    """Audit PEFT safetensors, convert to F16 GGUF LoRA, and verify exact 380 GGUF tensors."""
    from safetensors import safe_open

    sf_path = adapter_dir / "adapter_model.safetensors"
    if not sf_path.is_file():
        raise FileNotFoundError(f"Missing PEFT safetensors at {sf_path}")
    with safe_open(str(sf_path), framework="pt") as fh:
        peft_audit = assert_peft_state_dict_safe(fh.keys())

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        converter_path,
        "--base-model-id", base_model_id,
        "--outfile", str(out_gguf),
        "--outtype", "f16",
        str(adapter_dir),
    ]
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = round(time.monotonic() - t0, 2)
    if res.returncode != 0:
        raise RuntimeError(
            f"convert_lora_to_gguf.py failed (rc={res.returncode}):\n"
            f"STDOUT:\n{res.stdout[-2000:]}\nSTDERR:\n{res.stderr[-2000:]}"
        )

    from gguf import GGUFReader

    reader = GGUFReader(str(out_gguf))
    tensor_names = [t.name for t in reader.tensors]
    gguf_audit = validate_gguf_lora_tensors(tensor_names)
    return {
        "convert_elapsed_s": elapsed,
        "gguf_path": str(out_gguf),
        "gguf_size_mb": round(out_gguf.stat().st_size / (1024**2), 2),
        "peft_audit": peft_audit,
        "gguf_audit": gguf_audit,
        "sample_gguf_tensors": tensor_names[:6] + tensor_names[-6:],
    }


def verify_live_llama_server_lora(
    *,
    base_gguf: pathlib.Path,
    lora_gguf: pathlib.Path,
    port: int = 18098,
    llama_bin: str = DEFAULT_LLAMA_BIN,
) -> dict[str, Any]:
    """Load F16 GGUF LoRA onto live Qwen4 GGUF via llama-server --lora and run 1-prompt sanity check."""
    log_path = lora_gguf.parent / "llama_server_qwen4_lora_verify.log"
    cmd = build_qwen4_llama_server_argv(
        base_gguf,
        port=port,
        ctx_size=8192,
        reasoning_budget=128,
        lora_path=lora_gguf,
        llama_bin=llama_bin,
    )
    log_fh = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        warmup = wait_health_and_1tok_warmup(proc, port, log_path, "qwen4-lora-verify", timeout_s=240.0)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/lora-adapters", timeout=10.0) as r:
            adapters = json.loads(r.read().decode("utf-8"))

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "qwen4-lora-verify",
                "messages": [{"role": "user", "content": "What is 7 * 8? Reply with the number only."}],
                "temperature": 0.0,
                "max_tokens": 64,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120.0) as r:
            chat_resp = json.loads(r.read().decode("utf-8"))

        # Probe native Qwen4 structured tool-calling under live --lora.
        tools = [{
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a workspace file.",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        }]
        req_tool = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "qwen4-lora-verify",
                "messages": [
                    {"role": "system", "content": "Always call `read` to inspect workspace files."},
                    {"role": "user", "content": "Read garden/greenhouse_log_2024.md."},
                ],
                "tools": tools,
                "tool_choice": "auto",
                "temperature": 0.0,
                "max_tokens": 256,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_tool, timeout=120.0) as r:
            tool_resp = json.loads(r.read().decode("utf-8"))

        log_text = log_path.read_text(errors="replace")
        lora_lines = [ln for ln in log_text.splitlines() if "lora" in ln.lower()]
        load_errors = [
            ln for ln in lora_lines
            if any(w in ln.lower() for w in ("error", "fail", "does not exist", "mismatch"))
        ]
        msg = (chat_resp.get("choices") or [{}])[0].get("message") or {}
        content = str(msg.get("content") or "")
        tool_msg = (tool_resp.get("choices") or [{}])[0].get("message") or {}
        tool_calls = tool_msg.get("tool_calls") or []
        return {
            "health_ok": True,
            "warmup": warmup,
            "lora_adapters_endpoint": adapters,
            "lora_load_errors": load_errors,
            "lora_log_excerpt": lora_lines[:20],
            "sanity_reply": content,
            "chat_pred_tps": (chat_resp.get("timings") or {}).get("predicted_per_second"),
            "tool_calls": tool_calls,
            "tool_pred_tps": (tool_resp.get("timings") or {}).get("predicted_per_second"),
            "sanity_pass": len(load_errors) == 0 and bool(adapters) and ("56" in content) and bool(tool_calls),
        }
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=8)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass
        log_fh.close()


def _save_verified_peft_adapter(
    peft_model: Any,
    adapter_dir: pathlib.Path,
    base_model_id: str,
    rank: int,
    lora_alpha: int,
) -> dict[str, Any]:
    """Save PEFT LoRA weights and hard-assert exact 190-module / 380-tensor compliance."""
    adapter_dir.mkdir(parents=True, exist_ok=True)
    peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)

    # Ensure adapter_config.json preserves standard LoRA fields for convert_lora_to_gguf.py.
    cfg_path = adapter_dir / "adapter_config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg_data["base_model_name_or_path"] = base_model_id
    cfg_data["r"] = rank
    cfg_data["lora_alpha"] = lora_alpha
    cfg_data["bias"] = "none"
    cfg_data["use_rslora"] = False
    cfg_data["use_dora"] = False
    cfg_path.write_text(json.dumps(cfg_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    from safetensors import safe_open

    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as fh:
        return assert_peft_state_dict_safe(fh.keys())


def build_meta_smoke_adapter(
    *,
    base_model_id: str,
    adapter_dir: pathlib.Path,
    rank: int = 32,
    lora_alpha: int = 64,
) -> dict[str, Any]:
    """Zero-weight-download meta-device adapter test verifying exact 190 PEFT module matching."""
    import torch
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import save_file
    from transformers import AutoConfig, AutoModelForImageTextToText

    validate_training_config(base_model_id=base_model_id, rank=rank, lora_alpha=lora_alpha)
    cfg = AutoConfig.from_pretrained(base_model_id, trust_remote_code=True)
    with torch.device("meta"):
        base_model = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True)

    safe_modules = select_qwen4_safe_190_modules(name for name, _ in base_model.named_modules())
    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_rslora=False,
        use_dora=False,
        target_modules=safe_modules,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    gen = torch.Generator(device="cpu").manual_seed(42)
    tensors: dict[str, Any] = {}
    for name, param in peft_model.named_parameters():
        if "lora_" not in name:
            continue
        clean = name.replace(".default.weight", ".weight")
        scale = 0.01 if ".lora_A." in clean else 1e-4
        tensors[clean] = (torch.randn(tuple(param.shape), generator=gen, dtype=torch.bfloat16) * scale).contiguous()

    audit = assert_peft_state_dict_safe(tensors.keys())
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))
    cfg_dict = lora_cfg.to_dict()
    for k, v in list(cfg_dict.items()):
        if isinstance(v, set):
            cfg_dict[k] = sorted(v)
    cfg_dict["base_model_name_or_path"] = base_model_id
    cfg_dict["peft_type"] = "LORA"
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(cfg_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return audit


def _load_qwen4_fp8_with_190_lora(
    *,
    base_model_id: str,
    rank: int,
    lora_alpha: int,
    lora_dropout: float,
    cpu_pin_ple: bool,
    resume_adapter: pathlib.Path | None = None,
) -> tuple[Any, Any, list[str]]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    validate_training_config(base_model_id=base_model_id, rank=rank, lora_alpha=lora_alpha)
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
        model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs)
    except TypeError:
        load_kwargs.pop("use_kernels", None)
        model = AutoModelForImageTextToText.from_pretrained(base_model_id, **load_kwargs)
    if hasattr(model, "use_kernels"):
        model.use_kernels = False
    model.config.use_cache = False
    _enable_gradient_checkpointing_for_peft(model)

    safe_modules = select_qwen4_safe_190_modules(name for name, _ in model.named_modules())

    if resume_adapter is not None and resume_adapter.is_dir():
        peft_model = PeftModel.from_pretrained(model, str(resume_adapter), is_trainable=True)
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
        peft_model = get_peft_model(model, lora_cfg)

    # Verify trainable LoRA parameters match exact 190 modules (380 A/B tensors).
    trainable_keys = [n.replace(".default.weight", ".weight") for n, p in peft_model.named_parameters() if p.requires_grad]
    assert_peft_state_dict_safe(trainable_keys)
    return peft_model, tokenizer, safe_modules


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def run_training_loop(
    *,
    mode: str,
    base_model_id: str,
    data_path: pathlib.Path,
    out_dir: pathlib.Path,
    rank: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    lr: float = 1e-4,
    max_steps: int = 200,
    grad_accum: int = 8,
    max_seq_len: int = 2048,
    min_completion_tokens: int = 256,
    dpo_beta: float = 0.1,
    sft_nll_weight: float = 0.05,
    grpo_group_size: int = 4,
    grpo_kl_coef: float = 0.04,
    cpu_pin_ple: bool = True,
    seed: int = 42,
    resume_adapter: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Execute FP8-safe no-autocast training (smoke_test / f_dpo / sft_warmup / rlvr_grpo)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    random.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    disk_before = _check_disk_headroom(out_dir, min_free_gib=20.0)

    peft_model, tokenizer, safe_modules = _load_qwen4_fp8_with_190_lora(
        base_model_id=base_model_id,
        rank=rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0 if mode == "smoke_test" else lora_dropout,
        cpu_pin_ple=cpu_pin_ple,
        resume_adapter=resume_adapter,
    )
    peft_model.train()
    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)

    raw_rows = _load_jsonl(data_path)
    rows = filter_rows_for_training_mode(raw_rows, mode)
    rng = random.Random(seed)
    rng.shuffle(rows)

    effective_steps = 10 if mode == "smoke_test" else max_steps
    effective_accum = 1 if mode == "smoke_test" else max(1, grad_accum)
    device = next(p.device for p in trainable_params)

    metrics_log: list[dict[str, Any]] = []
    t0 = time.monotonic()
    row_cursor = 0

    for step in range(1, effective_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_aux: dict[str, float] = {}

        accum_done = 0
        attempts = 0
        max_attempts = effective_accum * 4
        while accum_done < effective_accum and attempts < max_attempts:
            attempts += 1
            row = rows[row_cursor % len(rows)]
            row_cursor += 1
            supervise_thinking = bool(row.get("supervise_thinking", False))
            prompt_str = _format_chat_prompt(
                tokenizer,
                row["messages"],
                assistant_thinking_prefix=row.get("assistant_thinking_prefix"),
                supervise_thinking=supervise_thinking,
            )

            if mode in ("f_dpo", "smoke_test") and "chosen" in row and "rejected" in row:
                chosen_text = str(row["chosen"])
                rejected_text = str(row["rejected"])
                if supervise_thinking and ("</think>" not in chosen_text or "</think>" not in rejected_text):
                    raise ValueError(
                        f"Row {row.get('id')!r} has supervise_thinking=True but chosen/rejected lacks closing '</think>'."
                    )
                chosen_toks, prompt_len = build_prompt_completion_ids(
                    tokenizer,
                    prompt_str,
                    chosen_text,
                    max_seq_len=max_seq_len,
                    min_completion_tokens=min_completion_tokens,
                )
                rejected_toks, rej_prompt_len = build_prompt_completion_ids(
                    tokenizer,
                    prompt_str,
                    rejected_text,
                    max_seq_len=max_seq_len,
                    min_completion_tokens=min_completion_tokens,
                )
                assert prompt_len == rej_prompt_len
                if chosen_toks == rejected_toks:
                    continue
                chosen_ids = torch.tensor([chosen_toks], dtype=torch.long, device=device)
                rejected_ids = torch.tensor([rejected_toks], dtype=torch.long, device=device)

                with torch.no_grad(), peft_model.disable_adapter():
                    ref_c, _ = _sequence_logprob_sum(peft_model, chosen_ids, prompt_len)
                    ref_r, _ = _sequence_logprob_sum(peft_model, rejected_ids, prompt_len)

                pol_c, nll_c = _sequence_logprob_sum(peft_model, chosen_ids, prompt_len)
                pol_r, _ = _sequence_logprob_sum(peft_model, rejected_ids, prompt_len)

                margin = dpo_beta * ((pol_c - ref_c) - (pol_r - ref_r))
                weight = float(row.get("margin_weight", 1.0))
                loss = (-weight * F.logsigmoid(margin) + sft_nll_weight * nll_c) / effective_accum
                step_aux["margin"] = float(margin.detach().item())
            elif mode == "rlvr_grpo":
                # Clarification-Aware GRPO over G sampled rollouts scored by deterministic RLVR verifier.
                prompt_budget = max(1, max_seq_len - 256)
                prompt_ids = tokenizer(
                    prompt_str,
                    add_special_tokens=False,
                    return_tensors="pt",
                    truncation=True,
                    max_length=prompt_budget,
                )["input_ids"]
                prompt_len = int(prompt_ids.shape[1])
                p_dev = prompt_ids.to(device)
                rollout_ids_list: list[Any] = []
                rewards: list[float] = []
                peft_model.eval()
                with torch.no_grad(), torch.amp.autocast(device_type="cuda" if p_dev.is_cuda else "cpu", enabled=False):
                    for _g in range(max(2, grpo_group_size)):
                        gen_out = peft_model.generate(
                            input_ids=p_dev,
                            max_new_tokens=256,
                            do_sample=True,
                            temperature=0.7,
                            top_p=0.9,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                        comp_text = tokenizer.decode(gen_out[0, prompt_len:], skip_special_tokens=True)
                        rew = float(compute_clarification_rlvr_reward(comp_text, row)["reward"])
                        rollout_ids_list.append(gen_out)
                        rewards.append(rew)
                peft_model.train()

                mean_r = sum(rewards) / len(rewards)
                std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) + 1e-6
                loss = torch.tensor(0.0, device=device)
                for g_ids, r_val in zip(rollout_ids_list, rewards):
                    adv = (r_val - mean_r) / std_r
                    with torch.no_grad(), peft_model.disable_adapter():
                        ref_lp, _ = _sequence_logprob_sum(peft_model, g_ids, prompt_len)
                    pol_lp, _ = _sequence_logprob_sum(peft_model, g_ids, prompt_len)
                    kl = (pol_lp - ref_lp).pow(2) * 0.5
                    loss = loss + (-adv * pol_lp + grpo_kl_coef * kl) / (len(rollout_ids_list) * effective_accum)
                step_aux["reward_mean"] = round(mean_r, 4)
            else:
                target_text = str(row.get("reference_response") or row.get("chosen") or "")
                if supervise_thinking and "</think>" not in target_text:
                    raise ValueError(
                        f"Row {row.get('id')!r} has supervise_thinking=True but target lacks closing '</think>'."
                    )
                full_toks, prompt_len = build_prompt_completion_ids(
                    tokenizer,
                    prompt_str,
                    target_text,
                    max_seq_len=max_seq_len,
                    min_completion_tokens=min_completion_tokens,
                )
                full_ids = torch.tensor([full_toks], dtype=torch.long, device=device)
                _, nll = _sequence_logprob_sum(peft_model, full_ids, prompt_len)
                loss = nll / effective_accum

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss detected at step {step}: {loss.item()} (mode={mode})")
            loss.backward()
            step_loss += float(loss.detach().item())
            accum_done += 1

        if accum_done == 0:
            raise RuntimeError(f"Step {step}: zero valid micro-batches accumulated.")

        # Verify finite, non-zero LoRA gradients (critical sm_120 FP8 backward health check).
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0).item())
        if not math.isfinite(grad_norm):
            raise RuntimeError(f"Non-finite grad_norm at step {step}: {grad_norm}")
        if mode == "smoke_test" and grad_norm == 0.0:
            raise RuntimeError(f"Zero grad_norm at smoke_test step {step}: LoRA backward path inactive!")

        # Cosine LR decay after 5% linear warmup.
        warmup_steps = max(1, int(0.05 * effective_steps))
        if step <= warmup_steps:
            scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, effective_steps - warmup_steps)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr * scale

        optimizer.step()
        rec = {
            "step": step,
            "loss": round(step_loss, 6),
            "grad_norm": round(grad_norm, 6),
            "lr": round(optimizer.param_groups[0]["lr"], 8),
            **step_aux,
        }
        metrics_log.append(rec)
        if step == 1 or step % 10 == 0 or step == effective_steps:
            print(f"[train:{mode}] step={step}/{effective_steps} {rec}", flush=True)
        # Preemption resilience: checkpoint verified LoRA weights every 50 steps.
        if mode != "smoke_test" and step % 50 == 0 and step < effective_steps:
            ckpt_dir = out_dir / f"ckpt_step_{step:04d}"
            _save_verified_peft_adapter(peft_model, ckpt_dir, base_model_id, rank, lora_alpha)
            (out_dir / "train_metrics.jsonl").write_text(
                "\n".join(json.dumps(m) for m in metrics_log) + "\n", encoding="utf-8"
            )

    adapter_dir = out_dir / "peft_adapter"
    peft_audit = _save_verified_peft_adapter(peft_model, adapter_dir, base_model_id, rank, lora_alpha)
    (out_dir / "train_metrics.jsonl").write_text(
        "\n".join(json.dumps(m) for m in metrics_log) + "\n", encoding="utf-8"
    )
    # Release PyTorch model/optimizer VRAM before spawning llama-server --lora in the same process.
    import gc

    del optimizer, trainable_params, peft_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "mode": mode,
        "base_model_id": base_model_id,
        "steps_completed": effective_steps,
        "final_loss": metrics_log[-1]["loss"],
        "final_grad_norm": metrics_log[-1]["grad_norm"],
        "nan_count": 0,
        "cpu_pin_ple": cpu_pin_ple,
        "safe_module_count": len(safe_modules),
        "peft_audit": peft_audit,
        "adapter_dir": str(adapter_dir),
        "disk_before": disk_before,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train & export 190-module GGUF-safe LoRA on Qwen4-35B-A3B-FP8.")
    p.add_argument(
        "--mode",
        choices=["smoke_test", "f_dpo", "sft_warmup", "rlvr_grpo"],
        default="f_dpo",
    )
    p.add_argument("--smoke-test", action="store_true", help="Alias for --mode smoke_test (10-step FP8 backward + GGUF load).")
    p.add_argument("--meta-only", action="store_true", help="With smoke_test: zero-weight meta-device LoRA -> GGUF -> llama-server check.")
    p.add_argument("--base-model-id", default=DEFAULT_BASE_MODEL_ID)
    p.add_argument("--data", default="/content/data/stage2/f_dpo_pairs.jsonl")
    p.add_argument("--out-dir", default="/content/out/exp06_qwen4_lora")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--min-completion-tokens", type=int, default=256)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--sft-nll-weight", type=float, default=0.05)
    p.add_argument("--grpo-group-size", type=int, default=4)
    # Keep FP8 PLE on GPU by default: live sm_120 tests proved FP8 PLE on CPU produces NaNs, while full FP8 fits in 55.2 GiB VRAM.
    p.add_argument("--cpu-pin-ple", action="store_true", default=False)
    p.add_argument("--no-cpu-pin-ple", dest="cpu_pin_ple", action="store_false")
    p.add_argument("--resume-adapter", default=None)
    p.add_argument("--converter", default=DEFAULT_CONVERTER)
    p.add_argument("--verify-gguf", default=None, help="Path to UD-IQ3_S 00001-of-00002.gguf for live --lora verification.")
    p.add_argument("--llama-bin", default=DEFAULT_LLAMA_BIN)
    p.add_argument("--port", type=int, default=18098)
    p.add_argument("--skip-gguf-export", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    mode = "smoke_test" if args.smoke_test else args.mode
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_audit = validate_training_config(
        base_model_id=args.base_model_id,
        rank=args.rank,
        lora_alpha=args.lora_alpha,
        use_rslora=False,
        use_dora=False,
        bias="none",
        add_special_tokens=False,
        autocast_bf16=False,
    )
    disk_plan = plan_qwen4_training_disk_budget(include_iq3s_verify_gguf=bool(args.verify_gguf))
    if not disk_plan["within_colab_236gb_limit"]:
        raise RuntimeError(f"Training disk plan exceeds 236 GB limit: {disk_plan}")

    if mode == "smoke_test" and args.meta_only:
        adapter_dir = out_dir / "peft_adapter"
        train_info = {
            "mode": "smoke_test_meta_only",
            "peft_audit": build_meta_smoke_adapter(
                base_model_id=args.base_model_id,
                adapter_dir=adapter_dir,
                rank=args.rank,
                lora_alpha=args.lora_alpha,
            ),
            "adapter_dir": str(adapter_dir),
        }
    else:
        train_info = run_training_loop(
            mode=mode,
            base_model_id=args.base_model_id,
            data_path=pathlib.Path(args.data),
            out_dir=out_dir,
            rank=args.rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lr=args.lr,
            max_steps=args.max_steps,
            grad_accum=args.grad_accum,
            max_seq_len=args.max_seq_len,
            min_completion_tokens=args.min_completion_tokens,
            dpo_beta=args.dpo_beta,
            sft_nll_weight=args.sft_nll_weight,
            grpo_group_size=args.grpo_group_size,
            cpu_pin_ple=args.cpu_pin_ple,
            seed=args.seed,
            resume_adapter=pathlib.Path(args.resume_adapter) if args.resume_adapter else None,
        )

    gguf_info: dict[str, Any] | None = None
    live_info: dict[str, Any] | None = None
    if not args.skip_gguf_export:
        out_gguf = out_dir / f"qwen4_35b_190mod_{mode}_r{args.rank}_f16.gguf"
        gguf_info = convert_peft_to_gguf_f16(
            base_model_id=args.base_model_id,
            adapter_dir=pathlib.Path(train_info["adapter_dir"]),
            out_gguf=out_gguf,
            converter_path=args.converter,
        )
        if args.verify_gguf:
            live_info = verify_live_llama_server_lora(
                base_gguf=pathlib.Path(args.verify_gguf),
                lora_gguf=out_gguf,
                port=args.port,
                llama_bin=args.llama_bin,
            )

    report = {
        "experiment_id": "EXP-06",
        "generated_at_cst": now_cst_iso(),
        "config_audit": cfg_audit,
        "disk_plan": disk_plan,
        "training": train_info,
        "gguf_export": gguf_info,
        "live_lora_verify": live_info,
    }
    (out_dir / f"train_report_{mode}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "mode": mode,
        "safe_module_count": EXPECTED_SAFE_MODULE_COUNT,
        "gguf_size_mb": gguf_info["gguf_size_mb"] if gguf_info else None,
        "live_sanity_pass": live_info["sanity_pass"] if live_info else None,
    }, indent=2))
    if live_info is not None and not live_info["sanity_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
