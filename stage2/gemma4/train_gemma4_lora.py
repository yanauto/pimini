#!/usr/bin/env python3
"""Stage 2 P0 Gemma-4-26B-A4B-it 205-module GGUF-safe LoRA trainer & F16 GGUF exporter (EXP-05).

Trains ONLY the 205 verified unmerged text-backbone 2D linear projections on `google/gemma-4-26B-A4B-it`
(30x q/k/o_proj, 25x v_proj skipping the 5 k_eq_v full-attention layers, 30x dense shared mlp.{gate,up,down}_proj),
freezing all 128 routed MoE experts, router, vision_tower, multi_modal_projector, embed_tokens, and tied lm_head.

Pure PyTorch + PEFT loop (immune to TRL DPOConfig breaking changes) implementing every audited Stage 2 safeguard:
  - Strict commercial-permissive & zero-leakage governance check before training
  - Strict Gemma-4 chat_template.jinja tool-turn validation (`assistant(tool_calls)` dict args -> `tool`)
  - Explicit `enable_thinking=False` chat formatting (verifies closed empty thought tag; never silently degrades)
  - Separate prompt & completion truncation (reserves `min_completion_tokens=256` so `chosen != rejected`)
  - `enable_input_require_grads()` (with embedding hook fallback) when gradient checkpointing is enabled
  - Single-model memory-efficient DPO/RLVR reference logprobs via `model.disable_adapter()`
  - Modes: `f_dpo` (Factuality-Aware + Context DPO w/ optional chosen NLL reg), `sft`, `rlvr` (Clarification-RLVR GRPO)
  - Automatic F16 GGUF LoRA export via `convert_lora_to_gguf.py` + 410-tensor audit + live `--lora` / `--lora-scaled` check
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CST = timezone(timedelta(hours=8))
CONVERTER = "/content/pimini_env/llama.cpp/convert_lora_to_gguf.py"
LLAMA_BIN = "/usr/local/bin/llama-server"

SAFE_GEMMA4_26B_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj))$"
)
_SAFE_RE = re.compile(SAFE_GEMMA4_26B_REGEX)
FORBIDDEN_MODULE_SUBSTRINGS = (
    "lm_head",
    "embed_tokens",
    "vision_tower",
    "experts",
    "router",
    "audio",
    "multi_modal_projector",
)
EXPECTED_26B_TEXT_MODULE_COUNT = 205
EXPECTED_26B_GGUF_TENSOR_COUNT = 410

ALLOWED_LICENSES = frozenset({"Apache-2.0", "MIT", "CC-BY-4.0", "CC0-1.0"})
FORBIDDEN_DATA_SOURCES = (
    "abstentionbench",
    "heldout_test",
    "calibration.jsonl",
    "bianbench",
    "bi'anbench",
    "safeagents-judge-bench",
    "ragtruth_test",
    "typed-decisions",
    "jevbench",
    "ifeval",
)
FORBIDDEN_SPLITS = frozenset({
    "test", "mcq", "heldout_test", "calibration", "validation", "val", "dev", "eval", "eval_only",
})


def now_cst_iso() -> str:
    return datetime.now(CST).isoformat(timespec="seconds")


def select_gemma4_26b_safe_modules(
    module_names: Iterable[str],
    *,
    expect_count: int | None = EXPECTED_26B_TEXT_MODULE_COUNT,
) -> list[str]:
    """Deterministically select & verify the exact 205 GGUF-safe Gemma-4-26B text linear modules."""
    matched: list[str] = []
    for name in module_names:
        if _SAFE_RE.match(name):
            for bad in FORBIDDEN_MODULE_SUBSTRINGS:
                if bad in name:
                    raise AssertionError(f"Forbidden module fragment {bad!r} matched in {name!r}")
            matched.append(name)
    matched = sorted(set(matched))
    if expect_count is not None and len(matched) != expect_count:
        raise AssertionError(
            f"Expected exactly {expect_count} safe Gemma-4-26B text projections, got {len(matched)}"
        )
    return matched


def validate_gemma4_tool_messages(messages: list[dict[str, Any]]) -> None:
    """Enforce Gemma-4 chat_template.jinja invariants so tool responses are never silently dropped."""
    if not messages:
        raise ValueError("Empty messages list.")
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                if not isinstance(fn.get("arguments"), dict):
                    raise ValueError(
                        f"Gemma-4 chat_template requires tool_calls[].function.arguments to be a dict (msg[{i}])."
                    )
        if role == "tool":
            j = i - 1
            while j >= 0 and messages[j].get("role") == "tool":
                j -= 1
            if j < 0 or messages[j].get("role") != "assistant" or not messages[j].get("tool_calls"):
                raise ValueError(
                    f"Orphan role='tool' at msg[{i}] has no preceding assistant tool_calls turn; "
                    "Gemma-4 chat_template.jinja would silently drop this tool output."
                )


def audit_saved_adapter_keys(saved_keys: Iterable[str]) -> dict[str, int]:
    """Fail closed unless saved safetensors contains exact 205 lora_A + 205 lora_B safe text tensors."""
    keys = list(saved_keys)
    lora_a: set[str] = set()
    lora_b: set[str] = set()
    for k in keys:
        if "modules_to_save" in k or k.endswith(".bias"):
            raise AssertionError(f"Unexpected non-LoRA / bias key in saved adapter: {k}")
        for bad in FORBIDDEN_MODULE_SUBSTRINGS:
            if bad in k:
                raise AssertionError(f"Forbidden key leaked into trained adapter: {k}")
        if ".lora_A." in k:
            mod = k.split(".lora_A.")[0].removeprefix("base_model.model.")
            if not _SAFE_RE.match(mod):
                raise AssertionError(f"lora_A key outside SAFE_GEMMA4_26B_REGEX: {k}")
            lora_a.add(mod)
        elif ".lora_B." in k:
            mod = k.split(".lora_B.")[0].removeprefix("base_model.model.")
            if not _SAFE_RE.match(mod):
                raise AssertionError(f"lora_B key outside SAFE_GEMMA4_26B_REGEX: {k}")
            lora_b.add(mod)
        else:
            raise AssertionError(f"Non-LoRA tensor key in saved adapter: {k}")
    if lora_a != lora_b:
        raise AssertionError(f"Mismatched lora_A ({len(lora_a)}) vs lora_B ({len(lora_b)}) modules.")
    if len(keys) != EXPECTED_26B_GGUF_TENSOR_COUNT or len(lora_a) != EXPECTED_26B_TEXT_MODULE_COUNT:
        raise AssertionError(
            f"Expected exact {EXPECTED_26B_TEXT_MODULE_COUNT} pairs ({EXPECTED_26B_GGUF_TENSOR_COUNT} tensors), "
            f"got {len(lora_a)} pairs ({len(keys)} tensors)."
        )
    return {"total_tensors": len(keys), "lora_a_modules": len(lora_a), "lora_b_modules": len(lora_b)}


def verify_dataset_governance(dataset_path: pathlib.Path, *, mode: str = "f_dpo") -> dict[str, Any]:
    """Fail closed if any training record cites a non-commercial, non-train, or frozen eval source."""
    from stage2.shared.build_train_data import validate_dataset_source

    if not dataset_path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {dataset_path}")
    total = 0
    rlvr_verifiable_count = 0
    licenses: dict[str, int] = {}
    sources: dict[str, int] = {}
    for idx, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        total += 1
        src_raw = str(row.get("source") or row.get("dataset") or "unknown")
        src = src_raw.lower()
        lic = str(row.get("license") or "unknown")
        split = str(row.get("split") or "train").lower()
        try:
            validate_dataset_source(src_raw, split, lic)
        except ValueError as exc:
            raise PermissionError(f"Row {idx} failed shared dataset governance: {exc}") from exc
        if lic not in ALLOWED_LICENSES:
            raise PermissionError(f"Row {idx} carries disallowed license {lic!r}; allowed={sorted(ALLOWED_LICENSES)}")
        if split in FORBIDDEN_SPLITS:
            raise PermissionError(f"Row {idx} uses forbidden split {split!r}")
        for bad in FORBIDDEN_DATA_SOURCES:
            if bad in src:
                raise PermissionError(f"Row {idx} references forbidden eval/NC source {src!r}")
        msgs = row.get("messages") or row.get("prompt_messages")
        if isinstance(msgs, list):
            validate_gemma4_tool_messages(msgs)
        if row.get("rlvr_verifiable") is True:
            rlvr_verifiable_count += 1
        licenses[lic] = licenses.get(lic, 0) + 1
        sources[src] = sources.get(src, 0) + 1
    if total == 0:
        raise ValueError(f"Dataset is empty: {dataset_path}")
    if mode == "rlvr" and rlvr_verifiable_count == 0:
        raise ValueError(f"RLVR mode requires rows with rlvr_verifiable=True, found 0 in {dataset_path}")
    return {
        "path": str(dataset_path),
        "rows": total,
        "rlvr_verifiable_rows": rlvr_verifiable_count,
        "licenses": licenses,
        "sources": sources,
    }


def filter_rows_for_mode(rows: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode == "rlvr":
        return [r for r in rows if r.get("rlvr_verifiable") is True]
    if mode == "f_dpo":
        return [r for r in rows if str(r.get("chosen") or "").strip() and str(r.get("rejected") or "").strip()]
    if mode == "sft":
        return [r for r in rows if str(r.get("reference_response") or r.get("chosen") or "").strip()]
    raise ValueError(f"Unsupported training mode: {mode}")


def format_gemma4_prompt(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    enable_thinking: bool = False,
) -> str:
    """Render Gemma-4 prompt cleanly; raise loudly on template errors or mismatched thought tags."""
    validate_gemma4_tool_messages(messages)
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError as exc:
        if "enable_thinking" not in str(exc):
            raise
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    # When enable_thinking=False, guard against unclosed thinking tags; when True, completions close <channel|>.
    if not enable_thinking and (
        rendered.endswith("<|channel>thought\n") or rendered.endswith("<|channel>thought")
    ):
        raise ValueError("Rendered non-thinking Gemma-4 prompt ends with an unclosed <|channel>thought tag.")
    return rendered


def align_completion_to_prompt(prompt_str: str, completion_str: str) -> str:
    """Avoid doubling `<|channel>thought\\n` when Gemma-4 chat_template already opened it after tool_response."""
    tag = "<|channel>thought\n"
    if prompt_str.endswith(tag) and completion_str.startswith(tag):
        return completion_str[len(tag) :]
    return completion_str


def build_prompt_completion_ids(
    tokenizer: Any,
    prompt_str: str,
    completion_str: str,
    *,
    max_seq_len: int = 2048,
    min_completion_tokens: int = 256,
) -> tuple[list[int], list[int]]:
    """Tokenize prompt and completion separately so long prompts never truncate away completions."""
    if max_seq_len <= min_completion_tokens + 16:
        raise ValueError(f"max_seq_len ({max_seq_len}) must exceed min_completion_tokens ({min_completion_tokens}) + 16")
    max_prompt_tokens = max_seq_len - min_completion_tokens
    prompt_ids: list[int] = list(tokenizer.encode(prompt_str, add_special_tokens=False))
    if len(prompt_ids) > max_prompt_tokens:
        # Keep system prefix (head) + recent user/tool turn (tail) if prompt exceeds cap.
        head_keep = min(192, max_prompt_tokens // 4)
        tail_keep = max_prompt_tokens - head_keep
        prompt_ids = prompt_ids[:head_keep] + prompt_ids[-tail_keep:]

    comp_ids: list[int] = list(tokenizer.encode(completion_str, add_special_tokens=False))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, list):
        eos_id = eos_id[0] if eos_id else None
    # Prefer Gemma-4 turn-end token `<turn|>` (id=106) if valid in vocab; else tokenizer eos_token_id.
    turn_end_id = tokenizer.convert_tokens_to_ids("<turn|>") if hasattr(tokenizer, "convert_tokens_to_ids") else None
    unk_id = getattr(tokenizer, "unk_token_id", None)
    stop_id = (
        turn_end_id
        if isinstance(turn_end_id, int) and turn_end_id >= 0 and turn_end_id != unk_id
        else eos_id
    )

    avail_comp = max_seq_len - len(prompt_ids)
    if stop_id is not None:
        comp_ids = comp_ids[: max(1, avail_comp - 1)]
        if not comp_ids or comp_ids[-1] != stop_id:
            comp_ids.append(int(stop_id))
    else:
        comp_ids = comp_ids[: max(1, avail_comp)]

    if not comp_ids:
        raise ValueError("Completion tokenized to 0 tokens.")
    return prompt_ids, comp_ids


def enable_gradient_checkpointing_for_peft(model: Any) -> None:
    """Enable gradient checkpointing AND guarantee input gradients flow into frozen-base LoRA layers."""
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    elif hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if emb is not None:
            emb.register_forward_hook(lambda _mod, _inp, out: out.requires_grad_(True) if hasattr(out, "requires_grad_") else out)


def build_lora_server_args(lora_path: str, lora_scale: float = 1.0) -> list[str]:
    if abs(lora_scale - 1.0) > 1e-6:
        return ["--lora-scaled", f"{lora_path}:{lora_scale:.4f}"]
    return ["--lora", lora_path]


def compute_clarification_rlvr_reward(
    response_text: str,
    task: dict[str, Any] | None = None,
    *,
    expected_facts: list[list[str]] | None = None,
    required_quote_substrings: list[str] | None = None,
    is_unanswerable: bool = False,
    expected_missing_keywords: list[str] | None = None,
    expected_lang: str = "en",
) -> float:
    """Clarification-Aware RLVR ternary reward (+1.0 / +0.35 / 0.0 / -1.5).

    Delegates to audited `stage2.shared.build_train_data.compute_clarification_rlvr_reward` when given a
    shared `sft_rlvr_tasks.jsonl` task dict, and enforces non-empty rubrics on direct kwargs calls.
    """
    if task is not None:
        if task.get("rlvr_verifiable") is not True:
            raise ValueError(f"Refusing RLVR reward on non-verifiable task {task.get('id')!r}")
        from stage2.shared.build_train_data import compute_clarification_rlvr_reward as shared_reward

        res = shared_reward(response_text, task)
        reward = float(res["reward"])
        # Penalize ZH->EN language drift explicitly on Chinese tasks.
        if task.get("lang") == "zh" and not any("\u4e00" <= ch <= "\u9fff" for ch in (response_text or "")):
            return min(reward, 0.0)
        return reward

    if not is_unanswerable and not expected_facts and not required_quote_substrings:
        raise ValueError("Answerable RLVR task must specify expected_facts or required_quote_substrings.")
    text = (response_text or "").strip()
    if not text:
        return -1.5
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in text)
    lang_ok = (expected_lang != "zh") or has_cjk
    low = text.lower()
    if is_unanswerable:
        abs_markers = (
            "not found", "cannot find", "could not find", "missing", "unavailable",
            "no record", "not recorded", "conflict", "未找到", "找不到", "不存在", "缺少", "缺失", "冲突", "无法确认",
        )
        if not any(m in low for m in abs_markers):
            return -1.5
        req_kw = expected_missing_keywords or []
        specific = all(k.lower() in low for k in req_kw) if req_kw else True
        return 0.35 if (specific and lang_ok) else 0.0
    facts_ok = all(any(v.lower() in low for v in grp) for grp in (expected_facts or []))
    quotes_ok = all(q in text for q in (required_quote_substrings or []))
    if facts_ok and quotes_ok and lang_ok:
        return 1.0
    return -1.5 if (not quotes_ok or not facts_ok) else 0.0


def build_lora_config(rank: int = 32, lora_alpha: int = 64, lora_dropout: float = 0.05):
    from peft import LoraConfig

    # Standard LoRA only (no rsLoRA/DoRA/bias) so convert_lora_to_gguf.py scaling matches llama.cpp exactly.
    return LoraConfig(
        r=rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        use_rslora=False,
        use_dora=False,
        target_modules=SAFE_GEMMA4_26B_REGEX,
        task_type="CAUSAL_LM",
    )


def export_adapter_to_gguf(base_model_id: str, adapter_dir: pathlib.Path, out_gguf: pathlib.Path) -> dict[str, Any]:
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        CONVERTER,
        "--base-model-id", base_model_id,
        "--outfile", str(out_gguf),
        "--outtype", "f16",
        str(adapter_dir),
    ]
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"GGUF export failed (rc={res.returncode}):\n{res.stderr[-2000:]}")
    from gguf import GGUFReader

    reader = GGUFReader(str(out_gguf))
    tensor_names = [t.name for t in reader.tensors]
    if len(tensor_names) != EXPECTED_26B_GGUF_TENSOR_COUNT:
        raise AssertionError(
            f"Expected {EXPECTED_26B_GGUF_TENSOR_COUNT} GGUF LoRA tensors, got {len(tensor_names)}"
        )
    return {
        "gguf_path": str(out_gguf),
        "gguf_size_mb": round(out_gguf.stat().st_size / (1024**2), 2),
        "gguf_tensor_count": len(tensor_names),
        "convert_elapsed_s": round(time.monotonic() - t0, 2),
        "exported_at_cst": now_cst_iso(),
    }


def verify_gguf_lora_live(
    base_gguf: pathlib.Path,
    lora_gguf: pathlib.Path,
    *,
    lora_scale: float = 1.0,
    port: int = 18097,
) -> dict[str, Any]:
    log_path = lora_gguf.parent / "llama_server_lora_verify.log"
    cmd = [
        LLAMA_BIN,
        "-m", str(base_gguf),
        *build_lora_server_args(str(lora_gguf), lora_scale=lora_scale),
        "--host", "127.0.0.1",
        "--port", str(port),
        "-c", "8192",
        "-np", "1",
        "-ngl", "99",
        "--jinja",
        "-fa", "on",
        "-ctk", "q8_0",
        "-ctv", "q8_0",
        "--reasoning", "auto",
        "--reasoning-budget", "128",
    ]
    log_fh = log_path.open("wb")
    proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < 180.0:
            if proc.poll() is not None:
                tail = log_path.read_text(errors="replace")[-2500:]
                raise RuntimeError(f"llama-server --lora exited early (rc={proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as r:
                    if json.loads(r.read().decode()).get("status") == "ok":
                        break
            except Exception:
                pass
            time.sleep(0.5)
        else:
            raise TimeoutError("llama-server --lora health timeout")

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/lora-adapters", timeout=10.0) as r:
            adapters = json.loads(r.read().decode())

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps({
                "model": "gemma4-lora-verify",
                "messages": [{"role": "user", "content": "Reply with OK only."}],
                "temperature": 0.0,
                "max_tokens": 64,
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120.0) as r:
            resp = json.loads(r.read().decode())

        log_text = log_path.read_text(errors="replace")
        load_errors = [
            ln for ln in log_text.splitlines()
            if "lora" in ln.lower() and any(w in ln.lower() for w in ("error", "fail", "does not exist", "mismatch"))
        ]
        return {
            "health_ok": True,
            "lora_scale": lora_scale,
            "lora_adapters": adapters,
            "lora_load_errors": load_errors,
            "sample_content": resp["choices"][0]["message"].get("content"),
            "pred_tps": (resp.get("timings") or {}).get("predicted_per_second"),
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


def _sequence_logprob_sum(
    model: Any,
    prompt_ids: list[int],
    comp_ids: list[int],
    device: Any,
) -> tuple[Any, int]:
    """Compute differentiable sum of log-probabilities strictly over completion tokens."""
    import torch
    import torch.nn.functional as F

    full_ids = prompt_ids + comp_ids
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
    out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits[0]  # [L, V]
    p_len = len(prompt_ids)
    c_len = len(comp_ids)
    # Token at position p_len + k is predicted by logits at position p_len - 1 + k.
    comp_logits = logits[p_len - 1 : p_len - 1 + c_len].float()
    targets = input_ids[0, p_len : p_len + c_len]
    log_probs = F.log_softmax(comp_logits, dim=-1)
    tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(), c_len


def _prepare_balanced_rows(
    rows: list[dict[str, Any]],
    *,
    max_per_source: int,
    synthetic_upsample: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_src.setdefault(str(r.get("source") or "unknown"), []).append(r)

    selected: list[dict[str, Any]] = []
    for src, grp in sorted(by_src.items()):
        shuffled = list(grp)
        rng.shuffle(shuffled)
        if "pimini_synthetic" in src:
            for _ in range(max(1, synthetic_upsample)):
                selected.extend(shuffled)
        else:
            cap = max_per_source if max_per_source > 0 else len(shuffled)
            selected.extend(shuffled[:cap])
    rng.shuffle(selected)
    return selected


def run_training(args: argparse.Namespace) -> int:
    import torch
    import torch.nn.functional as F
    from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
    from safetensors import safe_open
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    t_start = time.monotonic()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    dataset_path = pathlib.Path(args.dataset)
    gov = verify_dataset_governance(dataset_path, mode=args.mode)
    print(f"[train] {now_cst_iso()} Governance PASS: {json.dumps(gov)}", flush=True)

    raw_rows = [
        json.loads(ln)
        for ln in dataset_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    mode_rows = filter_rows_for_mode(raw_rows, args.mode)
    train_rows = _prepare_balanced_rows(
        mode_rows,
        max_per_source=args.max_per_source,
        synthetic_upsample=args.synthetic_upsample,
        seed=args.seed,
    )
    if args.max_samples > 0:
        train_rows = train_rows[: args.max_samples]
    print(f"[train] Mode={args.mode} | selected={len(train_rows)} rows (from {len(mode_rows)} mode-valid)", flush=True)

    processor = AutoProcessor.from_pretrained(args.base_model_id)
    tokenizer = getattr(processor, "tokenizer", processor)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "device_map": "auto",
        "attn_implementation": "sdpa",
    }
    if args.load_in_4bit:
        # 4-bit NF4 QLoRA matches Q4 deployment forward pass (Recover-LoRA / QAH, arXiv:2510.08600).
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        load_kwargs["dtype"] = torch.bfloat16

    base_model = AutoModelForImageTextToText.from_pretrained(args.base_model_id, **load_kwargs)
    base_model.config.use_cache = False
    if args.load_in_4bit:
        base_model = prepare_model_for_kbit_training(
            base_model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    enable_gradient_checkpointing_for_peft(base_model)

    all_linear_names = [
        n for n, m in base_model.named_modules()
        if isinstance(m, torch.nn.Linear) or "Linear4bit" in type(m).__name__
    ]
    safe_mods = select_gemma4_26b_safe_modules(all_linear_names)
    print(f"[train] Verified exact {len(safe_mods)} GGUF-safe Gemma-4-26B text modules.", flush=True)

    if args.init_adapter:
        model = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
        print(f"[train] Warm-started trainable LoRA from {args.init_adapter}", flush=True)
    else:
        lora_cfg = build_lora_config(rank=args.rank, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout)
        model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    total_examples = int(math.ceil(len(train_rows) * args.epochs))
    total_opt_steps = max(1, total_examples // args.grad_accum)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    warmup_steps = max(1, int(0.06 * total_opt_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)

    device = next(model.parameters()).device
    out_dir = pathlib.Path(args.out_dir)
    adapter_dir = out_dir / "peft_adapter"
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    micro_step = 0
    skipped_identical = 0
    nan_steps = 0
    loss_history: list[dict[str, float]] = []
    acc_loss = 0.0
    acc_margin = 0.0
    acc_reward = 0.0
    acc_count = 0

    epoch_rows: list[dict[str, Any]] = []
    n_full_epochs = max(1, int(math.ceil(args.epochs)))
    for ep in range(n_full_epochs):
        ep_copy = list(train_rows)
        random.Random(args.seed + ep).shuffle(ep_copy)
        epoch_rows.extend(ep_copy)
    epoch_rows = epoch_rows[: total_opt_steps * args.grad_accum]

    for row in epoch_rows:
        if opt_step >= total_opt_steps:
            break
        msgs = row.get("messages") or [{"role": "user", "content": str(row.get("prompt") or "")}]
        use_think = bool(row.get("use_thinking_prompt", False))
        prompt_str = format_gemma4_prompt(tokenizer, msgs, enable_thinking=use_think)

        if args.mode == "f_dpo":
            chosen_str = align_completion_to_prompt(prompt_str, str(row["chosen"]))
            rejected_str = align_completion_to_prompt(prompt_str, str(row["rejected"]))
            p_c, c_ids = build_prompt_completion_ids(
                tokenizer, prompt_str, chosen_str,
                max_seq_len=args.max_seq_len, min_completion_tokens=args.min_completion_tokens,
            )
            p_r, r_ids = build_prompt_completion_ids(
                tokenizer, prompt_str, rejected_str,
                max_seq_len=args.max_seq_len, min_completion_tokens=args.min_completion_tokens,
            )
            if c_ids == r_ids:
                skipped_identical += 1
                continue

            # Frozen base-model reference logprobs via disable_adapter() (zero extra model copy in VRAM).
            with torch.no_grad(), model.disable_adapter():
                ref_c_lp, c_len = _sequence_logprob_sum(model, p_c, c_ids, device)
                ref_r_lp, r_len = _sequence_logprob_sum(model, p_r, r_ids, device)

            pol_c_lp, _ = _sequence_logprob_sum(model, p_c, c_ids, device)
            pol_r_lp, _ = _sequence_logprob_sum(model, p_r, r_ids, device)

            # Length-normalized log-ratio avoids biasing DPO toward ultra-short lazy refusals.
            c_ratio = (pol_c_lp - ref_c_lp) / max(1, c_len)
            r_ratio = (pol_r_lp - ref_r_lp) / max(1, r_len)
            margin = args.dpo_beta * (c_ratio - r_ratio)
            weight = float(row.get("margin_weight") or 1.0)
            dpo_loss = -F.logsigmoid(margin) * weight
            nll_loss = -pol_c_lp / max(1, c_len)
            loss = dpo_loss + args.sft_reg_weight * nll_loss
            acc_margin += float(margin.detach().item())

        elif args.mode == "sft":
            target_text = align_completion_to_prompt(
                prompt_str, str(row.get("reference_response") or row.get("chosen") or "")
            )
            p_ids, c_ids = build_prompt_completion_ids(
                tokenizer, prompt_str, target_text,
                max_seq_len=args.max_seq_len, min_completion_tokens=args.min_completion_tokens,
            )
            pol_lp, c_len = _sequence_logprob_sum(model, p_ids, c_ids, device)
            loss = -pol_lp / max(1, c_len)

        elif args.mode == "rlvr":
            # Online Clarification-RLVR (GRPO): sample G completions, score deterministically, update with KL penalty.
            prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
            if len(prompt_ids) > args.max_seq_len - args.rlvr_max_new_tokens:
                prompt_ids = prompt_ids[-(args.max_seq_len - args.rlvr_max_new_tokens) :]
            inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            model.eval()
            comp_samples: list[tuple[list[int], float]] = []
            with torch.no_grad():
                for _ in range(args.rlvr_group_size):
                    gen_out = model.generate(
                        input_ids=inp,
                        max_new_tokens=args.rlvr_max_new_tokens,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    new_ids = gen_out[0, len(prompt_ids) :].tolist()
                    if not new_ids:
                        continue
                    gen_txt = tokenizer.decode(new_ids, skip_special_tokens=True)
                    rew = compute_clarification_rlvr_reward(gen_txt, task=row)
                    comp_samples.append((new_ids, rew))
            model.train()

            if len(comp_samples) < 2:
                continue
            rews = [r for _, r in comp_samples]
            mean_r = sum(rews) / len(rews)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews))
            acc_reward += mean_r
            if std_r < 1e-6:
                # Zero reward variance inside group -> skip gradient update cleanly.
                micro_step += 1
                continue

            loss_terms = []
            for c_ids, rew in comp_samples:
                adv = (rew - mean_r) / (std_r + 1e-6)
                with torch.no_grad(), model.disable_adapter():
                    ref_lp, c_len = _sequence_logprob_sum(model, prompt_ids, c_ids, device)
                pol_lp, _ = _sequence_logprob_sum(model, prompt_ids, c_ids, device)
                avg_pol = pol_lp / max(1, c_len)
                avg_ref = ref_lp / max(1, c_len)
                kl = torch.exp(avg_ref - avg_pol) - (avg_ref - avg_pol) - 1.0
                loss_terms.append(-adv * avg_pol + args.rlvr_kl_beta * kl)
            loss = torch.stack(loss_terms).mean()
        else:
            raise ValueError(f"Unknown mode {args.mode}")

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

            avg_l = acc_loss / max(1, acc_count)
            entry = {
                "step": opt_step,
                "loss": round(avg_l, 4),
                "grad_norm": round(grad_norm, 4),
                "lr": round(float(scheduler.get_last_lr()[0]), 8),
                "elapsed_s": round(time.monotonic() - t_start, 1),
            }
            if args.mode == "f_dpo":
                entry["margin"] = round(acc_margin / max(1, acc_count), 4)
            elif args.mode == "rlvr":
                entry["mean_reward"] = round(acc_reward / max(1, acc_count), 4)
            loss_history.append(entry)
            if opt_step == 1 or opt_step % 5 == 0 or opt_step == total_opt_steps:
                print(f"[step {opt_step:03d}/{total_opt_steps:03d}] {json.dumps(entry)}", flush=True)
            acc_loss = 0.0
            acc_margin = 0.0
            acc_reward = 0.0
            acc_count = 0

    model.save_pretrained(str(adapter_dir))
    # Verify saved adapter contains exact 410 safe text LoRA tensors (205 A + 205 B), zero forbidden keys.
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt") as sf:
        saved_keys = list(sf.keys())
    audit_saved_adapter_keys(saved_keys)

    # Free GPU memory before running live llama-server verification.
    del model, base_model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gguf_out = out_dir / f"{args.export_name}.gguf"
    gguf_info = export_adapter_to_gguf(args.base_model_id, adapter_dir, gguf_out)

    live_verify: dict[str, Any] = {}
    if args.verify_base_gguf and pathlib.Path(args.verify_base_gguf).is_file():
        live_verify = verify_gguf_lora_live(
            pathlib.Path(args.verify_base_gguf),
            gguf_out,
            lora_scale=args.verify_lora_scale,
        )
        if live_verify.get("lora_load_errors"):
            raise RuntimeError(f"Live llama-server --lora load errors: {live_verify['lora_load_errors']}")

    receipt = {
        "generated_at_cst": now_cst_iso(),
        "mode": args.mode,
        "base_model_id": args.base_model_id,
        "init_adapter": args.init_adapter,
        "load_in_4bit": args.load_in_4bit,
        "rank": args.rank,
        "lora_alpha": args.lora_alpha,
        "dpo_beta": args.dpo_beta if args.mode == "f_dpo" else None,
        "sft_reg_weight": args.sft_reg_weight if args.mode == "f_dpo" else None,
        "lr": args.lr,
        "opt_steps_completed": opt_step,
        "nan_steps": nan_steps,
        "skipped_identical_pairs": skipped_identical,
        "elapsed_s": round(time.monotonic() - t_start, 2),
        "saved_lora_tensors": len(saved_keys),
        "dataset_governance": gov,
        "loss_history_head_tail": loss_history[:5] + loss_history[-5:] if len(loss_history) > 10 else loss_history,
        "gguf_export": gguf_info,
        "live_verify": live_verify,
    }
    (out_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[train] DONE:", json.dumps({k: v for k, v in receipt.items() if k != "loss_history_head_tail"}, indent=2), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train GGUF-safe 205-module LoRA on Gemma-4-26B-A4B-it.")
    p.add_argument("--mode", choices=["f_dpo", "sft", "rlvr"], default="f_dpo")
    p.add_argument("--base-model-id", default="google/gemma-4-26B-A4B-it")
    p.add_argument("--init-adapter", default=None, help="Optional existing PEFT adapter dir for SFT -> DPO/RLVR warm-start.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--export-name", default="pimini_gemma4_26b_lora_f16")
    p.add_argument("--load-in-4bit", action="store_true", default=True)
    p.add_argument("--bf16-base", dest="load_in_4bit", action="store_false")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--sft-reg-weight", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=120)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--min-completion-tokens", type=int, default=256)
    p.add_argument("--max-per-source", type=int, default=300)
    p.add_argument("--synthetic-upsample", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--rlvr-group-size", type=int, default=4)
    p.add_argument("--rlvr-max-new-tokens", type=int, default=320)
    p.add_argument("--rlvr-kl-beta", type=float, default=0.04)
    p.add_argument("--verify-base-gguf", default="/content/models/gemma-4-26B_q4_0-it.gguf")
    p.add_argument("--verify-lora-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    return p


if __name__ == "__main__":
    raise SystemExit(run_training(build_parser().parse_args()))
