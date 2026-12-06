"""Pure local unit tests for stage2/qwen4/ (0 GPU, 0 local model downloads)."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re

import pytest

from stage2.qwen4.run_quant_matrix import (
    DEFAULT_TIER_ORDER,
    QWEN4_QUANT_TIERS,
    SHARED_PLE_BYTES,
    SHARED_PLE_FILENAME,
    SHARED_PLE_SHA256_PREFIX,
    build_qwen4_llama_server_argv,
    evaluate_exp06_skip_gate,
    main as matrix_main,
    plan_quant_matrix_disk_budget,
    prepare_quant_with_ple_dedup,
    validate_benchmarks_list,
)
from stage2.qwen4.train_qwen4_lora import (
    DEFAULT_BASE_MODEL_ID,
    EXPECTED_SAFE_MODULE_COUNT,
    _enable_gradient_checkpointing_for_peft,
    _format_chat_prompt,
    assert_peft_state_dict_safe,
    build_prompt_completion_ids,
    build_qwen4_device_map,
    filter_rows_for_training_mode,
    plan_qwen4_training_disk_budget,
    select_qwen4_safe_190_modules,
    validate_gguf_lora_tensors,
    validate_selected_qwen4_modules,
    validate_training_config,
)


def _build_synthetic_qwen4_40layer_module_tree() -> list[str]:
    """Build an isomorphic 40-layer Qwen4-35B-A3B module tree matching live HF index metadata."""
    names: list[str] = [
        "model.language_model.embed_tokens",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up",
        "lm_head",
        # ViT and MTP layers exist in the real checkpoint and MUST NEVER be matched.
        "model.visual.blocks.0.attn.qkv",
        "model.visual.blocks.0.mlp.fc1",
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.self_attn.k_proj",
        "mtp.layers.0.self_attn.v_proj",
        "mtp.layers.0.self_attn.o_proj",
        "mtp.layers.0.mlp.shared_expert.gate_proj",
        "mtp.layers.0.mlp.shared_expert.up_proj",
        "mtp.layers.0.mlp.shared_expert.down_proj",
    ]
    for i in range(40):
        p = f"model.language_model.layers.{i}"
        # Hyper-Connections on every layer (merged in base GGUF -> FORBIDDEN).
        names.extend([
            f"{p}.attn_hyper_connection.block_inject_weight",
            f"{p}.attn_hyper_connection.input_mix_weight_down",
            f"{p}.attn_hyper_connection.input_mix_weight_up",
            f"{p}.mlp_hyper_connection.block_inject_weight",
            f"{p}.mlp_hyper_connection.input_mix_weight_down",
            f"{p}.mlp_hyper_connection.input_mix_weight_up",
            f"{p}.hc_attn_down",
            f"{p}.hc_attn_inject",
            f"{p}.hc_ffn_down",
            f"{p}.hc_ffn_inject",
        ])
        if (i + 1) % 4 == 0:
            # 10 QSA full-attention layers: 3, 7, 11, ..., 39
            names.extend([
                f"{p}.self_attn.q_proj",
                f"{p}.self_attn.k_proj",
                f"{p}.self_attn.v_proj",
                f"{p}.self_attn.o_proj",
                f"{p}.self_attn.indexer.index_qk_proj",
            ])
        else:
            # 30 DeltaNet linear-attention layers
            names.extend([
                f"{p}.linear_attn.conv1d",
                f"{p}.linear_attn.in_proj_qkv",
                f"{p}.linear_attn.in_proj_z",
                f"{p}.linear_attn.in_proj_a",
                f"{p}.linear_attn.in_proj_b",
                f"{p}.linear_attn.out_proj",
            ])
        if i == 1:
            names.extend([
                f"{p}.ple.key_proj",
                f"{p}.ple.conv1d",
                f"{p}.ple.ple_embedding.ngram_embedding.shard_0",
            ])
        # Shared expert MLP + shared_expert_gate + router + 256 routed experts on all 40 layers.
        names.extend([
            f"{p}.mlp.gate",
            f"{p}.mlp.shared_expert_gate",
            f"{p}.mlp.shared_expert.gate_proj",
            f"{p}.mlp.shared_expert.up_proj",
            f"{p}.mlp.shared_expert.down_proj",
        ])
        for e in range(256):
            names.extend([
                f"{p}.mlp.experts.{e}.gate_proj",
                f"{p}.mlp.experts.{e}.up_proj",
                f"{p}.mlp.experts.{e}.down_proj",
            ])
    return names


def test_select_qwen4_safe_190_modules_exact_and_excludes_all_forbidden() -> None:
    tree = _build_synthetic_qwen4_40layer_module_tree()
    matched = select_qwen4_safe_190_modules(tree)

    assert len(matched) == EXPECTED_SAFE_MODULE_COUNT == 190
    qsa = [m for m in matched if ".self_attn." in m]
    gdn = [m for m in matched if ".linear_attn." in m]
    shx = [m for m in matched if ".mlp.shared_expert." in m]
    assert len(qsa) == 40
    assert len(gdn) == 30
    assert len(shx) == 120

    forbidden = (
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
    for m in matched:
        for bad in forbidden:
            assert bad not in m, f"Forbidden token {bad!r} leaked into {m!r}"


@pytest.mark.parametrize(
    "bad_module",
    [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.in_proj_a",
        "model.language_model.layers.0.linear_attn.in_proj_b",
        "model.language_model.layers.0.hc_attn_down",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down",
        "model.language_model.layers.0.mlp.experts.0.gate_proj",
        "model.language_model.layers.0.mlp.gate",
        "model.language_model.layers.0.mlp.shared_expert_gate",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj",
        "lm_head",
        "model.language_model.embed_tokens",
        "mtp.layers.0.self_attn.q_proj",
        "model.visual.blocks.0.attn.qkv",
    ],
)
def test_validate_selected_rejects_any_forbidden_tensor(bad_module: str) -> None:
    good_190 = select_qwen4_safe_190_modules(_build_synthetic_qwen4_40layer_module_tree())
    polluted = [*good_190[:-1], bad_module]
    with pytest.raises(AssertionError):
        validate_selected_qwen4_modules(polluted)


def test_select_qwen4_safe_190_rejects_incomplete_model_tree() -> None:
    tree = _build_synthetic_qwen4_40layer_module_tree()
    truncated = [m for m in tree if ".layers.39." not in m]
    with pytest.raises(AssertionError):
        select_qwen4_safe_190_modules(truncated)


def test_peft_safetensors_and_gguf_tensor_audits() -> None:
    good_190 = select_qwen4_safe_190_modules(_build_synthetic_qwen4_40layer_module_tree())
    keys = []
    for m in good_190:
        keys.append(f"base_model.model.{m}.lora_A.weight")
        keys.append(f"base_model.model.{m}.lora_B.weight")

    res = assert_peft_state_dict_safe(keys)
    assert res["tensor_count"] == 380
    assert res["total_matched"] == 190

    # Injecting lm_head or modules_to_save must fail immediately.
    with pytest.raises(AssertionError):
        assert_peft_state_dict_safe([*keys, "base_model.model.lm_head.weight"])

    # Synthetic 380 GGUF LoRA tensor names.
    gguf_names: list[str] = []
    for i in range(40):
        for p in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
            gguf_names.extend([f"blk.{i}.{p}.weight.lora_a", f"blk.{i}.{p}.weight.lora_b"])
        if (i + 1) % 4 == 0:
            for p in ("attn_q", "attn_k", "attn_v", "attn_output"):
                gguf_names.extend([f"blk.{i}.{p}.weight.lora_a", f"blk.{i}.{p}.weight.lora_b"])
        else:
            gguf_names.extend([f"blk.{i}.ssm_out.weight.lora_a", f"blk.{i}.ssm_out.weight.lora_b"])

    gguf_res = validate_gguf_lora_tensors(gguf_names)
    assert gguf_res == {"gguf_tensor_count": 380, "lora_a_count": 190, "lora_b_count": 190}

    # Merged DeltaNet GGUF tensor and top-level lm_head (`output.weight`) must fail hard.
    with pytest.raises(AssertionError):
        validate_gguf_lora_tensors([*gguf_names[:-2], "blk.0.attn_qkv.weight.lora_a", "blk.0.attn_qkv.weight.lora_b"])
    with pytest.raises(AssertionError):
        validate_gguf_lora_tensors([*gguf_names[:-2], "output.weight.lora_a", "output.weight.lora_b"])


def test_training_config_nogo_l2_l3_and_ple_cpu_pinning() -> None:
    ok = validate_training_config(base_model_id=DEFAULT_BASE_MODEL_ID, rank=32, lora_alpha=64)
    assert ok["safe_module_count"] == 190
    assert ok["use_rslora"] is False
    assert ok["use_dora"] is False
    assert ok["autocast_bf16"] is False

    # NO_GO-L3: 113.65 GB BF16 Qwen4 must be rejected.
    with pytest.raises(ValueError, match="NO_GO-L3"):
        validate_training_config(base_model_id="Qwen/Qwen4-35B-A3B", rank=32, lora_alpha=64)
    with pytest.raises(ValueError, match="NO_GO-L3"):
        validate_training_config(base_model_id=DEFAULT_BASE_MODEL_ID, rank=32, lora_alpha=64, autocast_bf16=True)

    # NO_GO-L2: rsLoRA, DoRA, bias != none, added special tokens must be rejected.
    with pytest.raises(ValueError, match="NO_GO-L2"):
        validate_training_config(base_model_id=DEFAULT_BASE_MODEL_ID, rank=32, lora_alpha=64, use_rslora=True)
    with pytest.raises(ValueError, match="NO_GO-L2"):
        validate_training_config(base_model_id=DEFAULT_BASE_MODEL_ID, rank=32, lora_alpha=64, use_dora=True)
    with pytest.raises(ValueError, match="NO_GO-L2"):
        validate_training_config(base_model_id=DEFAULT_BASE_MODEL_ID, rank=32, lora_alpha=64, bias="all")
    with pytest.raises(ValueError, match="NO_GO-L2"):
        validate_training_config(base_model_id=DEFAULT_BASE_MODEL_ID, rank=32, lora_alpha=64, add_special_tokens=True)

    dev_map = build_qwen4_device_map(_build_synthetic_qwen4_40layer_module_tree(), cpu_pin_ple=True)
    assert dev_map["model.language_model.layers.1.ple"] == "cpu"
    assert dev_map["model.visual"] == "cpu"
    assert dev_map["mtp"] == "cpu"
    assert dev_map["model.language_model.layers.1.linear_attn"] == 0
    assert dev_map["model.language_model.layers.1.mlp"] == 0
    assert dev_map["model.language_model.layers.3"] == 0

    disk_plan = plan_qwen4_training_disk_budget(include_iq3s_verify_gguf=True)
    assert disk_plan["within_exp06_200gb_killgate"] is True
    assert disk_plan["within_colab_236gb_limit"] is True


def test_ple_dedup_symlinks_rolling_cleanup_and_disk_budget(tmp_path: pathlib.Path) -> None:
    # 1. Verify exact disk math across all 4 Qwen4 quant tiers (<35 GiB peak, <<236 GB Colab limit).
    budget = plan_quant_matrix_disk_budget(DEFAULT_TIER_ORDER, keep_previous_trunk=False)
    assert budget["shared_ple_gib"] == pytest.approx(SHARED_PLE_BYTES / (1024**3), abs=0.01)
    assert budget["ple_dedup_savings_gib"] > 32.0
    assert budget["peak_total_gib"] < 35.0
    assert budget["within_35gib_peak_target"] is True
    assert budget["within_colab_236gb_limit"] is True

    # 2. Simulate full 4-tier rolling prepare with mock downloads (0 network, tiny dummy bytes).
    ple_payload = b"SYNTHETIC_QWEN4_SHARED_PLE_SHARD_CONTENT"
    ple_sha_prefix = hashlib.sha256(ple_payload).hexdigest()[:16]
    download_calls: list[str] = []

    def fake_download(repo_id: str, repo_path: str, dest: pathlib.Path) -> pathlib.Path:
        download_calls.append(repo_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if "00002-of-00002" in repo_path:
            dest.write_bytes(ple_payload)
        else:
            dest.write_bytes(f"TRUNK:{repo_path}".encode("utf-8"))
        return dest

    prev: str | None = None
    for tier in DEFAULT_TIER_ORDER:
        prep = prepare_quant_with_ple_dedup(
            tier,
            tmp_path,
            previous_tier=prev,
            keep_previous_trunk=False,
            download_fn=fake_download,
            verify_trunk_sha=False,
            expected_ple_sha_prefix=ple_sha_prefix,
            min_free_gib=0.0,
        )
        ple_link = pathlib.Path(prep["ple_symlink_path"])
        assert ple_link.is_symlink()
        assert ple_link.resolve() == (tmp_path / SHARED_PLE_FILENAME).resolve()
        assert pathlib.Path(prep["trunk_path"]).is_file()
        if prev is not None:
            prev_spec = QWEN4_QUANT_TIERS[prev]
            prev_trunk = tmp_path / prev / pathlib.Path(prev_spec.trunk_repo_path).name
            assert not prev_trunk.exists(), f"Previous trunk {prev} should be deleted before next tier"
        prev = tier

    # Shared PLE downloaded EXACTLY ONCE across all 4 tiers (1 PLE + 4 trunks = 5 calls total).
    ple_dls = [c for c in download_calls if "00002-of-00002" in c]
    assert len(ple_dls) == 1
    assert len(download_calls) == 5
    assert SHARED_PLE_SHA256_PREFIX == "419b93856e79a6f2"


def test_llama_server_argv_wikitext_block_and_skip_gate(capsys: pytest.CaptureFixture[str]) -> None:
    argv = build_qwen4_llama_server_argv(
        "/content/models/qwen4_gguf/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        lora_path="/content/out/qwen4_lora.gguf",
    )
    joined = " ".join(argv)
    for required in ("--jinja", "--lazy-mode on", "-fa on", "-ctk q8_0", "-ctv q8_0", "-c 32768", "-np 1", "--reasoning-budget 512", "--lora /content/out/qwen4_lora.gguf"):
        assert required in joined
    assert "--sleep-idle-seconds" not in joined

    # Defect #5 regression: --lora-scaled must emit ONE colon-separated FNAME:SCALE token.
    scaled_argv = build_qwen4_llama_server_argv(
        "/content/models/qwen4_gguf/UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
        lora_path="/content/out/qwen4_lora.gguf",
        lora_scale=0.75,
    )
    idx_sc = scaled_argv.index("--lora-scaled")
    assert scaled_argv[idx_sc + 1] == "/content/out/qwen4_lora.gguf:0.7500"
    assert "--lora" not in scaled_argv

    with pytest.raises(ValueError, match="NO_GO"):
        validate_benchmarks_list(["ragtruth_en", "wikitext-2"])
    with pytest.raises(ValueError, match="NO_GO"):
        validate_benchmarks_list(["Bi'anBench"])

    # CLI --plan-only dry run
    rc = matrix_main(["--plan-only"])
    assert rc == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert plan_out["disk_budget"]["within_35gib_peak_target"] is True

    # EXP-06 conditional skip-training gate check
    assert evaluate_exp06_skip_gate({"overall_pass_rate": {"mean": 0.94}, "unanswerable_hallucination_rate": 0.02})[
        "conditional_skip_training_triggered"
    ] is True
    assert evaluate_exp06_skip_gate({"overall_pass_rate": {"mean": 0.85}, "unanswerable_hallucination_rate": 0.02})[
        "conditional_skip_training_triggered"
    ] is False


def test_zero_secrets_private_paths_or_bare_colab_in_stage2_files() -> None:
    from benchmarks.freeze import FORBIDDEN_SECRET_PATTERNS

    repo_root = pathlib.Path(__file__).resolve().parents[2]
    owned_files = [
        repo_root / "stage2" / "shared" / "build_train_data.py",
        repo_root / "stage2" / "shared" / "test_train_data.py",
        repo_root / "stage2" / "qwen4" / "run_quant_matrix.py",
        repo_root / "stage2" / "qwen4" / "train_qwen4_lora.py",
        repo_root / "stage2" / "qwen4" / "test_stage2_qwen4.py",
    ]
    bare_colab_re = re.compile(r"(?<!-)\bcolab\s+(?:new|exec|upload|download|stop|rm|sessions|usage)\b")

    for fp in owned_files:
        txt = fp.read_text(encoding="utf-8")
        for pat in FORBIDDEN_SECRET_PATTERNS:
            m = pat.search(txt)
            assert m is None, f"Forbidden secret/host path pattern in {fp.name}: {m.group(0)!r}"
        assert not bare_colab_re.search(txt), f"Bare `colab` command found in {fp.name} (must use colab-alt)"


def test_format_chat_prompt_disables_qwen4_thinking_and_never_falls_back_silently() -> None:
    """Regression test for Defect #2: enable_thinking=False passed; template errors raise loudly."""
    seen_kwargs: dict[str, object] = {}

    class _Qwen4MockTok:
        def apply_chat_template(self, messages, **kwargs):
            seen_kwargs.clear()
            seen_kwargs.update(kwargs)
            if kwargs.get("enable_thinking", True):
                return "<|im_start|>assistant\n<think>\n"
            return "<|im_start|>assistant\n"

    out = _format_chat_prompt(_Qwen4MockTok(), [{"role": "user", "content": "hi"}])
    assert seen_kwargs.get("enable_thinking") is False
    assert seen_kwargs.get("add_generation_prompt") is True
    assert not out.rstrip().endswith("<think>")

    # On-policy thinking prefix closes <think>...</think> cleanly for thinking-matched DPO.
    out_think = _format_chat_prompt(
        _Qwen4MockTok(), [{"role": "user", "content": "hi"}], assistant_thinking_prefix="checking facts"
    )
    assert seen_kwargs.get("enable_thinking") is True
    assert out_think.endswith("<think>\nchecking facts</think>") or out_think.endswith("<think>checking facts</think>")

    # Opt-in full-trajectory reasoning DPO keeps <think> open for completions carrying </think> + JSON.
    out_sup = _format_chat_prompt(
        _Qwen4MockTok(), [{"role": "user", "content": "hi"}], supervise_thinking=True
    )
    assert seen_kwargs.get("enable_thinking") is True
    assert out_sup.rstrip().endswith("<think>")
    with pytest.raises(ValueError, match="mutually exclusive"):
        _format_chat_prompt(
            _Qwen4MockTok(),
            [{"role": "user", "content": "hi"}],
            assistant_thinking_prefix="x",
            supervise_thinking=True,
        )

    # Non-thinking tokenizer raising TypeError on enable_thinking retries cleanly without that kwarg.
    class _LegacyTok:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "<bos>user: hi\nassistant:"

    assert _format_chat_prompt(_LegacyTok(), [{"role": "user", "content": "hi"}]) == "<bos>user: hi\nassistant:"

    # Jinja TemplateError / ValueError must propagate rather than falling back to bogus <|system|> tags.
    class _BrokenTemplateTok:
        def apply_chat_template(self, messages, **kwargs):
            raise ValueError("Jinja TemplateError: conversation roles must alternate")

    with pytest.raises(ValueError, match="TemplateError"):
        _format_chat_prompt(_BrokenTemplateTok(), [{"role": "user", "content": "hi"}])

    # Unclosed trailing <think> tag must fail loudly.
    class _AlwaysThinkTok:
        def apply_chat_template(self, messages, **kwargs):
            return "<|im_start|>assistant\n<think>"

    with pytest.raises(RuntimeError, match="unclosed '<think>'"):
        _format_chat_prompt(_AlwaysThinkTok(), [{"role": "user", "content": "hi"}])


def test_long_prompt_truncation_preserves_dpo_and_sft_completions() -> None:
    """Regression test for Defect #3: prompts longer than max_seq_len must never wipe completions."""
    class _WordTok:
        eos_token = "<eos>"
        eos_token_id = 2

        def __call__(self, text: str, *, add_special_tokens: bool = False, truncation: bool = True, max_length: int = 2048):
            vocab_map = {"prompt_tok": 10, "chosen_ans": 21, "rejected_ans": 32, "<eos>": 2}
            toks = [vocab_map.get(w, 99) for w in text.replace("<eos>", " <eos>").split()]
            if truncation and len(toks) > max_length:
                toks = toks[:max_length]
            return {"input_ids": toks}

    tok = _WordTok()
    huge_prompt = " ".join(["prompt_tok"] * 3000)
    chosen_ids, p_len_c = build_prompt_completion_ids(
        tok, huge_prompt, "chosen_ans chosen_ans chosen_ans", max_seq_len=512, min_completion_tokens=128
    )
    rejected_ids, p_len_r = build_prompt_completion_ids(
        tok, huge_prompt, "rejected_ans rejected_ans", max_seq_len=512, min_completion_tokens=128
    )
    assert p_len_c == p_len_r == 384
    assert len(chosen_ids) <= 512 and len(rejected_ids) <= 512
    assert chosen_ids[:p_len_c] == rejected_ids[:p_len_r]
    assert chosen_ids[p_len_c:] == [21, 21, 21, 2]
    assert rejected_ids[p_len_r:] == [32, 32, 2]
    assert chosen_ids != rejected_ids

    # Middle-elision must preserve both leading header token and trailing assistant/<think> boundary token.
    class _TaggedTok:
        eos_token = "<eos>"
        eos_token_id = 2

        def __call__(self, text: str, *, add_special_tokens: bool = False, truncation: bool = True, max_length: int = 2048):
            m = {"SYS": 100, "MID": 50, "END_THINK": 200, "ANS": 300, "<eos>": 2}
            toks = [m.get(w, 77) for w in text.replace("<eos>", " <eos>").split()]
            if truncation and len(toks) > max_length:
                toks = toks[:max_length]
            return {"input_ids": toks}

    long_prompt = "SYS " + " ".join(["MID"] * 1000) + " END_THINK"
    full_ids, p_len = build_prompt_completion_ids(
        _TaggedTok(), long_prompt, "ANS", max_seq_len=128, min_completion_tokens=32
    )
    assert p_len == 96
    assert full_ids[0] == 100
    assert full_ids[p_len - 1] == 200
    assert full_ids[p_len:] == [300, 2]


def test_gradient_checkpointing_enables_input_require_grads_and_grpo_filters_sft_rows() -> None:
    """Regression tests for Defect #4 (input_require_grads) and Defect #6 (GRPO row filter)."""
    # Path A: standard HF model exposing enable_input_require_grads().
    calls: list[str] = []

    class _ModelWithMethod:
        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
            calls.append(f"gc:{gradient_checkpointing_kwargs}")

        def enable_input_require_grads(self):
            calls.append("input_require_grads")

    assert _enable_gradient_checkpointing_for_peft(_ModelWithMethod()) == "enable_input_require_grads"
    assert calls == ["gc:{'use_reentrant': False}", "input_require_grads"]

    # Path B: fallback embedding forward hook when enable_input_require_grads is absent.
    hooks: list[object] = []

    class _Emb:
        def register_forward_hook(self, fn):
            hooks.append(fn)

    class _ModelHookFallback:
        def gradient_checkpointing_enable(self):
            pass

        def get_input_embeddings(self):
            return _Emb()

    assert _enable_gradient_checkpointing_for_peft(_ModelHookFallback()) == "embedding_forward_hook"
    assert len(hooks) == 1

    # Defect #6: GRPO mode must filter out rlvr_verifiable=False SFT-only rows and fail if none remain.
    mixed = [
        {"id": "sft_1", "rlvr_verifiable": False, "reference_response": "summary"},
        {"id": "rlvr_1", "rlvr_verifiable": True, "reference_response": "cited"},
    ]
    assert [r["id"] for r in filter_rows_for_training_mode(mixed, "rlvr_grpo")] == ["rlvr_1"]
    assert [r["id"] for r in filter_rows_for_training_mode(mixed, "sft_warmup")] == ["sft_1", "rlvr_1"]
    with pytest.raises(ValueError, match="rlvr_verifiable=True"):
        filter_rows_for_training_mode([mixed[0]], "rlvr_grpo")
