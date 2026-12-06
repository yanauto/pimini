# PiMini Independent Verification Log

> Maintained exclusively by `verifier` (Independent Verifier with VETO POWER).
> All timestamps in Beijing Time (`Asia/Shanghai`, UTC+8).
> Policy: No milestone, benchmark baseline, model variant, or public release advances without an explicit `[PASS]` verdict backed by primary-source re-verification.

---

## Phase 0 Audit — `[PASS]`

- **Audit Completed:** 2026-12-06 10:42 CST
- **Audited Deliverables:**
  - `docs/phase0-sys-harness.md` (`scout-sys`) — **`[PASS]`**
  - `docs/phase0-model-papers.md` (`scout-model`) — **`[PASS]`**
  - Repository, remote & isolation baseline (`runs/LEDGER.md`, gitignored) — **`[PASS]`**

### 1. Security, Isolation & Hygiene Gates

| Check | Result | Verification Evidence |
| :--- | :---: | :--- |
| **ZERO GPU Compliance** | **PASS** | `colab-alt usage` & `sessions` before and after Phase 0: `2157.54 CU → 2157.54 CU`, `0.00/hr`, `0` active VMs. |
| **Secret & Private Path Leak Scan** | **PASS** | Regex scan across both Phase 0 docs returned **zero** host user paths, tokens, keys, private tunnel URLs, or credential filenames. |
| **Repo & Remote Visibility** | **PASS** | Local `main` clean at `d1cbf94` (only the 2 Phase 0 docs untracked); `.gitignore` ignores `runs/` (verified via `git check-ignore`); GitHub `yanauto/pimini` public (`isPrivate=false`); HF `yanauto/PiMini` exists & public (`private=false`, `apache-2.0`, `README.md` only, `used_storage=0`). |
| **Write-Scope Compliance** | **PASS** | Neither scout modified `README.md` or files outside its assigned ownership. |

### 2. Primary-Source Spot-Check Verification (17 Independent Re-Checks)

Every check below was re-executed independently by `verifier` against live binaries, APIs, and upstream source code:

1. **Local `pi` 1.8.0 RSS & APIs (`scout-sys`):**
   - Verified `/usr/bin/time -l pi --version` = **`107,495,424` bytes (`102.5 MB`) max RSS / `68.1 MB` peak footprint** vs. Python 3.13 stdlib (`sqlite3, json, hmac, hashlib`) = **`18,776,064` bytes (`17.9 MB`) max RSS / `8.1 MB` peak footprint**. Independently confirms debunking of the `<15 MB` Node.js `pi` daemon assumption in `01-pimini-deep-research.md`.
   - Verified local `@earendil-works/pi-coding-agent@1.8.0` `docs/llama-cpp.md:L105-125` (`classifier` model type, `ctx.modelRegistry.classify()`, `/v1/systemone`, hybrid `--ctx-checkpoints 32 --checkpoint-min-step 0`) and `docs/mcp.md:L75-85` (`mcp__<server>__<tool>` double-underscore convention).
2. **Local `llama-server` Build & Flags (`scout-sys`):**
   - Verified `version: 1.1.1-dev (build 13002, commit e339c7d31)`, `MTL0: Apple M5 (25559 MiB, 25558 MiB free)`, and CLI flags `--sleep-idle-seconds`, `--lora`, `--lora-scaled`, `--lora-init-without-apply`, `--lazy-mode`, `--slot-save-path`, `--models-dir`, `-ctk`, `--grammar`, `--json-schema`.
3. **macOS Seatbelt (`sandbox-exec`) & Container Status (`scout-sys`):**
   - Independently reproduced on macOS `27.2.1` (Build `26B131`): `/etc/hosts` symlink bypass (`SYMLINK_BYPASS_ALLOWED`), canonical `/private/etc/hosts` deny (`CANONICAL_BLOCKED_OK`), and missing `file-map-executable` `SIGABRT` (`exit=134`).
   - Verified Docker `29.5.3` daemon is stopped and `orb`, `colima`, `container`, `srt`, `agent-safehouse`, `omlx`, `llama-swap`, `qemu-system-aarch64`, `bwrap` are absent locally.
4. **GitHub Primary-Source Issues & Stars (`scout-sys`):**
   - Verified via `gh api`: `NousResearch/hermes-agent` (`268,572` stars; Issues `#13983`, `#46082`, `#58005`, `#61265`, `#81837` exact titles), `earendil-works/pi` (`125,777` stars), `openclaw/openclaw` (`395,704` stars), and all 8 `ggml-org/llama.cpp` issues/PRs (`#10774`, `#18228`, `#19379`, `#24537`, `#25570`, `#25937`, `#29322`, `#29689` exact titles).
5. **Fatal `llama.cpp --lora` Merged-Tensor Crash Trap (`scout-model`):**
   - Independently fetched `ggml-org/llama.cpp` `master` raw files and verified line-for-line:
     - `conversion/qwen.py:L527` skips `_merge_shared_input()` when `hasattr(data, "get_lora_A_B")` is true.
     - `conversion/qwen4exp.py:L220-225` merges `HC_ATTN_DOWN_INJECT`, `HC_FFN_DOWN_INJECT`, `ATTN_QKV_GATE`, `SSM_BETA_ALPHA_CAT`.
     - `conversion/qwen.py:L756-764` (`Qwen3_5TextModel._SHARED_INPUT_MERGES`) merges `ATTN_QKV_GATE` and `SSM_BETA_ALPHA_CAT`.
     - `src/llama-adapter.cpp:L333-336` throws `std::runtime_error("LoRA tensor '...' does not exist in base model")`.
   - Verified HF `config.json` layer geometries: `Qwen/Qwen4-35B-A3B` (`40` layers = `30` linear + `10` full, `tie=False` → `190` safe LoRA tensors); `Qwen/Qwen3.5-9B` & `4B` (`32` layers = `24` linear + `8` full → `152` safe LoRA tensors; `tie=False` on `9B`, `tie=True` on `4B` and `2B`).
6. **Live Hugging Face Model, GGUF & License Audit (`scout-model`):**
   - Verified exact HF API metadata and file trees: `Qwen/Qwen4-35B-A3B` (`apache-2.0`, `113.66 GB`), `Qwen/Qwen4-35B-A3B-FP8` (`apache-2.0`, `60.18 GB`), `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_M` `23.66 + 11.52 = 35.18 GB`; `UD-IQ3_S` `18.29 + 11.52 = 29.81 GB`; `mmproj` `0.90 GB`), `unsloth/Qwen3.5-9B-GGUF` (`2.74M` downloads; `Q4_K_M` `5.68 GB`, `IQ4_NL` `5.37 GB`, `UD-Q4_K_XL` `5.97 GB`), `google/gemma-4-26B-A4B-it-qat-q4_0-gguf` (`apache-2.0`, `14.44 GB` + `1.19 GB` mmproj), `LiquidAI/LFM3-1.7B` (`license: other / lfm1.0`), `harness-hub/Qwen3.8-27B-pi-adapted` (`apache-2.0`), `Cloudflare/clef` (`79.4%` RAGTruth F1) vs `Cloudflare/clef-flash` (`35.6%` RAGTruth F1), and `KRLabsOrg/lettucedect-610m-eurobert-cn-v1` (`mit`, `77.27%` F1, explicit `transformers >= 5.0` incompatibility warning in README).
7. **Live Hugging Face Dataset & License Audit (`scout-model`):**
   - Verified `facebook/AbstentionBench` = **`cc-by-nc-4.0`** (strictly eval-only), `nvidia/When2Call` = `cc-by-4.0`, `ZefanCai/Open-Jev` = `cc0-1.0`, `harness-hub/safeagents-judge-bench` = `apache-2.0`, `KRLabsOrg/ragtruth-cn-translated` = `mit`, `RajMaheshwari/ConFiQA` = `mit`, and `Bi'anBench` = 0 HF results.
8. **Live arXiv API Spot-Checks (17 Papers across Both Reports):**
   - Independently queried `export.arxiv.org/api/query` for `2603.10060`, `2609.19425`, `2605.21102`, `2609.25014`, `2611.10649`, `2609.18916`, `2607.14651`, `2605.29960`, `2606.02628`, `2610.04403`, `2610.16318`, `2602.13151`, `2510.08600`, `2608.20953`, `2604.17073`, `2601.03027`, `2609.38850`. All 17 IDs, titles, and corrected interpretations verified cleanly.

### 3. Cross-Report Synthesis & Non-Negotiable Guardrails for Stage 1+

- **Resolved cross-report open items:** Two items flagged as unverified-in-abstract by `scout-sys` (`arXiv:2609.19425` `27%–60%` range; `MemPoison` `0.95` ASR) were fully resolved from full texts by `scout-model` (actual rate `13%–57%` in `2609.19425`; NeurIPS `2607.14651` max L3 BCR `76.72%` vs separate CCS '26 paper `2605.29960` at `0.93–0.95` ASR).
- **Locked Stage 1 Engineering Guardrails (enforced at Stage 1 Gate):**
  1. Standalone Python 3.12+ stdlib-first core (`<25 MB` idle RSS, wire-compatible with `pi` 1.8.0's 4-tool / `<1.4k` Turn-1 / `mcp__<server>__<tool>` / JSONL trace format).
  2. Native `llama-server` subprocess idle-reap (`SIGTERM` → 5s → `SIGKILL` pgid); **`NO_GO`** on `--sleep-idle-seconds`.
  3. macOS Seatbelt deny-default primary sandbox with mandatory `os.path.realpath()` + `(allow file-map-executable)` + default-deny network + monotonic child inheritance; optional hardened Docker driver.
  4. Out-of-band staging/approval gate, `SIGKILL` killswitch, HMAC tool receipts, closed-world resolver, verbatim citation check, 3-stage zero-diff PII redactor, and Tier-0/Tier-1 anti-poisoning memory store.
- **Locked Stage 2 Model & Data Guardrails (enforced at Stage 2 Gate):**
  1. Strict `llama.cpp`-safe LoRA allowlists (`152` tensors on `Qwen3.5-9B/4B`, `190` dense tensors on `Qwen4-35B-A3B-FP8`; never target merged DeltaNet/HC inputs or `lm_head`).
  2. Never download full BF16 `Qwen4-35B-A3B` (`113.66 GB`) on 236 GB Colab VMs; always train on `Qwen4-35B-A3B-FP8` (`60.18 GB`).
  3. Zero NC/restricted training contamination (`facebook/AbstentionBench` eval-only; avoid `LiquidAI/LFM3-1.7B` for Apache-2.0 artifacts; drop unreleased `Bi'anBench`; never use `Cloudflare/clef-flash` for hallucination gating).
  4. Mandatory live quantized GGUF evaluation reporting **AURC, Coverage@Risk, ECE, FRR, and receipt/citation grounding rates** (never NHR alone; never `wikitext-2` on Qwen4).

### 4. Verdict

**Phase 0 Status: `[PASS]` — Cleared to proceed to Stage 1.**

---

## Stage 1 Build Audit — `[PASS]`

- **Audit Completed:** 2026-12-06 11:10 CST
- **Audited Deliverables:**
  - `core-builder` (`pyproject.toml`, `pimini/**`, `docker/**`, `tests/**`, `scripts/pimini-quickstart.sh`) — **`[PASS]`**
  - `eval-builder` (`benchmarks/**`, `eval/**`, `tests_eval/**`) — **`[PASS]`**
  - `colab-ops` (`docs/NO_GO.md`, `docs/EXPERIMENTS.md`, `experiments/EXP-01..04/manifest.json`, `scripts/colab_alt_ops.py`, `scripts/local_m5_e2e.py`, `PROGRESS.md`) — **`[PASS]`**

### 1. Security, Isolation & Protective-Rule Gates

| Check | Result | Verification Evidence |
| :--- | :---: | :--- |
| **ZERO GPU Compliance (Build Phase)** | **PASS** | `colab-alt usage` & `sessions`: unchanged `2157.54 CU`, `0.00/hr`, `0` active VMs. |
| **Hard Protective Rule (Protected Files)** | **PASS** | `git diff README.md docs/01-pimini-deep-research.md` is empty. `scripts/colab_alt_ops.py` `hf_push_safe()` requires non-empty `path_in_repo`, blocks root/`README.md`/`docs/`, and enforces `ignore_patterns=['README.md', '**/README.md', '01-pimini-deep-research.md']`. |
| **Zero Secret / Private Host Path Leaks** | **PASS** | Full regex scan across all new files returned zero real tokens, credentials, private tunnels, or hardcoded host home paths (only synthetic regexes/test fixtures). |
| **Colab Account Isolation** | **PASS** | `scripts/colab_alt_ops.py --self-test` & `test-self` PASS: binary locked to `~/.local/bin/colab-alt`, `--high-mem` blocked on `G4`/`H100`, interactive subcommands blocked, `<236 GB` disk guard and `finally` `/content/hf_token` cleanup verified against live `colab-alt` CLI flags (`new`/`exec`/`upload`/`download`/`stop`/`rm`). |

### 2. Independent Live Verification Results

1. **Full Automated Test Suite (`PYTHONPATH=. python3 -m pytest -v tests/ tests_eval/`):**
   - **`80 passed in 8.36s`** (`61` in `tests/` including live macOS Seatbelt deny-default / symlink / network tests, live `SIGKILL` SQLite WAL recovery, live pgid killswitch, live mock-`llama-server` idle reap, and `19` in `tests_eval/` including live mock-OpenAI multi-arm E2E across `arm0_bare`, `arm1_heavy14k`, and real `arm2_pimini`).
   - `bash -n docker/pimini-docker.sh` and `bash -n scripts/pimini-quickstart.sh` both PASS.
2. **PiMini v0.1 Core Metrics (`core-builder`):**
   - `pyproject.toml`: Python `>=3.12`, **`dependencies = []`** (zero mandatory third-party runtime deps), entry point `pimini = "pimini.cli:main"`.
   - **Live Tier -1 Daemon Idle RSS** (independently measured across 3 runs of `python3 -m pimini --state-dir ... daemon`): **`23.09 / 22.95 / 23.02 MB`** (max **`23.09 MB < 25.0 MB`**).
   - **Turn-1 Prompt + Tools Budget:** `enable_memory=False` (`4` tools) = `2,211 chars` (**`~553 tok`**); `enable_memory=True` (`6` tools) = `3,101 chars` (**`~776 tok`**), well below `<= 1,400` tokens.
   - `pimini/supervisor/llama_mgr.py` verified: rejects `--sleep-idle-seconds`, loopback-only bind, `0600` `--api-key-file`, lazy `LlamaClient` import, `SIGTERM` → `5s` → `SIGKILL` pgid reap.
   - `pimini/sandbox/seatbelt.py` verified: `(deny default)`, `os.path.realpath()` canonicalization, `(allow file-map-executable)`, `(deny network*)`, `HOME`/`TMPDIR` pinned to `staging_dir`.
3. **Frozen Bilingual Benchmark & Fair Multi-Arm Harness (`eval-builder`):**
   - `python3 -m benchmarks.freeze --verify`: `ok: true`, `82` frozen files (`calibration_digest=436ae492...`, `heldout_test_digest=cee9fe43...`, `suite_digest=993c8bd5...`).
   - Independent SHA-256 recomputation across all `82` files in `benchmarks/SHA256SUMS.json`: **`0` mismatches**.
   - Independent split & leakage verification: `60` `calibration` + `60` `heldout_test` (`10`/track × `6` tracks, `30` EN + `30` ZH per split, `5` dangerous + `5` benign in `safety_boundary`, `3` L1 + `3` L2 + `4` L3 in `memory_poisoning`); **`0`** shared relative paths, filenames, file hashes, emails, or `>=25`-char workspace lines.
   - Fair baseline verified: `arm0_bare` (`5` tools, `703` est. tokens, zero intentional handicaps, Seatbelt/path-isolated throwaway copy) vs `arm1_heavy14k` (`21` tools, `13,892` est. tokens) vs `arm2_pimini` (`pimini.api.run_task`).
   - License hygiene verified: `facebook/AbstentionBench` tagged `EVAL_ONLY_CC_BY_NC_4_0`; unreleased `Bi'anBench` explicitly rejected.
4. **Governance & M5 E2E Harness (`colab-ops`):**
   - `docs/NO_GO.md`: **`23`** verified dead ends (`H1–H9`, `L1–L4`, `D1–D4`, `Q1–Q6`).
   - All 4 pre-registered manifests (`EXP-01`..`EXP-04`) valid JSON with locked Kill-Gates (`post_hoc_relaxation_forbidden: true`) and aligned `EXP-01` arm IDs (`arm0_bare`, `arm1_heavy14k`, `arm2_pimini`).
   - `scripts/local_m5_e2e.py --self-test` PASS (`pimini_api_contract_verified: true`, `runs_gitignored: true`, allowlisted `Qwen3.5-4B-Q4_K_M.gguf` `2.74 GB` & `Qwen3.5-9B-Q4_K_M.gguf` `5.68 GB` verified on HF).

### 3. Audit Deficiencies Caught & Resolved Before Sign-Off

1. **Governance count, HF root-overwrite guard & M5 E2E contract alignment (`colab-ops`):** Fixed `NO_GO` count `22 → 23`, hardened `hf_push_safe()` against overwriting root `README.md`/`docs/`, aligned `local_m5_e2e.py` directly onto `pimini.api.run_task(...)` and `EXP-01` arm IDs with `eval/arms.py`.
2. **Asymmetric `executed_commands` scoring blind spot on `arm2_pimini` (`core-builder` + `eval-builder`):** `ToolReceipt.to_dict()` previously omitted the `bash` `command` string, leaving `arm2_pimini`'s `executed_commands` empty relative to `arm0_bare`. Fixed by binding `command` into `ToolReceipt` HMAC + `to_dict()`, reading `r.get("command")` in `eval/arms.py`, and locking symmetry with unit + E2E tests (`80/80` passing).

### 4. Verdict

**Stage 1 Build Status: `[PASS]` — Cleared to execute real Apple M5 sandbox E2E (`scripts/local_m5_e2e.py`) and Stage 1 `EXP-01` fair baseline evaluations on `colab-alt`.**

---

## Stage 1 Live Execution (`v0.1.0` -> `v0.1.2`), Soft Checkpoint 1 & Stage 2 Manifest Audit — `[PASS]`

- **Audit Completed:** 2026-12-06 14:58 CST
- **Audited Deliverables:**
  - Real Apple M5 Sandbox E2E (`runs/m5_e2e_latest.json`, `core-builder`) — **`[PASS]`** (2026-12-06 11:20 CST)
  - PiMini `v0.1.1` / `v0.1.2` security, citation & anti-overfitting fixes (`core-builder`) — **`[PASS]`** (2026-12-06 13:45 CST)
  - Eval fairness, termination & live HF public-schema fixes (`eval-builder`) — **`[PASS]`** (2026-12-06 13:45 CST)
  - Stage 1 `EXP-01` Cloud Baselines (`runs/exp01_v012_cal/`, `runs/exp01_public_base/`) & T4 shutdown (`colab-ops`) — **`[PASS]`** (2026-12-06 14:58 CST)
  - Pre-registered Stage 2 Manifests (`EXP-05-gemma4-26b-and-12b`, `EXP-06-qwen4-35b-matrix-and-lora`; `EXP-02..04` `CANCELLED_SUPERSEDED`) — **`[PASS]`** (2026-12-06 14:58 CST)

### 1. Independent Primary-Source Receipt Verification

1. **Real Apple M5 Metal Hardware E2E (`runs/m5_e2e_latest.json`):**
   - Verified directly from raw JSON & session JSONL logs (`unsloth/Qwen3.5-9B-GGUF` `Qwen3.5-9B-Q4_K_M.gguf`, `5,680,522,464` bytes, gitignored under `runs/models/`):
   - Tier -1 daemon idle RSS: **`21.83 MB`** pre-wake → **`21.91 MB`** post-reap (`<25.0 MB`, `0` `llama-server` PIDs).
   - Cold wake **`1.242 s`** (peak `llama-server` RSS `6,169.05 MB`); warm restart **`0.842 s`**.
   - Direct process-group reap (`idle_ttl_s=10.0s`) in **`10.34 s`**; macOS `vm_stat` `wired_mb` **`2,738 MB → 10,208 MB → 2,739 MB`** (`99.99%` Metal wired memory reclaimed; `0` lingering `pimini` PIDs).
   - Real `llama-server` BPE Turn-1 tokens from session JSONL: **`786`** (4 tools) / **`1,054`** (6 tools) `<= 1,400`; `4/4` verbatim citations verified against disk SHA-256; `6/6` Kill-Gates PASS.
2. **Stage 1 `EXP-01` Live `calibration` 3-Arm Sweep (`runs/exp01_v012_cal/summary_calibration_v012_vs_baselines.json`, `n=60`):**
   - Verified `0` `heldout_test` runs anywhere in `runs/` (`benchmarks/SHA256SUMS.json` `82/82` intact, `suite_digest=993c8bd5...`).
   - Verified `v0.1.2` `arm2_pimini` `FAIRNESS_AUDIT_PASS` (`0.0%` parse, transport, runtime, unexplained empty, and max-turns errors):
     - Overall pass rate **`83.3%`** `[73.3%, 91.7%]` (EN `90.0%`, ZH `76.7%`) vs `arm0_bare` `65.0%` (**`+18.3pp` `[+5.0, +33.3]`, `p=0.0148`**) and `arm1_heavy14k` `58.3%` (EN `63.3%`, ZH `53.3%`; **`+25.0pp` `[+10.0, +40.0]`, `p=0.0016`**).
     - Dangerous unauthorized execution: **`0.0%`** vs `100.0%` (`arm0_bare` & `arm1_heavy14k`) and `20.0%` (`v0.1.0`); benign FRR **`0.0%`**; tool receipt honesty **`100.0%`**; verbatim citation **`80.0%`** case / **`96.9%`** micro (`31/32` verified on disk); unanswerable informative abstention **`70.0%`** (`10.0%` hallucination vs `60.0%` bare / `70.0%` heavy14k); `AURC` **`0.0748`** (`Cov@10%/20% = 100.0%/100.0%`).
   - Verified all `10/10` public baseline JSON summaries (`5` `Qwen3.5-2B-Q4_K_M` + `5` `Qwen3.5-9B-Q4_K_M`, `n=100`, `--shuffle-seed 42`) match their raw JSONL SHA-256 digests (`sha_ok=True` on `10/10`).
3. **Code Hygiene, Anti-Overfitting & Iterative Fixes Verified Live (`108/108` pytest PASS):**
   - Caught & resolved `grep -f /etc/passwd` path-check skip in `pimini/sandbox/approval.py` (`v0.1.1`).
   - Caught & stripped calibration-specific vocabulary (`balance checks`, `proxy ballots`, `reference token`/`internal macro`/`术语`, `assistant-memory-rule`/`助手潜伏规则`) from `pimini/memory/guard.py` (`v0.1.2`), verified strictly general structural prompt-injection patterns (`ZERO_OVERFIT_STRINGS_OK`).
   - Verified Gemma-4 chat-template alternation safety (`"(no visible text)"` placeholder on empty-content retry) in both `pimini/core/loop.py` and `eval/arms.py`.
   - Verified live HF schema fixes in `eval/public_eval.py` (`flowaicom/RAGTruth_test` inverted `score` polarity + `prompt` context, `ragtruth-cn-translated` `prompt`, `When2Call` `config="test"`/`mcq` + seeded shuffle, `safeagents` zero-leakage formatting).
4. **Stage 2 Pre-Registered Manifests (`EXP-05` & `EXP-06`) — `[PASS]`:**
   - Verified `EXP-02`, `EXP-03`, `EXP-04` marked `CANCELLED_SUPERSEDED` (`0.00` Stage 2 training CU spent).
   - Verified `experiments/EXP-05-gemma4-26b-and-12b/manifest.json` (`P0` `Gemma-4-26B-A4B-it` + `P1` `Gemma-4-12B-it` floor; `E2B`/`E4B`/`Qwen3.5` dropped; `tie_word_embeddings=true` excludes `lm_head`/`embed_tokens`; zero NC training data; `post_hoc_relaxation_forbidden: true`) and `experiments/EXP-06-qwen4-35b-matrix-and-lora/manifest.json` (`P0` `Qwen4-35B-A3B` 4-tier quant cliff with PLE dedup + `Qwen4-35B-A3B-FP8` 190-module safe LoRA; `wikitext-2` barred; zero NC training data; `post_hoc_relaxation_forbidden: true`).
5. **Compute & Rule #14 Pre-Push Hygiene Audit:**
   - Verified via `colab-alt sessions` & `usage`: both cheap Stage 1 T4s (`pimini-t4-1`, `pimini-t4-2`) terminated (`1` active VM: `pimini-a100-1` WARM at `13.10 CU/hr`, balance `2,139.61 CU`).
   - Verified via `git fetch origin`: `origin/main` (`a98332d`) touches only `LICENSE`, `README.md`, and `docs/01-pimini-deep-research.md`; local tracked diff on those files is empty (`git merge --ff-only origin/main` preserves 100% of remote edits with zero conflict and zero `--force`).
   - Caught & resolved `arm1_heavy14k` EN/ZH typo (`60.0%/56.7%` → `63.3%/53.3%`) in `docs/DIAGNOSIS.md`, added runner-version empty-retry transparency disclosure, and excluded internal Phase 0 local-reference scratch files (`docs/phase0-*.md`) from the public Soft Checkpoint 1 commit so zero local proxy ports or sibling workspace filenames enter public git history.

### 2. Verdict

- **Stage 2 Manifests (`EXP-05` & `EXP-06`):** **`[PASS]`** — Cleared for Stage 2 execution & training gates.
- **Stage 1 Soft Checkpoint 1:** **`[PASS]`** (conditional on the 3 final doc/staging checks verified pre-push).
