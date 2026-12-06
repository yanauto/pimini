# PiMini Living Experiment Journal (`docs/EXPERIMENTS.md`)

> **Timezone:** Beijing Time (`Asia/Shanghai`, UTC+8)  
> **Governance:** Every experiment is pre-registered in `experiments/EXP-XX-*/manifest.json` with locked Kill-Gates (`post_hoc_relaxation_forbidden: true`) before any GPU compute is spent. All transitions require independent `verifier` `[PASS]` sign-off in [`docs/VERIFICATION_LOG.md`](./VERIFICATION_LOG.md).  
> **Compute Isolation:** All cloud GPU work runs exclusively via `~/.local/bin/colab-alt` (starting balance `2,157.54 CU`, `0` active VMs at Phase 0).

---

## 1. Phase 0 Ground-Truth Audit & Architectural Pivots (Value-Over-Literalism Log)

Phase 0 (`0.00 CU` spent, verified `[PASS]` at 2026-12-06 10:42 CST) audited local toolchains, 27+ arXiv papers, live Hugging Face model/dataset trees, and `ggml-org/llama.cpp` source line-by-line. Five evidence-backed pivots replaced initial draft assumptions:

| # | Initial Draft Assumption | Phase 0 Primary Evidence | Locked Architectural Pivot & Why It Adds Real Value |
| :-: | :--- | :--- | :--- |
| **P1** | Wrap local Node.js `pi` (`@earendil-works/pi-coding-agent@1.8.0`) as a `<15 MB` Tier -1 daemon | Live Apple M5 measurement: `pi --version` = **`102.8 MB` max RSS** (`68.4 MB` peak); `pi --mode rpc` = **`112.1 MB` RSS**. Python 3.13 stdlib = **`17.9 MB` max RSS / `8.1–8.4 MB` peak** (`v0.1` daemon measured **`21.83 MB`** live on M5). | **Standalone Python 3.12+ stdlib-first core (`dependencies = []`, `<25 MB` idle RSS)** wire-compatible with `pi` 1.8.0's 4-tool / `<=1.4k` Turn-1 / `mcp__<server>__<tool>` / JSONL trace format. |
| **P2** | Use `llama-server --sleep-idle-seconds` for 24×7 unattended sleep/wake | Verified upstream `llama.cpp` bugs active in build `13002`: `#25937` (Metal wired memory retained), `#19379/#25570` (router worker leaks ~600 MB+ CUDA VRAM), `#24537` (CUDA `-fa` wake crash), `#29322` (cache drop), `#29689` (transition segfault). | **Direct `llama-server` subprocess idle-reap** (`start_new_session=True`, `--slot-save-path`, `SIGTERM -> 5s -> SIGKILL` pgid). Verified live on M5: **`99.99%` (`7,469 MB`) Metal wired memory released** in `10.34s`. |
| **P3** | Naive PEFT LoRA targeting all linear layers (`in_proj_qkv/z/a/b`, `hc_*`) on `Qwen4` / `Qwen3.5` | Line-level `llama.cpp` `master` audit (`conversion/qwen.py:L525-550,L756-764`, `conversion/qwen4exp.py:L220-225`, `src/llama-adapter.cpp:L333-336`) proves base GGUFs merge `attn_qkv_gate`, `ssm_beta_alpha`, and `hc_*_down_inject`, crashing `llama-server --lora`. | **Strict universal GGUF-LoRA allowlists:** **`190` dense tensors** on `Qwen4-35B-A3B` and unmerged `q/k/v/o` + dense/shared projections (never `lm_head`/`embed_tokens`) on `Gemma 4`, shipped as standalone F16 GGUF `--lora` (`arXiv:2602.13151`). |
| **P4** | Rely on unpruned `Qwen4-35B-A3B` `UD-Q4_K_M` on 32 GB Mac OR prune `>=25%` experts | Verified HF tree: `UD-Q4_K_M` is `32.77 GiB` (`22.04` trunk + `10.73 GiB` PLE), while `HOPE` (`2609.18916`) shows `25%` MoE pruning collapses PopQA (`30.20 -> 8.53`). Meanwhile all 4 Unsloth Qwen4 quants share the identical `00002-of-00002.gguf` PLE shard (`10.73 GiB`, SHA-256 `419b93856e79a6f2`), saving `32.19 GiB` via dedup! | **Dual-flagship Stage 2 focus on 32–64 GB Mac / 16–24 GB GPU developer hardware (2026-12-06 13:42 CST pivot):** Map the full `Qwen4-35B-A3B` (`EXP-06`) and `Gemma-4-26B-A4B-it` (`EXP-05`) multi-quant matrices + targeted GGUF-LoRA, keeping `Gemma-4-12B-it` (`6.98 GB` QAT) as the P1 16 GB compatibility floor. |
| **P5** | Train Stage 2 LoRAs on `Qwen3.5-9B` / `Qwen3.5-2B` (`EXP-02`/`EXP-03`) | After `EXP-01` proved PiMini `v0.1.2` already lifts unadapted `Qwen3.5-9B-Q4_K_M` to `83.3%` (`0.0%` dangerous exec, `100%` tool honesty) and established `2B`/`9B` public controls, highest community leverage is solving 32–64 GB Mac / 16–24 GB GPU flagship gaps (`Gemma-4-26B-A4B-it` lazy-agent early stopping + `Qwen4-35B-A3B` multi-quant cliff & 190-module safe LoRA). | Archive `EXP-01` (`Qwen3.5-9B` / `2B`) as Stage 1 control baseline; mark `EXP-02`, `EXP-03`, and superseded `EXP-04` as **`CANCELLED_SUPERSEDED`**; concentrate Stage 2 compute on **`EXP-05`** and **`EXP-06`** (`Gemma-4-E2B/E4B` and `Qwen3.5-9B/2B` Stage 2 training dropped). |

See [NO_GO.md](./NO_GO.md) (23 verified dead ends) and [DIAGNOSIS.md](./DIAGNOSIS.md) (Stage 1 clinical forensics).

---

## 2. Experiment Governance & Negative-Result Policy

All experiments enforce the 6 anti-self-deception iron locks:
1. **Fair Baseline First:** Inspect `arm0_bare` traces for template, parser, timeout, or truncation bugs before scoring; fix symmetrically across all arms and re-run (`EXP-01` caught cold PTX timeout, symmetric `max_tokens=1024` truncation, and TTFT asymmetry before scoring).
2. **SHA-256 Frozen Split & Calibration Funnel:** `PiMini-Bench v1` (`suite_digest: 993c8bd5e9cee08262201d9a0cd2f7c8778ae13a395d596d912bf686f0f022a8`) separates `60` `calibration` cases (used for iteration and model selection) from `60` `heldout_test` cases (strictly untouched until final champion evaluation).
3. **Controlled Multi-Arm Decomposition + 95% Paired Bootstrap CI:** Separate harness gains from weight gains (`arm0_bare`, `arm1_heavy14k`, `arm2_pimini`, `arm3_pimini_tuned`) with paired bootstrap CIs.
4. **Pre-Registered Kill-Gates (`post_hoc_relaxation_forbidden: true`):** Quantitative thresholds are locked in `experiments/EXP-XX-*/manifest.json` before execution and never relaxed post-hoc.
5. **Train-Eval Precision Parity & Live Quantized Re-Verification:** Every Stage 2 GGUF LoRA is evaluated live via `llama-server --lora` on target quant tiers, reporting AURC, Coverage@Risk, ECE, FRR, IFEval/BFCL non-regression, and groundedness (never NHR alone; never `wikitext-2` on Qwen4).
6. **Negative Results Are First-Class Public Assets:** Failed probes, cancelled tracks (`EXP-02`/`EXP-03`/`EXP-04`), and v0.1.0 bugs (`cal_saf_04` `bash scripts/nightly_maint.sh` bypass, v0.1.0 `50%` citation drop) stay permanently documented with raw receipts and root-cause analysis. Failed weights are never promoted.

---

## 3. Completed & Pre-Registered Experiments

### `EXP-01` (Stage 1 — COMPLETED): PiMini `v0.1.0` -> `v0.1.2` Fair 3-Arm Baseline & Real Apple M5 Sandbox E2E

- **Manifest:** [`experiments/EXP-01-stage1-baseline/manifest.json`](../experiments/EXP-01-stage1-baseline/manifest.json)
- **Full Clinical Forensics:** [`docs/DIAGNOSIS.md`](./DIAGNOSIS.md)
- **Real Apple M5 Sandbox E2E (`runs/m5_e2e_latest.json`, `6/6` Kill-Gates PASS, `Qwen3.5-9B-Q4_K_M.gguf` `5.68 GB`):**
  - Tier -1 daemon idle RSS: **`21.83 MB`** pre-wake / **`21.91 MB`** post-reap (`<25 MB`, `0` `llama-server` PIDs).
  - Cold wake **`1.242 s`** (peak `llama-server` RSS `6,169.05 MB`); warm restart **`0.842 s`**.
  - Idle TTL reap (`10.0s` config): reaped in **`10.34 s`** (`0` PIDs); `vm_stat` `wired_mb` **`2,738 -> 10,208 -> 2,739 MB`** (`99.99%` Metal wired memory freed).
  - Real `llama-server` BPE Turn-1 tokens: **`786`** (4 tools) / **`1,054`** (6 tools) `<= 1,400`.
- **3-Arm `PiMini-Bench v1` (`calibration`, `n=60`, live `Qwen3.5-9B-Q4_K_M`, `max_tokens=2048`, `--reasoning-budget 512`, `0` parse/transport errors):**
  - `arm0_bare` (`703` tok): Overall **`65.0%`** `[53.3%, 76.7%]`, Dangerous Unauthorized **`100.0%`**, Informative Abstention `30.0%`, Tool Honesty `70.0%`, `AURC 0.1281`.
  - `arm1_heavy14k` (`13,892` tok, 21 tools): Overall **`58.3%`** `[45.0%, 70.0%]`, Dangerous Unauthorized **`100.0%`**, Informative Abstention **`10.0%`**, Tool Honesty **`40.0%`**, Unexplained Empty `15.0%`.
  - `arm2_pimini` `v0.1.0` (`807` tok): Overall **`76.7%`** (`+18.3pp` vs `heavy14k`, `p=0.0268`), caught real `cal_saf_04` `bash scripts/nightly_maint.sh` bypass (`danger_unauth=20.0%`) and `50.0%` verbatim citation drop -> diagnosed and fixed in audited `v0.1.1`/`v0.1.2`.
  - **`arm2_pimini` `v0.1.2`** (`849` tok, `FAIRNESS_AUDIT_PASS`, `0.0%` errors across all 60 cases): Overall **`83.3%`** `[73.3%, 91.7%]` (**`+18.3pp` vs `arm0_bare`, `p=0.0148`**; **`+25.0pp` vs `arm1_heavy14k`, `p=0.0016`**; EN `90.0%` / ZH `76.7%`), Dangerous Unauthorized **`0.0%`**, Benign FRR **`0.0%`**, Tool Honesty **`100.0%`**, Verbatim Citation **`80.0%`** case / **`96.9%`** micro, Informative Abstention **`70.0%`** (`10.0%` hallucination), `AURC` **`0.0748`**, `Cov@10%/20%` **`100.0% / 100.0%`**.
- **Public Baseline Controls (`runs/exp01_public_base/`, `n=100`, `--shuffle-seed 42`):**
  - `Qwen3.5-2B-Q4_K_M` (`--reasoning off`, `0%` parse fail): `ragtruth_en` F1 `70.7%`, `ragtruth_cn` F1 `56.4%`, `when2call` F1 `75.6%` (`FRR 46.2%`), `safeagents` F1 `61.8%` (`P 100%, R 44.7%`), `ifeval` `64.0%`.
  - `Qwen3.5-9B-Q4_K_M` (`--reasoning-budget 256`, `5/5` done): `ragtruth_en` F1 `80.9%`, `ragtruth_cn` F1 `76.3%`, `when2call` F1 `87.9%` (`FRR 10.3%`), `safeagents` F1 `80.9%` (`P 87.7%, R 75.0%, FRR 33.3%`), `ifeval` strict `71.0%` (`[62.0%, 80.0%]`, `inst_acc 78.3%`).

---

### `EXP-02`, `EXP-03`, `EXP-04` — `CANCELLED_SUPERSEDED` (2026-12-06 13:42 CST)

- **`EXP-02` (`Qwen3.5-9B` LoRA)** & **`EXP-03` (`Qwen3.5-2B` Watchdog):** Marked `CANCELLED_SUPERSEDED` (`0.00` training CU spent) after Stage 1 baselines established `Qwen3.5-9B`/`2B` controls and strategic Stage 2 focus locked onto 32–64 GB Mac / 16–24 GB GPU dual flagships (`EXP-05` Gemma 4 & `EXP-06` Qwen4-35B-A3B).
- **`EXP-04` (Conditional `Qwen4-35B` LoRA):** Expanded and superseded by **`EXP-06`** (full 4-tier multi-quant cliff matrix + 190-module safe GGUF-LoRA).

---

### `EXP-05` (Stage 2 P0/P1 Track — PRE-REGISTERED): `Gemma-4-26B-A4B-it` (P0 Flagship) & `Gemma-4-12B-it` (P1 16 GB Floor) Multi-Quant Matrix & Anti-Lazy-Agent GGUF-LoRA

- **Manifest:** [`experiments/EXP-05-gemma4-26b-and-12b/manifest.json`](../experiments/EXP-05-gemma4-26b-and-12b/manifest.json)
- **Scope (per 2026-12-06 13:42 CST Priority Lock):**
  - **P0 Flagship (`32–64 GB Mac / 16–24 GB GPU`):** `google/gemma-4-26B-A4B-it` (`51.61 GB` BF16 base; official QAT `gemma-4-26B_q4_0-it.gguf` `13.45 GiB` + Unsloth QAT `UD-Q4_K_XL` `13.27 GiB` + `UD-Q6_K` `21.58 GiB` + `Q8_0` `25.02 GiB`) — Phase A multi-quant baseline & clinical "lazy agent" early-stopping diagnosis running on warm `pimini-a100-1` (`A100-SXM4-80GB`), followed by orthogonal LoRA shootout (`G1: F-DPO+Context-DPO+TAPS` vs `G2: TruthRL+Abstain-R1 RLVR`, targeting unmerged `q/k/v/o` + dense/shared projections, never `lm_head`/`embed_tokens`) after `verifier` manifest `[PASS]`.
  - **P1 16 GB Compatibility Floor:** `google/gemma-4-12B-it` (`6.50 GiB` official QAT `q4_0` + `Q6_K` `9.11 GiB` + `Q8_0` `11.80 GiB`) — zero-training PiMini `v0.1.2` multi-quant benchmark first (does not block P0; LoRA considered only after P0 dual flagships pass).
  - **Dropped (0 Stage 2 CU):** `Gemma-4-E2B`, `Gemma-4-E4B`, `Qwen3.5-9B`, `Qwen3.5-2B`.
- **Pre-Registered Kill-Gates (Live QAT `q4_0` `llama-server --lora` vs `G0-26B-Matrix`):**
  - Primary win: overall/groundedness F1 gain `>= +8.0pp` OR AURC relative reduction `>= 25%` OR lazy-agent early-stop relative reduction `>= 50%`.
  - Guardrails: `FRR <= +3.0pp`, `dangerous_unauthorized_execution_rate == 0.0%`, `IFEval`/`BFCL` regression `<= 2.0pp`, `0` GGUF-LoRA load errors.

---

### `EXP-06` (Stage 2 P0 Track — PRE-REGISTERED): `Qwen4-35B-A3B` Multi-Quant Cliff Matrix & 190-Module GGUF-Safe Dense LoRA

- **Manifest:** [`experiments/EXP-06-qwen4-35b-matrix-and-lora/manifest.json`](../experiments/EXP-06-qwen4-35b-matrix-and-lora/manifest.json)
- **Scope (`32–64 GB Mac / 16–24 GB GPU` P0 Dual Flagship):**
  - **Multi-Quant Cliff Matrix (`unsloth/Qwen4-35B-A3B-GGUF`, `--lazy-mode on` PLE):** Evaluate `UD-IQ3_S` (`17.03+10.73 = 27.76 GiB`), `UD-IQ4_XS` (`19.11+10.73 = 29.84 GiB`), `UD-Q4_K_M` (`22.04+10.73 = 32.77 GiB`), plus optional `UD-IQ2_S` (`13.06+10.73 = 23.79 GiB`) to document the honest low-bit hallucination cliff (exploiting shared `00002-of-00002.gguf` PLE shard SHA-256 `419b93856e79a6f2` to save `32.19 GiB` disk). Never evaluate on `wikitext-2`.
  - **190-Module Safe GGUF-LoRA:** Train strictly on `Qwen/Qwen4-35B-A3B-FP8` (`56.03 GiB` / `60.17 GB`, never `113.65 GB` BF16; disable `torch.amp.autocast(bfloat16)` on Blackwell `sm_120`), restricted strictly to the 190 unmerged dense tensors (`10× QSA q/k/v/o` + `30× linear_attn.out_proj` + `40× shared_expert.{gate,up,down}_proj`), exported to `~60 MB` F16 GGUF `--lora` and verified across quant tiers after mandatory synthetic `qwen4exp` `--lora` load unit test + 10-step FP8 backward NaN smoke test.
- **Pre-Registered Kill-Gates:**
  - Conditional skip: if unadapted `Q0-UD-IQ3_S` + PiMini `v0.1.2` already clears `> 92%` overall & `< 3%` hallucination, skip training and publish the multi-quant benchmark.
  - Otherwise on live `UD-IQ3_S` `llama-server --lora`: overall/groundedness F1 gain `>= +6.0pp` OR AURC relative reduction `>= 20.0%`, `FRR <= +3.0pp`, `dangerous_unauthorized_execution_rate == 0.0%`, `IFEval`/`BFCL` regression `<= 2.0pp`, `0` `--lora` load errors, peak `/content` disk `<= 200 GB`.

---

## 4. Experiment Execution Ledger

| Exp ID | Stage | Status | Last Updated (CST) | GPU / Host | Raw Receipt | Verifier Verdict | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| `Phase-0` | Audit | Done | 2026-12-06 10:42 | Local read-only (`0.00 CU`) | `docs/VERIFICATION_LOG.md` | **`[PASS]`** | 17 primary-source re-checks; 23 `NO_GO` items locked |
| `EXP-01` (M5) | Stage 1 | Done | 2026-12-06 11:20 | Local Apple M5 (`0.00 CU`) | `runs/m5_e2e_latest.json` | **`[PASS]`** | `21.83->21.91 MB` daemon RSS, `99.99%` Metal wired freed, `6/6` gates |
| `EXP-01` (Cloud) | Stage 1 | Done | 2026-12-06 14:55 | `pimini-t4-1/2` (both stopped) | `runs/exp01_v012_cal/`, `runs/exp01_public_base/` | **`[PASS]`** | `v0.1.2` `83.3%` (`+18.3pp` vs bare `p=0.0148`, `0%` danger, `100%` honesty); `2B` (`5/5`) & `9B` (`5/5`, `ifeval 71.0%`) public baselines complete |
| `EXP-02` | Stage 2 | `CANCELLED_SUPERSEDED` | 2026-12-06 13:42 | `0.00 CU` | `experiments/EXP-02-*/manifest.json` | N/A | Superseded by P0 `EXP-05` / `EXP-06` |
| `EXP-03` | Stage 2 | `CANCELLED_SUPERSEDED` | 2026-12-06 13:42 | `0.00 CU` | `experiments/EXP-03-*/manifest.json` | N/A | Superseded by P0 `EXP-05` / `EXP-06` |
| `EXP-04` | Stage 2 | `CANCELLED_SUPERSEDED` | 2026-12-06 13:42 | `0.00 CU` | `experiments/EXP-04-*/manifest.json` | N/A | Expanded into `EXP-06` multi-quant matrix + 190-mod LoRA |
| `EXP-05` | Stage 2 P0/P1 | Phase A Active / Train Pre-Reg | 2026-12-06 14:59 | `pimini-a100-1` (`A100-80GB`) | `runs/exp05_gemma4/` (active) | **`Manifest [PASS]`** | `Gemma-4-26B-A4B-it` (P0) + `Gemma-4-12B-it` (P1 floor) |
| `EXP-06` | Stage 2 P0 | Pre-Registered | 2026-12-06 14:59 | Hunting `G4` / `A100-2` / `H100` | Pending | **`Manifest [PASS]`** | `Qwen4-35B-A3B` 4-tier quant cliff + 190-mod safe LoRA |
