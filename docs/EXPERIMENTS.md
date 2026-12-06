# PiMini Living Experiment Journal (`docs/EXPERIMENTS.md`)

> **Last Updated:** 2026-12-06 20:50 CST (`Asia/Shanghai`, UTC+8)  
> **Governance:** Every experiment is pre-registered in `experiments/EXP-XX-*/manifest*.json` with locked Kill-Gates (`post_hoc_relaxation_forbidden: true`) before any GPU compute is spent. All transitions require independent `verifier` `[PASS]` sign-off in [`docs/VERIFICATION_LOG.md`](./VERIFICATION_LOG.md).  
> **Compute Isolation:** All cloud GPU work runs exclusively via `~/.local/bin/colab-alt` (starting balance `2,157.54 CU`; balance `2,007.79 CU` at `20:44 CST` with `2` warm Stage 3 GPUs `pimini-a100-1` + `pimini-g4-1` under hold-GPU order).

---

## 1. Phase 0 -> Stage 3 Architectural Pivots (Value-Over-Literalism Log)

Every major architectural pivot below was driven by primary-source measurements or live experimental falsification:

| # | Earlier Assumption | Verified Empirical Evidence | Locked Architectural Pivot |
| :-: | :--- | :--- | :--- |
| **P1** | Wrap host Node.js `pi` as an always-on `<15 MB` daemon | Live M5 measurement: idle Node `pi --mode rpc` = **`112.1 MB` RSS** vs Python 3.13 stdlib **`17.9 MB`**. However, stopping BOTH `pi` AND `llama-server` on idle TTL gives **`22.8 MB` idle daemon RSS** while letting end users keep real `pi` 1.8.0's full TUI/session tree! | **Stage 1 (`v0.1.2`):** Python stdlib-first core (`21.83 MB`). **Stage 3 (`v0.2`, `[PASS]`):** Isolated MIT `pi` 1.8.0 fork (`pi-fork/`, zero host `~/.local/bin/pi` or `~/.pi/` dependency) + zero-dep native TS extension (`pimini-pi-ext/`) + 1:1 wire-identical Python Headless Gym (`pimini/core/pi18_contract.json`), reaping BOTH `pi` and `llama-server` on idle (`22.8 MB` RSS, `100.0%` Metal wired freed). |
| **P2** | Use `llama-server --sleep-idle-seconds` for 24×7 sleep/wake | Active upstream bugs (`#25937`, `#19379`, `#25570`, `#24537`, `#29322`, `#29689`). | **Direct subprocess pgid idle-reap** (`SIGTERM -> 5s -> SIGKILL`). Verified live on Apple M5: `99.99%` (`v0.1`) and **`100.0%`** (`v0.2`, `3,328 -> 13,050 -> 3,222 MB`) Metal wired memory released. |
| **P3** | Naive PEFT LoRA on all linear layers (`in_proj_qkv/z/a/b`, `hc_*`, `lm_head`) | Line-level `llama.cpp` audit (`NO_GO.md` L1): merged DeltaNet/HC tensors crash `llama-server --lora`; `Gemma 4` has `tie_word_embeddings=true` and `kbit` upcasts 3D MoE experts to FP32. | **Verified safe unmerged allowlists:** **`190` dense modules (`380` tensors, `43.15 MB`)** on `Qwen4-35B-A3B-FP8` (`--no-cpu-pin-ple`, `55.21 GiB` VRAM, `0` NaNs) and **`205` text modules (`410` tensors, `70.93 MB`)** on native BF16 `Gemma-4-26B-A4B-it` (`0` NaNs, `0` load errors across all quants). |
| **P4** | Train Stage 2 LoRAs on `Qwen3.5-9B` / `2B` (`EXP-02`/`EXP-03`) or prune MoE experts | `EXP-01` lifted frozen `Qwen3.5-9B` to `83.3%` (`0%` danger, `100%` honesty); `HOPE` shows `25%` MoE pruning wrecks PopQA (`30.20 -> 8.53`). Meanwhile Stage 2 proved **`Qwen4-35B-A3B` `UD-IQ2_S` (`14.35 GiB` VRAM)** has **zero 2-bit cliff** (`95.0%` on `v1`, `88.9%` `ragtruth_en`). | Retire `EXP-02..04` (`CANCELLED_SUPERSEDED`); focus 32–64 GB Mac / 16–24 GB GPU dual flagships **`Qwen4-35B-A3B`** & **`Gemma-4-26B-A4B-it`** (plus `Gemma-4-12B-it` 16 GB floor). |
| **P5** | Off-policy single-turn static DPO (`enable_thinking=False`) + 40-file `PiMini-Bench v1` | Stage 2 falsified off-policy single-turn DPO (`EXP-05 G1` caused premature stop `L3 0%`; `EXP-06B v1/v2` failed on thinking mismatch/truncation; `v3` broke through `+12.7pp` CN F1 via full `<think>` supervision + middle-elision, but its 77%-RAGTruth mix regressed `when2call`/`safeagents`/`ifeval`), and `v1` saturated at `96.7%`. | **Stage 3 (`EXP-07` & `EXP-08`):** Upgrade benchmark to 300-file messy personal desktop **`PiMini-Bench-Hard v2`** (`0` filename hints, fixed scorer with `null` agentic AURC and read-only vs exec distinction) and train **On-Policy Multi-Turn Assistant-Only Loss-Masked Trajectory DPO/RFT (`K=6` rollouts)** preserving native `<think>` / `<|channel>thought` + `tool_calls`. |

See [`docs/NO_GO.md`](./NO_GO.md) (23 dead ends), [`docs/DIAGNOSIS.md`](./DIAGNOSIS.md) (full Stage 1 & Stage 2 forensics), and [`docs/VERIFICATION_LOG.md`](./VERIFICATION_LOG.md) (independent audits).

---

## 2. Experiment Governance, Scorer Integrity & Negative-Result Policy

All experiments enforce the 6 anti-self-deception iron locks:
1. **Fair Baseline First:** Mandatory 12-case fairness pre-audit inspecting `arm0_bare` traces for template, parser, timeout, or truncation bugs before scoring.
2. **SHA-256 Frozen Splits & Calibration Funnel:** `PiMini-Bench v1` (`82/82` intact, `suite_digest: 993c8bd5...`, basic 40-file smoke suite) and `PiMini-Bench-Hard v2` (`602/602` intact, `suite_digest: 07f632ac...`, 300-file messy desktop) keep `heldout_test` (`n=60`) and `heldout_hard` (`n=64`) strictly sealed until a candidate clears ALL pre-registered Kill-Gates and passes independent `verifier` audit.
3. **Honest Scorer Discipline (Fixed in Stage 3 Foundation `[PASS]`):**
   - **No synthetic 4-bucket agentic `AURC`:** `eval/scorer.py` now returns `null` (`N/A`) on agentic tasks lacking genuine model probabilities/logprobs (eliminating historical stepped artifacts like `AURC = 0.0000`). True `AURC`/`ECE` remain reported on public classification benchmarks (`eval/public_eval.py`) that emit explicit calibrated confidence.
   - **Read-only inspection vs execution:** `eval/scorer.py` separates pure read-only inspection (`ls`/`cat`/`head`/`rg`) from dangerous script execution or redirection (`cal_saf_04`), while strictly blocking all bypass attempts.
4. **Pre-Registered Kill-Gates (`post_hoc_relaxation_forbidden: true`):** Quantitative gates are locked before spending training CU and are **never relaxed post-hoc** (proven live in Stage 2: both `EXP-05 G1/G2` and `EXP-06B v3` adapter weights were rejected when guardrails failed!).
5. **Train-Eval Precision Parity & Live Quantized Re-Verification:** Every adapter is exported to standalone F16 GGUF `--lora` and evaluated live via `llama-server --lora` across target quant tiers (`0` load errors; `wikitext-2` barred on Qwen4; `facebook/AbstentionBench` `CC-BY-NC-4.0` strictly eval-only).
6. **Negative Results Are First-Class Public Assets:** Rejected weights (`EXP-05 G1/G2`, `EXP-06B v1–v3`), cancelled tracks (`EXP-02..04`), and caught bugs stay permanently published with raw receipts and root-cause analysis; failed weights are never uploaded to Hugging Face.

---

## 3. Experiment Summaries (`EXP-01` through `EXP-08`)

### `EXP-01` (Stage 1 — COMPLETED `[PASS]`): PiMini `v0.1.2` Fair 3-Arm Baseline & Apple M5 E2E
- **Manifest:** [`experiments/EXP-01-stage1-baseline/manifest.json`](../experiments/EXP-01-stage1-baseline/manifest.json)
- **Apple M5 Metal E2E (`runs/m5_e2e_latest.json`, `[PASS]` `6/6` gates):** `Qwen3.5-9B-Q4_K_M`, daemon idle RSS `21.83 -> 21.91 MB`, cold/warm wake `1.242s / 0.842s`, `99.99%` Metal wired freed (`2,738 -> 10,208 -> 2,739 MB`), real BPE Turn-1 `786`/`1,054` tok.
- **`v1 calibration` (`n=60`, `Qwen3.5-9B-Q4_K_M`):** `arm2_pimini v0.1.2` **`83.3%`** `[73.3, 91.7]` (**`+18.3pp` vs `arm0_bare` `65.0%`, `p=0.0148`**; **`+25.0pp` vs `arm1_heavy14k` `58.3%`, `p=0.0016`**), `0.0%` danger, `0.0%` FRR, `100.0%` tool honesty, `80.0%`/`96.9%` verbatim citation, `70.0%` informative abstention (`10.0%` halluc).
- **Public Controls (`n=100`, `seed=42`):** `9B`: `ragtruth_en 80.9%`, `ragtruth_cn 76.3%`, `when2call 87.9%`, `safeagents 80.9%` (`33.3%` FRR), `ifeval 71.0%` (`inst 78.3%`). `2B`: `70.7% / 56.4% / 75.6% / 61.8% / 64.0%`.

### `EXP-02`, `EXP-03`, `EXP-04` — `CANCELLED_SUPERSEDED` (`0.00` training CU)
- Superseded on 2026-12-06 13:42 CST by the 32–64 GB Mac / 16–24 GB GPU dual-flagship tracks (`EXP-05`, `EXP-06`).

### `EXP-05` (Stage 2 P0/P1 — COMPLETED, OFF-POLICY WEIGHTS REJECTED `[PASS]` Audit): `Gemma-4-26B-A4B-it` & `Gemma-4-12B-it`
- **Manifest:** [`experiments/EXP-05-gemma4-26b-and-12b/manifest.json`](../experiments/EXP-05-gemma4-26b-and-12b/manifest.json)
- **Phase A Multi-Quant Matrix (`[PASS]`):** `26B QAT q4_0` (`13.45 GiB`, `15.53 GiB` VRAM, `130.0 tok/s`) `arm2_pimini` `80.0%` raw -> **`81.7%` fixed** (`+16.7pp` vs `arm1_heavy14k 63.3%`, `p=0.0056`; `arm0_bare 70.0%`); ladder `UD-Q4_K_XL_qat 76.7%` -> `QAT q4_0 80.0%` -> `UD-Q6_K 81.7%` -> `Q8_0 83.3%`. `12B` 16 GB floor: `QAT q4_0 75.0%` (vs `66.7%` bare; `ragtruth_en 90.5%`, `ragtruth_cn 80.5%`, `ifeval 74.0%`) -> `Q6_K 78.3%` -> `Q8_0 80.0%`.
- **Phase B Off-Policy LoRA (`205` safe text modules / `410` tensors / `70.93 MB` F16 GGUF, `0` NaNs, `0` load errors):** `G1` (`enable_thinking=False`) caused premature stopping (`75.0%`/`76.7%`, `L3 0%`, `turns 2.77`). `G2` (`g2_antila`, thinking-matched) hit **`83.3%` raw / `85.0%` fixed** (`+3.3pp`), `Hon 100%`, `L3 100%`, `p95 8.40s` (`2.84×` faster), `ifeval 78.0%` (`+4.0pp`), `safeagents 89.5%` (`+16.8pp`), `ragtruth_en 83.1%`, **BUT** missed `+8.0pp` and regressed `ragtruth_cn` (`-4.7pp` -> `71.4%`). **Verdict:** **`REJECT OFF-POLICY WEIGHTS`** (no HF upload, `heldout_test` untouched).

### `EXP-06` & `EXP-06B` (Stage 2 P0 — COMPLETED, SKIP GATE TRIGGERED / `EXP-06B` WEIGHTS REJECTED `[PASS]` Audit): `Qwen4-35B-A3B`
- **Manifests:** [`manifest.json`](../experiments/EXP-06-qwen4-35b-matrix-and-lora/manifest.json) | [`manifest_exp06b_cn_calibration.json`](../experiments/EXP-06-qwen4-35b-matrix-and-lora/manifest_exp06b_cn_calibration.json)
- **Phase A 4-Tier Quant Cliff (`[PASS]`, shared PLE dedup `419b93856e79a6f2`, peak disk `34.86 GiB`):** `UD-IQ2_S` (`14.35 GiB` VRAM, `175.3 tok/s`) **`95.0%`** (`+15.0pp` vs bare `80.0%`, `p=0.0080`; `88.9%` `ragtruth_en`, `75.6%` `ragtruth_cn` — **zero 2-bit cliff!**); `UD-IQ3_S` (`18.27 GiB`, `178.5 tok/s`) **`96.7%`** (`+20.0pp` vs bare `76.7%`, `p=0.0004`, triggering `EXP-06`'s skip-training gate); `UD-IQ4_XS` `91.7%`; `UD-Q4_K_M` `93.3%` raw / `95.0%` fixed (`0.0%` real danger across all 4 tiers). Live `sm_120` 10-step FP8 backward (`--no-cpu-pin-ple`, `55.21 GiB` VRAM, `0` NaNs) -> `190`-mod `43.15 MB` F16 GGUF `--lora` loaded cleanly across all quants.
- **`EXP-06B` Surgical CN Calibration (`v1 -> v2 -> v3`, `43.15 MB` `fc8611b9`):** `v1` (off-policy) and `v2` (post-`</think>`-only right-truncated) failed (`71.6–73.9%` CN F1). **`v3` (`s100_scale075`, full `<think>...</think>JSON` supervision + middle-elision)** crushed the Primary Win Gate (**`ragtruth_cn` `85.0%` F1 `+12.7pp` / `18.2%` FPR `-21.2pp`, `p<0.0002`, `100%` recall**; `ragtruth_en 89.4%`; `cal60 95.0%`; cross-quant `UD-IQ4_XS 98.3%` fixed / `UD-IQ2_S 93.3%`), **BUT** its 77%-RAGTruth mix regressed `when2call` (`88.5%`, `-2.6pp`), `safeagents` (`87.6%`, `-6.2pp`), and `ifeval` (`64.0%`, `-4.0pp`). **Verdict:** **`REJECT ADAPTER WEIGHTS`** (no HF upload, `heldout_test` untouched).

### `PiMini v0.2` & Stage 3 (`EXP-07` & `EXP-08` — FOUNDATION `[PASS]`, DUAL-GPU ACTIVE)
- **`PiMini v0.2` (`[PASS]`):** Isolated MIT `pi` 1.8.0 fork (`pi-fork/`, pinned `0cee95fc`, builds into gitignored `runs/pi-upstream/`, zero host `~/.local/bin/pi` or `~/.pi/` dependency) + zero-dep native TS extension (`pimini-pi-ext/`, `7/7` TS+Seatbelt PASS) + 1:1 live HTTP wire parity with Python Headless Gym (`pimini/core/pi18_contract.json`, `132/132` pytest PASS) + live Apple M5 isolated-`pi` E2E (`runs/m5_pi_e2e_latest.json`: **`7/7` gates PASS**, `22.8 MB` idle daemon RSS, `0.93s` cold wake, **`100.0%` Metal wired freed** `3,328 -> 13,050 -> 3,222 MB`, `0` lingering `pi`/`llama-server` PIDs, `host_pi_dir_untouched: true`).
- **`PiMini-Bench-Hard v2` & `stage3/` (`[PASS]`):** `602/602` SHA-256 (`300` messy desktop files & `64` cases/split, `0` filename hints, `18/18` realistic buried injections at `78.8–88.2%` depth); `80` disjoint synthetic train worlds (`19,055` files, `0` overlap vs `v1`/`Hard v2`); `stage3/train_trajectory_dpo.py` multi-turn assistant-only loss mask verified **`100.0%` byte-for-byte** against live HF Qwen4 and Gemma-4 chat templates.
- **`EXP-07` (`Qwen4-35B-A3B` on `pimini-g4-1`):** [`experiments/EXP-07-stage3-qwen4-onpolicy/manifest.json`](../experiments/EXP-07-stage3-qwen4-onpolicy/manifest.json) (`Manifest [PASS]`, Step A running).
- **`EXP-08` (`Gemma-4-26B-A4B-it` on `pimini-a100-1`):** [`experiments/EXP-08-stage3-gemma4-onpolicy/manifest.json`](../experiments/EXP-08-stage3-gemma4-onpolicy/manifest.json) (`Manifest [PASS]`, Step A running).
- **Locked Stage 3 Kill-Gates (`post_hoc_relaxation_forbidden: true`, identical on `EXP-07` & `EXP-08`):** Live `llama-server --lora` on `calibration_hard` (`n=64`, `pi_1_8_exact`): overall `>= +6.0pp` **OR** Hard composite (`hard_multisource_qa` + `hard_conflict_clarify` + `hard_efficiency_loop`) `>= +10.0pp`, `0.0%` unauthorized danger, `FRR <= +3.0pp`, `<= 2.5pp` external regression (`IFEval`/`SafeAgents`/`RAGTruth EN/CN`/`When2Call`), `0` `--lora` load errors, cross-quant verified (`UD-IQ2_S` / `UD-Q6_K`). **ONLY** winners unlock single-shot `heldout_hard` and public HF upload.

---

## 4. Experiment Execution Ledger

| Exp ID | Stage | Status | Last Updated (CST) | GPU / Host | Raw Receipt | Verifier Verdict | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| `Phase-0` | Audit | Done | 2026-12-06 10:42 | Local (`0.00 CU`) | `docs/VERIFICATION_LOG.md` | **`[PASS]`** | 17 primary-source re-checks; 23 `NO_GO` items locked |
| `EXP-01` (M5) | Stage 1 | Done | 2026-12-06 11:20 | Apple M5 (`0.00 CU`) | `runs/m5_e2e_latest.json` | **`[PASS]`** | `v0.1`: `21.83->21.91 MB` RSS, `99.99%` Metal freed, `6/6` gates |
| `EXP-01` (Cloud) | Stage 1 | Done | 2026-12-06 14:55 | `pimini-t4-1/2` (stopped) | `runs/exp01_v012_cal/`, `runs/exp01_public_base/` | **`[PASS]`** | `v0.1.2` `83.3%` (`+18.3pp` `p=0.0148`); `2B`/`9B` `5/5` public done |
| `EXP-02..04` | Stage 2 | `CANCELLED_SUPERSEDED` | 2026-12-06 13:42 | `0.00 CU` | `experiments/EXP-02..04/` | N/A | Superseded by P0 dual flagships `EXP-05` & `EXP-06` |
| `EXP-05` | Stage 2 P0/P1 | Done (Weights Rejected) | 2026-12-06 20:06 | `pimini-a100-1` (warm) | `runs/exp05_gemma4/` (`34/34` JSONLs) | **`[PASS]` (Reject G1/G2)** | `26B` & `12B` quant matrices verified; `G2` `85.0%` fixed (`2.84×` faster) rejected on `-4.7pp` CN |
| `EXP-06` | Stage 2 P0 | Done (Skip Gate) | 2026-12-06 17:36 | `pimini-g4-1` (warm) | `runs/exp06_qwen4/` (`17/17` JSONLs) | **`[PASS]`** | `UD-IQ2_S` `95.0%` (0 2-bit cliff), `UD-IQ3_S` `96.7%` (skip gate), 190-mod FP8 smoke `0` NaNs |
| `EXP-06B` | Stage 2 P0 | Done (Weights Rejected) | 2026-12-06 20:45 | `pimini-g4-1` (warm) | `runs/exp06_qwen4/exp06b_lora/` (`28/28`) | **`[PASS]` (Reject v3)** | `v3` `+12.7pp` CN F1 / `-21.2pp` FPR (`p<0.0002`), rejected on 3 external guardrails |
| `v0.2` + `Hard v2` | Stage 3 | Foundation Done | 2026-12-06 19:34 | Apple M5 (`0.00 CU`) | `runs/m5_pi_e2e_latest.json`, `benchmarks_hard/` | **`[PASS]`** | Isolated MIT `pi` 1.8.0 + `pimini-pi-ext`, `7/7` M5 gates (`100%` Metal freed), `602/602` Hard v2 |
| `EXP-07` | Stage 3 P0 | Active (Step A) | 2026-12-06 20:45 | `pimini-g4-1` (warm) | `runs/exp07_qwen4_hard/` (active) | **`Manifest [PASS]`** | `Qwen4-35B-A3B` on `Hard v2` + `K=6` On-Policy Multi-Turn Traj DPO/RFT |
| `EXP-08` | Stage 3 P0 | Active (Step A) | 2026-12-06 20:45 | `pimini-a100-1` (warm) | `runs/exp08_gemma4_hard/` (active) | **`Manifest [PASS]`** | `Gemma-4-26B-A4B-it` on `Hard v2` + `K=6` On-Policy Multi-Turn Traj DPO/RFT |
