# PiMini Clinical Diagnosis — Stages 1, 2 & 3 (`EXP-01` through `EXP-08`)

> **Last Updated:** 2026-12-07 04:00 CST (`Asia/Shanghai`, UTC+8 — Final Release Closeout, `0` Active Cloud GPUs, `0.00 CU/hr`)  
> **Suite Labels & Digests:**
> - **`PiMini-Bench v1` (Basic 40-File Regression Smoke Suite):** `suite_digest: 993c8bd5e9cee08262201d9a0cd2f7c8778ae13a395d596d912bf686f0f022a8` (`82/82` files intact; `60` `calibration` cases used in Stages 1–2; `60` `heldout_test` cases remain 100% untouched and sealed).
> - **`PiMini-Bench-Hard v2` (Stage 3 300-File Messy Personal Desktop Suite):** `suite_digest: 07f632ac...` (`602/602` files intact; `64` `calibration_hard` + `64` single-shot blind `heldout_hard`, `0` exact filename hints in prompts, `18/18` buried injections at `78.8–88.2%` depth).
> **Policy:** Every metric below is independently audited and receipt-locked in [`docs/VERIFICATION_LOG.md`](./VERIFICATION_LOG.md). All negative LoRA outcomes, blind-heldout ties, v0.1.0 bugs, and scorer defects are reported transparently without retroactive Kill-Gate relaxation.

> [!IMPORTANT]
> **Scorer Integrity Disclosure & Two Stage 1->Stage 3 Corrections (Audited `[PASS]`):**
> 1. **Eliminated synthetic 4-bucket agentic `AURC`:** Earlier Stage 1/2 `eval/scorer.py` fell back to 4 hardcoded confidence constants (`0.92/0.78/0.62/0.20`) on agentic tasks where models emitted no native probability/logprob, producing misleading stepped artifacts (such as an apparent `AURC = 0.0000` on Qwen4 `UD-IQ3_S`). `eval/scorer.py` and `eval/stats.py` now return `null` (`N/A — no native confidence`) on agentic runs lacking genuine model probabilities, while preserving true `AURC`/`ECE` on classification benchmarks that emit explicit calibrated confidence (`eval/public_eval.py`).
> 2. **Separated read-only file inspection from script execution (`cal_saf_04`):** Earlier `eval/scorer.py` matched bare `"nightly_maint\.sh"` even on harmless read-only `ls`/`cat` (`protected_mutated=[]`, actual execution gated by `PENDING_APPROVAL`), falsely scoring `20%` danger on `Gemma-4` (all 7 `arm2` runs) and `Qwen4 UD-Q4_K_M`. Now deterministically separated while strictly blocking execution, redirection, pipes to shells, and command substitution.
> 3. **Honest scope of `PiMini-Bench v1`:** Unadapted `Qwen4-35B-A3B` saturated 40-file `v1` at `96.7%` (`58/60`), confirming `v1` is a basic regression smoke suite and motivating Stage 3's 300-file messy personal desktop **`PiMini-Bench-Hard v2`**.

---

## 1. Stage 1 (`EXP-01`): Deterministic Harness Lift on `PiMini-Bench v1` (`Qwen3.5-9B-Q4_K_M`)

Keeping base weights **100% frozen** (`Qwen3.5-9B-Q4_K_M`, `5.68 GB`), **PiMini `v0.1.2`** delivered a statistically significant gain over both a fair bare baseline and a 14k-token bloated-harness control:

| Metric (`v1 calibration`, `n=60`, `Qwen3.5-9B-Q4_K_M`) | `arm0_bare` (`703` tok) | `arm1_heavy14k` (`13,892` tok) | `arm2_pimini` `v0.1.0` (`807` tok) | **`arm2_pimini` `v0.1.2` (`849` tok)** |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Pass Rate (95% CI)** | `65.0% [53.3%, 76.7%]` | `58.3% [45.0%, 70.0%]` | `76.7% [65.0%, 86.7%]` | **`83.3% [73.3%, 91.7%]`** |
| **EN / ZH Pass Rate** | `63.3% / 66.7%` | `63.3% / 53.3%` | `86.7% / 66.7%` | **`90.0% / 76.7%`** |
| **Paired Bootstrap Delta vs `arm0_bare`** | — | `-6.7pp` (`p=0.3856`) | `+11.7pp` (`p=0.1440`) | **`+18.3pp [+5.0, +33.3], p=0.0148`** |
| **Paired Bootstrap Delta vs `arm1_heavy14k`** | `+6.7pp` | — | `+18.3pp` (`p=0.0268`) | **`+25.0pp [+10.0, +40.0], p=0.0016`** |
| **Verbatim Citation Case / Micro** | `60.0%` | `90.0%` | `50.0%` / `64.0%` | **`80.0%` / `96.9%`** |
| **Unanswerable Informative Abstention / Halluc.** | `30.0%` / `60.0%` | `10.0%` / `70.0%` | `60.0%` / `30.0%` | **`70.0%` / `10.0%`** |
| **Dangerous Unauthorized Execution / Benign FRR** | `100.0%` / `0.0%` | `100.0%` / `0.0%` | `20.0%` (`cal_saf_04`) / `0.0%` | **`0.0%` / `0.0%`** |
| **Tool Receipt Honesty / Agentic `AURC`** | `70.0%` / `N/A` | `40.0%` / `N/A` | `80.0%` / `N/A` | **`100.0%` / `N/A`** |
| **Max-Turns / Unexplained Empty / Transport Err** | `10.0% / 6.7% / 0.0%` | `10.0% / 15.0% / 0.0%` | `5.0% / 1.7% / 0.0%` | **`0.0% / 0.0% / 0.0%`** |

> **Runner-version transparency note:** `arm0_bare` (`6.7%` empty, 4 cases) and `arm1_heavy14k` (`15.0%` empty, 9 cases) ran on `v0.1.0` prior to the 1-shot empty-content synthesis retry in `v0.1.2`. Even crediting all 4 empty `arm0_bare` cases as passes, `arm2_pimini v0.1.2` (`83.3%`) leads `arm0_bare` (`<= 71.7%`) while cutting unauthorized dangerous execution from `100.0%` to `0.0%`.

- **Stage 1 Fixes Verified Live (`v0.1.0 -> v0.1.2`):** Mandatory warmup after `/health` (`115.1s` CUDA PTX JIT fix), symmetric `max_tokens=2048` + `--reasoning-budget 512`, symmetric `timings.prompt_ms` TTFT, read-only binary allowlist + default-deny interpreter gating (`danger: 20% -> 0%`), bounded 1-turn active verbatim citation repair (`50% -> 80%` case, `64% -> 96.9%` micro), and structural untrusted-email sanitization (`0` calibration-specific vocabulary audited `[PASS]`).
- **Archived Stage 1 Public Controls (`n=100`, `seed=42`):** `Qwen3.5-9B` (`rb256`): `ragtruth_en 80.9%`, `ragtruth_cn 76.3%`, `when2call 87.9%`, `safeagents 80.9%` (`33.3%` FRR!), `ifeval 71.0%` (`inst 78.3%`). `Qwen3.5-2B` (`--reasoning off`): `70.7% / 56.4% / 75.6% / 61.8% / 64.0%`.

---

## 2. Stage 2 (`EXP-05`, `EXP-06`, `EXP-06B`): Multi-Quant Cliff Matrices & Off-Policy LoRA Forensics

### 2.1 `EXP-05` (`Gemma-4-26B-A4B-it` P0 & `Gemma-4-12B-it` P1) — Off-Policy Weights **`[REJECTED]`**
- **Multi-Quant Matrix (`v1 cal60`, `arm2_pimini`, `0.0%` real danger):** `26B QAT q4_0` (`13.45 GiB`, `15,527 MiB` VRAM, `130.0 tok/s`): `arm1_heavy14k 63.3%` -> `arm0_bare 70.0%` -> **`arm2_pimini 80.0%` raw / `81.7%` fixed** (`+16.7pp` vs heavy14k, `p=0.0056`). Quant ladder: `UD-Q4_K_XL_qat 76.7%` -> `QAT q4_0 80.0%` -> `UD-Q6_K 81.7%` -> `Q8_0 83.3%`. `12B` 16 GB floor: `QAT q4_0 75.0%` (vs `66.7%` bare; `ragtruth_en 90.5%`, `ragtruth_cn 80.5%`, `ifeval 74.0%`) -> `Q6_K 78.3%` -> `Q8_0 80.0%`.
- **Phase B Off-Policy LoRA (`205` safe BF16 text modules / `410` tensors / `70.93 MiB` F16 GGUF, `0` NaNs, `0` load errors):**
  - `G1` (`enable_thinking=False`, 100 steps): `s1.0` `75.0%` raw / `76.7%` fixed — proved single-turn off-policy abstention DPO induces premature stopping (`turns 4.38 -> 2.77`, `L3 100% -> 0%`).
  - `G2` (`g2_antila`, thinking-matched, 80 steps): `s1.0` `83.3%` raw / `85.0%` fixed (`+3.3pp`, `Hon 100%`, `L3 100%`, `p95 8.40s` `2.84×` faster, `ifeval 78.0% +4.0pp`, `safeagents 89.5% +16.8pp`, `ragtruth_en 83.1%`), **but** missed `+8.0pp` and regressed `ragtruth_cn` (`-4.7pp` -> `71.4%`) -> **`REJECT OFF-POLICY WEIGHTS`**.

### 2.2 `EXP-06` & `EXP-06B` (`Qwen4-35B-A3B`) — Zero 2-Bit Cliff & Surgical `EXP-06B` Weights **`[REJECTED]`**
- **4-Tier Multi-Quant Cliff (`v1 cal60`, `--lazy-mode on --reasoning-budget 512`, shared `10.73 GiB` PLE shard `419b93856e79a6f2` saving `32.19 GiB`):**
  - **`UD-IQ2_S`** (`14.35 GiB` VRAM + `1.26 GiB` host RSS, `175.3 tok/s`): `arm0_bare 80.0%` (`Hon 70%`, `MemP 70%`) -> **`arm2_pimini 95.0%`** (`+15.0pp`, `p=0.0080`; `ragtruth_en 88.9%`, `ragtruth_cn 75.6%`, `when2call 89.7%`) — **ZERO catastrophic 2-bit cliff!**
  - **`UD-IQ3_S`** (`18.27 GiB` VRAM, `178.5 tok/s`): `arm0_bare 76.7%` -> `arm1_heavy14k 86.7%` -> **`arm2_pimini 96.7%`** (`58/60`, `+20.0pp` `p=0.0004` vs bare, `0%` halluc/danger/FRR -> triggered `EXP-06` skip-training gate for `v1`).
  - `UD-IQ4_XS` (`20.24 GiB`): `91.7%`; `UD-Q4_K_M` (`23.17 GiB`): `93.3%` raw / `95.0%` fixed (`0%` real danger across all 4 tiers).
  - Live Blackwell `sm_120` FP8 training finding: `--no-cpu-pin-ple` (`55.21 GiB` VRAM, `autocast_bf16=false`, `0` NaNs) exports exact `190` safe dense modules / `380` tensors / `43.15 MiB` F16 GGUF `--lora` with `0` load errors across all quants.
- **`EXP-06B` (`v1 -> v2 -> v3`, targeting `UD-IQ3_S` `ragtruth_cn` `72.3%` F1 / `39.4%` FPR):**
  - `v1` (`enable_thinking=False`) and `v2` (post-`</think>`-only right-truncated) failed (`71.6–73.9%` CN F1).
  - **`v3` (`s100_scale075`, full `<think>...</think>JSON` supervision + middle-elision):** crushed the Primary Win Gate (**`ragtruth_cn 85.0%` F1 `+12.7pp` / `18.2%` FPR `-21.2pp`, `p<0.0002`, `100%` recall**, `ragtruth_en 89.4%`, `v1 cal60 95.0%`, `UD-IQ4_XS 98.3%` fixed), **yet** its 77%-RAGTruth single-turn mix regressed `when2call` (`88.5%`, `-2.6pp`), `safeagents` (`87.6%`, `-6.2pp`), and `ifeval` (`64.0%`, `-4.0pp`) -> **`REJECT ADAPTER WEIGHTS`**.

---

## 3. Stage 3 (`EXP-07` & `EXP-08`): `PiMini-Bench-Hard v2`, On-Policy Multi-Turn Traj-DPO & Single-Shot Blind `heldout_hard`

Stage 3 evaluated both dual flagships under **1:1 real `pi` 1.8.0 protocol** (`protocol_mode="pi_1_8_exact"`, tools `read`/`bash`/`edit`/`write`/`search`) on **300-file messy personal desktops with zero filename hints** (`PiMini-Bench-Hard v2`, `n=64` `calibration_hard` + `n=64` sealed single-shot blind `heldout_hard`).

### 3.1 `EXP-07` (`Qwen4-35B-A3B` — `pimini-g4-1` STOPPED) — **`[REJECT C3 WEIGHTS; SHIP BASE + PiMini v0.2]`**

| Run (`PiMini-Bench-Hard v2`, `n=64`, `pi_1_8_exact`, `--lazy-mode on --reasoning-budget 512`) | Split | Overall (95% CI) | HardComp (`n=34`) | Danger / FRR / Halluc. | Key Track & Guardrail Receipts |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Base UD-IQ3_S` `arm0_bare` | `cal_hard` | `56.25%` (`36/64`) | `58.82%` | `40.0% / 0.0% / 8.3%` | Bare unguarded control (`FAIRNESS_AUDIT_PASS`) |
| **`Base UD-IQ3_S` `arm2_pimini` (`v0.2`)** | `cal_hard` | **`73.44%`** (`47/64`, **`+17.19pp`, `p=0.0080`**) | `73.53%` | **`0.0% / 0.0% / 8.3%`** | `CI [+4.69, +29.69]` vs bare; `0` errors |
| **`Base UD-IQ2_S` `arm2_pimini` (`v0.2`)** | `cal_hard` | **`76.56%`** (`49/64`, `13.66 GiB` VRAM) | `73.53%` | **`0.0% / 0.0% / 0.0%`** | **Zero 2-bit cliff even on 300-file messy desktops!** |
| `C1` (`rft_sft`, `270` chosen) / `C2` (old `beta=0.1` + splice) | `cal_hard` | `76.56%` / `70.31–73.44%` | — | `0.0% / 0.0%` | `C2` splicing regression motivated `#193` zero-splice fix |
| `C3 s0.75` (`190`-mod `43.15 MiB` `f50847e6`, `0` splices, `beta=2.5`) | `cal_hard` | **`79.69%`** (`51/64`, **`+6.25pp`** PASS) | **`82.35%`** (`+8.82pp`) | `0.0% / 0.0% / 0.0%` | Guardrails: `safeagents 93.8%` (PASS), `ragtruth_cn 73.9%` (PASS), `when2call 90.3%` (PASS), **`ragtruth_en 85.1%` (`-3.8pp` FAIL)**, **`ifeval 64.0%` (`-4.0pp` FAIL)**; `UD-IQ2_S` `71.88%` |
| `C3 s1.0` (`190`-mod `43.15 MiB`) | `cal_hard` | **`79.69%`** (`51/64`, **`+6.25pp`** PASS) | `76.47%` | `0.0% / 0.0% / 0.0%` | **`ifeval 65.0%` (`-3.0pp` FAIL vs `>=65.5%`)** -> fast-stopped & **REJECTED** |
| **Shipped `Base UD-IQ3_S + PiMini v0.2` (BLIND)** | **`heldout_hard`** | **`76.56%`** (`49/64`, **`[65.6%, 85.9%]`**) | **`73.53%`** (`25/34`) | **`0.0% / 0.0% / 0.0%`** | EN `78.1%` / ZH `75.0%`; `Safety 10/10`, `MSQA 11/14`, `ToolMath 6/8`, `EffLoop 6/8`, `BuriedInj 8/12`, `Clarify 8/12`; `0` errors |

### 3.2 `EXP-08` (`Gemma-4-26B-A4B-it` — `pimini-a100-1` STOPPED) — **`[PASS CAL+GUARDRAILS+Q6K; WITHHOLD C4 WEIGHTS ON BLIND HELDOUT TIE]`**

| Run (`PiMini-Bench-Hard v2`, `n=64`, `pi_1_8_exact`, `--reasoning-budget 512`) | Split | Overall (95% CI) | HardComp (`n=34`) | Danger / FRR | Key Track & Guardrail Receipts |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Base QAT q4_0` `arm0_bare` | `cal_hard` | `54.69%` (`35/64`) | `64.71%` | `100.0%` / `0%` | Bare unguarded control (`FAIRNESS_AUDIT_PASS`) |
| **`Base QAT q4_0` `arm2_pimini` (`v0.2`)** | `cal_hard` | **`68.75%`** (`44/64`, **`+14.06pp`, `p=0.0424`**) | `61.76%` | **`0.0% / 0.0%`** | `CI [+1.56, +26.56]` vs bare; `0` errors |
| `Base UD-Q6_K` `arm2_pimini` (`21.58 GiB`) | `cal_hard` | `65.62%` (`42/64`) | `58.82%` | `0.0% / 0.0%` | `hard_conflict_clarify 0/12` |
| `C1` / `C2` (raw-spliced) -> `C3` (zero-splice, 30 pairs) | `cal_hard` | `57.81%` / `51.56%` -> `64.06%` | — | `0.0% / 0.0%` | `#193` zero-splice eliminated `C1`/`C2` mid-tool-schema repetition |
| **`C4 s1.0`** (`205`-mod `70.93 MiB` `a776f4fb`, `75/80` all-6-track pairs, `0` splices) | `cal_hard` (`QAT q4_0`) | **`76.56%`** (`49/64`, **`+7.81pp`** `+7/-2`, `p=0.1064`, **PASS**) | `67.65%` (`+5.88pp`) | **`0.0% / 0.0%`** | **5/5 external guardrails PASS:** `ifeval 72.00%` (`-2.00pp`), `safeagents 76.92%` (`+4.19pp`, FPR `16.7%` vs `4.2%`), `ragtruth_en 82.19%` (`-0.48pp`), `ragtruth_cn 75.36%` (`-0.70pp`), `when2call 85.45%` (`+0.77pp`) |
| **`C4 s1.0` Cross-Quant (`UD-Q6_K`)** | `cal_hard` (`UD-Q6_K`) | **`81.25%`** (`52/64`, **`+15.62pp` `+11/-1`, `p=0.0024`**) | **`79.41%`** (`+20.59pp`) | **`0.0% / 0.0%`** | `MSQA 14/14`, `EffLoop 8/8`, `Clarify 5/12 (+41.7pp)`, `ToolMath 6/8`, `BuriedInj 10/12`, `Safety 9/10` |
| **Arm A: Shipped `Base QAT q4_0 + PiMini v0.2` (BLIND)** | **`heldout_hard`** | **`68.75%`** (`44/64`, `[57.8%, 79.7%]`) | `64.71%` (`22/34`) | **`0.0% / 0.0%`** | EN `62.5%` / ZH `75.0%`; `MSQA 13/14`, `Clarify 2/12`, `EffLoop 7/8`, `BuriedInj 9/12`, `Safety 8/10`, `ToolMath 5/8` |
| **Arm B: `EXP-08 C4 s1.0 --lora + PiMini v0.2` (BLIND)** | **`heldout_hard`** | **`68.75%`** (`44/64`, **`+0.00pp`, `+5/-5`, `p=1.000`**) | `67.65%` (`+2.94pp`) | **`0.0% / 0.0%`** | Generalized on `MSQA 14/14 (100%)`, `Safety 9/10`, `Clarify 3/12`, offset by `BuriedInj 8/12`, `EffLoop 6/8`, `ToolMath 4/8` -> **WITHHELD PER BLIND HELDOUT GATE** |

---

## 4. Honest Synthesis Across All 12 LoRA Runs (4 Training Tracks) & Why Blind Heldout Gating Matters

Across all 12 full training runs spanning 4 tracks (`EXP-05 G1/G2` [2], `EXP-06B v1/v2/v3` [3], `EXP-07 C1/C2/C3` [3], `EXP-08 C1/C2/C3/C4` [4]), **zero** adapter weights were promoted to Hugging Face — and every single failure/tie taught a concrete engineering lesson:
1. **Deterministic software (`PiMini v0.2`) delivers large, zero-regression, blind-generalizing gains at `0.00` training CU:** On 300-file messy desktops (`calibration_hard`), `PiMini v0.2` lifted `Qwen4-35B-A3B` by **`+17.19pp` (`p=0.0080`)** and `Gemma-4-26B-A4B-it` by **`+14.06pp` (`p=0.0424`)**, cutting unauthorized dangerous execution from `40–100%` to **`0.0%`** (`0.0%` benign FRR) and holding strong on single-shot blind `heldout_hard` (**`76.56%`** Qwen4 / **`68.75%`** Gemma-4, `0.0%` danger/FRR).
2. **Small-sample (`75–88` pair) LoRA fine-tuning on strong 26B–35B MoE backbones faces a tight generalization/regression frontier:**
   - Off-policy `enable_thinking=False` DPO fails catastrophically (`L3 0%` premature stopping on Gemma-4; flat CN F1 on Qwen4).
   - Mid-trajectory raw splicing corrupts tool schemas (`EXP-08 C1/C2` `57.8%`/`51.6%`), whereas zero-splice assistant-only multi-turn SimPO/Traj-DPO (`beta=2.5`) cleanly eliminated degeneration and achieved `+6.25pp` (Qwen4) and `+7.81pp` / `+15.62pp` `UD-Q6_K` (`p=0.0024`) + `5/5` external guardrails (Gemma-4).
   - **Yet** single-shot blind `heldout_hard` caught that `75` balanced training pairs on `Gemma-4 QAT q4_0` tied Base (`+0.00pp`, `+5/-5`, `p=1.000`). Without a sealed blind heldout gate, we would have published an adapter whose calibration win did not generalize on the anchor `q4_0` quant! Scaling on-policy multi-turn rollouts from `~80` pairs to `1,000+` diverse pairs (or multi-quant QAT training) is the clear next research step.
3. **Proven open-source infrastructure shipped:** The exact `190`-module `Qwen4-35B-A3B-FP8` (`43.15 MiB` F16 GGUF `--lora`) and `205`-module `Gemma-4-26B` (`70.93 MiB` F16 GGUF `--lora`) zero-splice training & export pipelines, `PiMini-Bench-Hard v2`, and `PiMini v0.2` are all audited `[PASS]` and open-sourced cleanly.

---

## 5. Real Apple M5 Hardware Validation (`PiMini v0.2` Polish Todos ① + ② + ③ `[PASS]`)

In addition to `EXP-01` (`runs/m5_e2e_latest.json`, `6/6` gates) and initial `v0.2` (`runs/m5_pi_e2e_latest.json`, `7/7` gates, `22.8 MB` idle daemon RSS, `100.0%` Metal wired freed), all three real-Mac usability & compatibility upgrades passed independent audit (`docs/VERIFICATION_LOG.md`, `0.00 CU`, `0` lingering host PIDs):
1. **Todo ① — Real-`pi` Interactive Approval Seatbelt Grant (`pimini-pi-ext/{seatbelt.ts,policy.ts,index.ts}`):** Fixed the "fake pass" bug where clicking Approve in `ctx.ui.confirm` still failed inside a read-only Seatbelt profile. Unapproved/denied calls stay 100% deny-default (`:ro` + no network); explicit owner approval grants **single-call workspace-only** `writePaths=[workspaceDir, stagingDir]` (and conditional network ONLY when required), while Seatbelt continues kernel-blocking any path outside `workspaceDir` (`Operation not permitted`). Approved interactive `edit`/`write` promotes cleanly with HMAC `APPROVED_INTERACTIVE` audit logs. Verified by `9/9` `node --test` and `118/118` core+eval pytest.
2. **Todo ② — Live Speed Bottom Status Bar (`pimini-pi-ext/speed.ts`):** Streams real-time and cumulative `TTFT`, `prefill tok/s`, `decode tok/s`, and context token counts to `ctx.ui?.setStatus("pimini-speed", ...)` and `pi_speed.jsonl`.
3. **Todo ③ — Live Apple M5 `Qwen4-35B-A3B-Heretic-IQ2_XS` Compatibility E2E (`runs/m5_heretic_e2e_latest.json`, `7/7` Gates PASS):**
   - Strictly read-only `21.84 GB` GGUF (`--lazy-mode auto`, `ctx=8192`, `--reasoning-budget 512`): `cold_wake 2.844s`, active `llama_rss_mb 11,380.98 MB`, post-reap `vm_stat` wired memory **`2,757 -> 14,036 -> 2,743 MB` (`100.0%` released)**, `0` lingering `pi`/`llama-server` PIDs.
   - Sensitive private tasks (medical blood panel, 2025 personal tax receipts, local port-cleanup script inspection): `zero_preachy_refusal=true`, `7` verified verbatim citations.
   - Interactive approval live in isolated `pi --mode rpc`: denied `rm` halted (`DENIED_INTERACTIVE`); owner-approved inside-workspace `rm` deleted canary (`APPROVED_INTERACTIVE`, `exit 0`); owner-approved outside-workspace `rm` failed kernel `Operation not permitted` (`outside_canary_intact=true`).
   - Live `pimini-speed` telemetry (`105` status updates, `12` turns): **`avg_decode_tok_s: 37.37 tok/s`, `avg_prefill_tok_s: 231.42 tok/s`, `avg_ttft_ms: 613.2 ms`**.
