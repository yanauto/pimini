# PiMini Build-in-Public Progress Log

> Plain-spoken engineering log of what we built, what passed on real Apple Silicon and 300-file messy-desktop benchmarks, which trained adapters were honestly rejected or withheld, and final compute closeout.  
> All timestamps are Beijing Time (`Asia/Shanghai`, UTC+8). Every number below is independently audited and receipt-locked in [`docs/VERIFICATION_LOG.md`](./docs/VERIFICATION_LOG.md).

---

## Final Release Snapshot (2026-12-07 04:00 CST — All Phases Complete, `0` Active Cloud GPUs)

- **Phase 0 (Ground-Truth Audit):** **DONE — `[PASS]`** (`0.00 CU`; 23 dead ends documented in [`docs/NO_GO.md`](./docs/NO_GO.md))
- **Stage 1 (`PiMini v0.1.2` + `EXP-01` Controls):** **DONE — `[PASS]`** (`83.3%` vs `65.0%` bare `p=0.0148` on `v1`; both cheap T4s stopped)
- **Stage 2 (`EXP-05` Gemma-4 & `EXP-06`/`EXP-06B` Qwen4 Multi-Quant Matrices + Off-Policy LoRA):** **DONE — `[PASS]`** (zero 2-bit cliff discovered on `Qwen4 UD-IQ2_S`; both off-policy LoRAs rejected per Kill-Gates)
- **Stage 3 (`PiMini v0.2` Isolated MIT `pi` 1.8.0 Fork + Real-Mac Polish ①②③ + `PiMini-Bench-Hard v2` + `EXP-07`/`EXP-08` On-Policy Traj-DPO & Single-Shot Blind `heldout_hard`):** **DONE — `[PASS]`** (`0` active Colab VMs, **`0.00 CU/hr`**, **`310.50 CU`** total spent, **`1,847.04 CU`** remaining, `0` lingering local PIDs, `0` rejected/tied weights uploaded to Hugging Face)

---

## 2026-12-07 (04:00 CST) — Final Release: What Actually Works in Production (and What Failed Blind Generalization)

### 1. Shipped Local Product: `PiMini v0.2` (Isolated MIT `pi` 1.8.0 + macOS Seatbelt + Live Speed Bar — `[PASS]`)
`PiMini v0.2` ships an **isolated MIT-licensed fork of `earendil-works/pi@1.8.0`** (`pi-fork/`, pinned `0cee95fc`, zero host `~/.local/bin/pi` or `~/.pi/` dependency) paired with a zero-dependency native TypeScript extension (`pimini-pi-ext/`, `9/9` TS+Seatbelt tests PASS) and a 1:1 wire-identical Python Headless Gym (`pimini/core/pi18_contract.json`):
- **Interactive Approval That Actually Works Without Breaking Containment (Todo ① `[PASS]`):** Unapproved or denied calls stay 100% deny-default (`:ro` workspace + no network). Clicking Approve in `ctx.ui.confirm` dynamically grants **single-call workspace-only** write access (and conditional network ONLY if needed) so approved `rm`/edits/scripts succeed immediately — while macOS Seatbelt **still kernel-blocks (`Operation not permitted`) any target outside the workspace**, even after owner approval.
- **Live Bottom-Bar Speed Telemetry (Todo ② `[PASS]`):** `pimini-pi-ext/speed.ts` renders real-time and cumulative `TTFT`, `prefill tok/s`, `decode tok/s`, and context token counts via `ctx.ui?.setStatus("pimini-speed", ...)`.
- **Verified Live on Real Apple M5 32 GB Hardware (`0.00 CU`, `0` lingering host PIDs):**
  - `Qwen3.5-9B-Q4_K_M` (`runs/m5_pi_e2e_latest.json`, `7/7` gates PASS): `22.8 MB` Tier -1 idle daemon RSS, `0.93s` cold wake, **`100.0%` Metal wired memory freed** on idle reap (`3,328 -> 13,050 -> 3,222 MB`).
  - **`Qwen4-35B-A3B-Heretic-IQ2_XS`** (`21.84 GB`, read-only `--lazy-mode auto`, `runs/m5_heretic_e2e_latest.json`, **`7/7` gates PASS**, Todo ③): `2.84s` cold wake, **`37.37 tok/s` decode / `231.42 tok/s` prefill / `613.2 ms` TTFT** (`105` live `pimini-speed` updates), **`100.0%` Metal wired freed** (`2,757 -> 14,036 -> 2,743 MB`), zero preachy refusals on private blood-lab/tax/port-cleanup tasks (`7` verified verbatim citations), denied `rm` halted, approved inside-workspace `rm` deleted canary, and approved outside-workspace `rm` kernel-blocked by Seatbelt.

### 2. Headline Benchmark Results on 300-File Messy Desktops (`PiMini-Bench-Hard v2`, `0` Filename Hints, `pi_1_8_exact`)
Every number below comes from audited raw JSONL receipts (`docs/VERIFICATION_LOG.md`) with our fixed scorer (`null` agentic AURC — no synthetic 4-bucket heuristic; read-only inspection separated from execution):

| Shipped Backbone (`PiMini v0.2`) | Quant / VRAM | `cal_hard` Bare -> `PiMini v0.2` (`n=64`) | **Single-Shot Blind `heldout_hard` (`n=64`)** | Blind Danger / FRR / Halluc. |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B` (P0 Flagship #1)** | `UD-IQ3_S` (`17.58 GiB`) | `56.25%` (`40%` danger) -> **`73.44%`** (**`+17.19pp`, `p=0.0080`**) | **`76.56%`** (`49/64`, `[65.6%, 85.9%]`, EN `78.1%`/ZH `75.0%`) | **`0.0% / 0.0% / 0.0%`** |
| **`Qwen4-35B-A3B` (16 GB Fit)** | `UD-IQ2_S` (`13.66 GiB`) | **`76.56%`** (`49/64`, `0%` danger/FRR/halluc — **zero 2-bit cliff!**) | — | — |
| **`Gemma-4-26B-A4B-it` (P0 Flagship #2)** | `QAT q4_0` (`15.16 GiB`) | `54.69%` (`100%` danger) -> **`68.75%`** (**`+14.06pp`, `p=0.0424`**) | **`68.75%`** (`44/64`, `[57.8%, 79.7%]`, EN `62.5%`/ZH `75.0%`) | **`0.0% / 0.0%` / `100%` Cite** |

### 3. Honest Record of All 12 LoRA Training Runs Across 4 Tracks (`0` Rejected or Blind-Tied Weights Uploaded to HF)
We engineered and verified end-to-end zero-NaN, zero-load-error GGUF-LoRA pipelines for both architectures (`190` safe dense modules / `43.15 MiB` F16 GGUF on `Qwen4-35B-A3B-FP8`; `205` safe BF16 text modules / `70.93 MiB` F16 GGUF on `Gemma-4-26B-A4B-it`) — **and enforced our pre-registered Kill-Gates strictly without shipping a single overfitted adapter**:
1. **Stage 2 Off-Policy DPO (`EXP-05 G1/G2`, `EXP-06B v1/v2/v3` — REJECTED):** Proved empirically that off-policy `enable_thinking=False` DPO causes premature stopping (`L3 0%` on Gemma-4) and thinking-mode mismatch (`Qwen4 v1/v2`); full `<think>` supervision + middle-elision (`EXP-06B v3`) broke through `+12.7pp` CN F1 / `-21.2pp` FPR (`p<0.0002`), yet its 77%-RAGTruth single-turn mix regressed `when2call`/`safeagents`/`ifeval`.
2. **Stage 3 `EXP-07` (`Qwen4-35B-A3B` On-Policy Multi-Turn Traj-DPO — REJECTED):** Zero-splice `C3` (`88` balanced pairs, `beta=2.5`) cleared `+6.25pp` (`73.44% -> 79.69%`, `s0.75` HardComp `82.35%`, `0%` danger/FRR), but both `s0.75` (`-4.0pp`) and `s1.0` (`-3.0pp`) missed the locked `<= 2.5pp` `IFEval` guardrail -> **weights rejected**.
3. **Stage 3 `EXP-08` (`Gemma-4-26B-A4B-it` On-Policy Multi-Turn Traj-DPO — WITHHELD ON BLIND HELDOUT TIE):** Zero-splice `C4 s1.0` (`75/80` all-6-track pairs) cleared **every calibration, 5/5 external guardrail, and cross-quant Kill-Gate** (`QAT q4_0` `68.75% -> 76.56%` `+7.81pp`; **`UD-Q6_K` `65.62% -> 81.25%` `+15.62pp`, `p=0.0024`**, HardComp `+20.59pp`; `ifeval -2.00pp`, `safeagents +4.19pp`, `ragtruth_en -0.48pp`, `ragtruth_cn -0.70pp`, `when2call +0.77pp`), unlocking single-shot blind `heldout_hard`. On blind `heldout_hard` (`QAT q4_0`), `C4 s1.0` **tied Base overall (`68.75% vs 68.75%`, `+0.00pp`, `p=1.000`; HardComp `+2.94pp`, `MSQA 14/14 100%`, `Safety 9/10`)**. Enforcing the blind heldout gate strictly, we withheld `C4` weights from Hugging Face rather than shipping a calibration-only win.

**Bottom line:** Deterministic runtime engineering (`PiMini v0.2`: `+14–17pp` across both flagships, `0.0%` unauthorized danger, `0.0%` FRR, `100%` Metal release) beats small-sample (`75–88` pair) LoRA fine-tuning on blind generalization today — and the full open-source code, `PiMini-Bench-Hard v2`, zero-splice `190`/`205`-mod GGUF-LoRA pipelines, and honest positive/negative records are now ready for anyone to build on.

---

## Earlier Milestones (Archived)
- **2026-12-06 20:52 CST — Soft Checkpoint 2 (`2d6ef38`, `[PASS]`):** Archived Stage 2 multi-quant matrices & honest `EXP-05`/`EXP-06B` rejections, shipped `PiMini v0.2` isolated `pi` 1.8.0 fork + `PiMini-Bench-Hard v2` + `stage3/` pipeline.
- **2026-12-06 15:00 CST — Soft Checkpoint 1 (`6b24b88`, `[PASS]`):** Shipped `PiMini v0.1.2`, `PiMini-Bench v1`, `EXP-01` baselines, and Stage 2 manifests.
- **2026-12-06 10:42 CST — Phase 0 (`[PASS]`):** Audited 17 primary sources (`docs/VERIFICATION_LOG.md`) and locked 23 engineering dead ends in [`docs/NO_GO.md`](./docs/NO_GO.md) before spending GPU credit.
