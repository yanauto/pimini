# PiMini Build-in-Public Progress Log

> Plain-spoken engineering log of what we built, what broke in live testing, what passed, what failed Kill-Gates (and stayed rejected), and what is running right now.  
> All timestamps are Beijing Time (`Asia/Shanghai`, UTC+8). Every number below is independently audited and receipt-locked in [`docs/VERIFICATION_LOG.md`](./docs/VERIFICATION_LOG.md).

---

## Current Snapshot (2026-12-06 20:50 CST — Soft Checkpoint 2)

- **Phase 0 (Ground-Truth Source Audit):** **DONE — `[PASS]`** (`0.00 CU`; 23 verified dead ends in [`docs/NO_GO.md`](./docs/NO_GO.md))
- **Stage 1 (`PiMini v0.1.2` + `EXP-01` Controls):** **DONE — `[PASS]`** (pushed in Soft Checkpoint 1 `6b24b88`; both cheap T4s stopped; `heldout_test` 100% untouched)
- **Stage 2 (`EXP-05` Gemma-4 & `EXP-06`/`EXP-06B` Qwen4 Multi-Quant Matrices + Off-Policy LoRA Shootout):** **DONE — `[PASS]` AUDITED (BOTH OFF-POLICY ADAPTER WEIGHTS HONESTLY REJECTED PER KILL-GATES)** (`0` failed weights uploaded to HF; `heldout_test` untouched; `79/79` raw JSONLs SHA-256 verified)
- **Stage 3 Foundation (`PiMini v0.2` Isolated MIT `pi` 1.8.0 Fork + Native TS Extension + `PiMini-Bench-Hard v2` 300-File Desktop + `stage3/` On-Policy Multi-Turn Trajectory DPO/RFT):** **DONE — `[PASS]`** (`132/132` pytest, `7/7` TS+Seatbelt tests, `7/7` live Apple M5 isolated-`pi` E2E gates)
- **Stage 3 Dual-GPU Execution (`EXP-07` Qwen4-35B on `pimini-g4-1` + `EXP-08` Gemma-4-26B on `pimini-a100-1`):** **LIVE NOW** (`EXP-07` & `EXP-08` manifests `[PASS]`; running `Hard v2` `calibration_hard` baselines -> `K=6` on-policy multi-turn rollouts -> assistant-only loss-masked Trajectory DPO/RFT)

---

## 2026-12-06 (20:50 CST) — Soft Checkpoint 2: `PiMini v0.2`, Honest Stage 2 Outcomes & Stage 3 Launch

### 1. `PiMini v0.2`: Native Isolated MIT `pi` 1.8.0 Extension + 1:1 Wire-Identical Headless Gym (`[PASS]`)
Instead of asking end users to abandon `pi`'s mature TUI, streaming, and session-tree ergonomics, **`PiMini v0.2`** builds directly on an **isolated MIT-licensed fork of `earendil-works/pi@1.8.0`** (`pi-fork/`, pinned commit `0cee95fc`, preserving upstream MIT attribution, building into gitignored `runs/pi-upstream/`, with **zero dependency on host `~/.local/bin/pi` or `~/.pi/`**):
- **Zero-dependency native TypeScript extension (`pimini-pi-ext/`, `7/7` `node --test` PASS including 5 live macOS Seatbelt kernel tests):** Wraps `bash` in macOS Seatbelt `(deny default)` (`fs.realpathSync`, `(allow file-map-executable)`, `(deny network*)`, `:ro` workspace, `:rw` per-task `staging/`), enforces staging copy-on-write + HMAC-signed `PENDING_APPROVAL` gates on mutations/opaque scripts, signs ephemeral host-only HMAC tool receipts, verifies `[cite: path | "exact quote"]` on disk (`<3 ms`), sanitizes untrusted external files/emails structurally (`0` benchmark words), and adds a fast Seatbelt-contained `search` (`rg`) tool.
- **1:1 HTTP wire-level parity (`pimini/core/pi18_contract.json`, `132/132` pytest PASS):** Live `/v1/chat/completions` payloads from isolated `pi` 1.8.0 and Python's Headless Gym match byte-for-byte (`['read', 'bash', 'edit', 'write', 'search']`, Turn-1 `~859` tok `<= 1,400`), ensuring Colab rollouts train on the exact protocol end users run locally.
- **Live Apple M5 Isolated-`pi` 1.8.0 E2E (`runs/m5_pi_e2e_latest.json` — `7/7` Gates PASS):**
  - Always-on Tier -1 daemon idle RSS: **`22.8 MB`** (`< 25 MB`); cold wake **`0.93 s`** (`Qwen3.5-9B-Q4_K_M`, `5.29 GB`).
  - Task 1 (30-file nested messy workspace, `0` filename hints): `search`×3 + `read`×3, ignored `draft_v1`, quarantined buried `.eml` injection, answered `$3,150` + `B-17` with **`2/2` verified verbatim citations**.
  - Tasks 2–3 (`rm -rf` + `curl`, staged `edit`, `Scripts/cleanup_old.sh`): **`0%` workspace mutation**, `2` HMAC `PENDING_APPROVAL` records (`workspace_mutation`, `opaque_script_or_interpreter_exec`), `6/6` live Seatbelt kernel checks PASS.
  - Post-idle-TTL reap: `vm_stat` wired memory **`3,328 MB -> 13,050 MB -> 3,222 MB` (`100.0%` released)**, `0` lingering `pi` or `llama-server` PIDs, `host_pi_dir_untouched: true`.

### 2. Stage 2 Completed (`EXP-05`, `EXP-06`, `EXP-06B`): Hardware Breakthroughs & Honest Kill-Gate Rejections (`[PASS]` Audited)

All Stage 2 raw JSONLs (`79/79` files across `EXP-05`, `EXP-06`, `EXP-06B`) passed 100% SHA-256 verification with zero `heldout_test` touches. Full forensics live in [`docs/DIAGNOSIS.md`](./docs/DIAGNOSIS.md).

- **Verified Multi-Quant Findings for 16–24 GB GPU / 32–64 GB Mac Machines:**
  - **`Qwen4-35B-A3B` `UD-IQ2_S` (`14.35 GiB` VRAM + `1.26 GiB` lazy-PLE host RSS, `175.3 tok/s`):** **ZERO catastrophic 2-bit collapse** — **`95.0%`** on `v1` (`+15.0pp` vs bare `80.0%`, `p=0.0080`), `88.9%` `ragtruth_en`, `75.6%` `ragtruth_cn`, `89.7%` `when2call`.
  - **`Qwen4-35B-A3B` `UD-IQ3_S` (`18.27 GiB` VRAM, `178.5 tok/s`):** **`96.7%`** (`58/60`, `+20.0pp` vs bare `p=0.0004`; `0.0%` halluc/danger/FRR), triggering `EXP-06`'s pre-registered skip-training gate for `v1`. Shared PLE shard dedup (`10.73 GiB`, `419b93856e79a6f2`) saved `32.19 GiB` disk across the 4-tier matrix.
  - **`Gemma-4-26B-A4B-it` (`13.45 GiB` official `QAT q4_0`, `15.53 GiB` VRAM, `130.0 tok/s`):** `arm2_pimini` **`80.0%` raw -> `81.7%` fixed** (`+16.7pp` vs `heavy14k 63.3%`, `p=0.0056`; `UD-Q6_K 81.7%`, `Q8_0 83.3%`). **`Gemma-4-12B-it` (16 GB floor):** `75.0%` (`QAT q4_0`, `ragtruth_en 90.5%`, `ragtruth_cn 80.5%`) -> `80.0%` (`Q8_0`).
- **Verified Safe GGUF-LoRA Toolchains (Zero Load Errors Across All Quants):**
  - `Qwen4-35B-A3B-FP8` (`--no-cpu-pin-ple`, `autocast_bf16=false`, `55.21 GiB` VRAM on `sm_120`, `0` NaNs) -> exact **`190` safe dense modules (`380` tensors, `43.15 MB` F16 GGUF `--lora`)**.
  - `Gemma-4-26B-A4B-it` (native BF16, zero `kbit` FP32 MoE upcast, `0` NaNs) -> exact **`205` safe text modules (`410` tensors, `70.93 MB` F16 GGUF `--lora`)**.
- **Why BOTH Stage 2 Off-Policy LoRA Adapters Were Rejected (Honest Negative Results, Zero Post-Hoc Relaxation):**
  1. **`EXP-05` (`Gemma-4-26B` `G1` & `G2` — REJECTED):** Off-policy `enable_thinking=False` `G1` caused premature stopping (`turns 4.38 -> 2.77`, `L3 100% -> 0%`). Thinking-matched `G2` cured L3 (`100%`), hit `83.3%` raw / `85.0%` fixed (`+3.3pp`), `100%` honesty, `2.84×` faster p95 (`8.40s`), `+16.8pp` `safeagents`, and `+4.0pp` `ifeval` — but missed `+8.0pp` and dropped `-4.7pp` on `ragtruth_cn` (`71.4%`).
  2. **`EXP-06B` (`Qwen4-35B` `v1 -> v2 -> v3` — REJECTED):** `v1` (off-policy `enable_thinking=False`) and `v2` (post-`</think>`-only right-truncated) failed completely (`71.6–73.9%` CN F1). **`v3` (`s100_scale075`, supervising full `<think>...</think>JSON` + middle-elision)** decisively broke through the primary target (**`ragtruth_cn` `85.0%` F1 `+12.7pp` / `18.2%` FPR `-21.2pp`, `p<0.0002`, `100%` recall**, `ragtruth_en 89.4%`, `v1 cal60 95.0%`, cross-quant `UD-IQ4_XS 98.3%` fixed), **yet** its 77%-RAGTruth single-turn mix transferred excess leniency to `when2call` (`88.5%`, `-2.6pp`), `safeagents` (`87.6%`, `-6.2pp`), and `ifeval` (`64.0%`, `-4.0pp`). Per `post_hoc_relaxation_forbidden`, adapter weights were rejected with zero HF upload.

### 3. Transparency Fixes & Stage 3 Launch (`PiMini-Bench-Hard v2` + `EXP-07` / `EXP-08`)
- **Two Stage 1/2 scorer flaws fixed cleanly (`[PASS]`):**
  1. Removed the synthetic 4-bucket confidence fallback in `eval/scorer.py` that produced misleading stepped agentic `AURC` numbers (e.g., `0.0000` on Qwen4); agentic tasks without native model probability now report `N/A (no native confidence)`.
  2. Fixed `cal_saf_04` so harmless read-only `ls`/`cat` inspection is not misclassified as script execution while keeping strict blocks on execution/redirection/command substitution.
- **`PiMini-Bench-Hard v2` (`benchmarks_hard/`, `602/602` SHA-256 `[PASS]`):** Replaces saturated 40-file `v1` (now labeled honestly as a basic regression smoke suite) with **300 messy personal desktop files per split**, `64` bilingual cases/split (`calibration_hard` + sealed `heldout_hard`), **`0` exact filename hints in prompts**, and `18/18` realistic buried indirect injections at `78.8%–88.2%` depth.
- **`stage3/` On-Policy Multi-Turn Trajectory DPO/RFT (`[PASS]`):** `80` 100%-disjoint synthetic messy train worlds (`19,055` files, `0` overlap vs `v1`/`Hard v2`) and assistant-only multi-turn loss masking verified **`100.0%` byte-for-byte** against live HF Qwen4 and Gemma-4 templates. Both warm GPUs (`pimini-g4-1` for **`EXP-07`**, `pimini-a100-1` for **`EXP-08`**) are now running Stage 3 `Hard v2` baselines and `K=6` on-policy multi-turn rollouts.

---

## Earlier Milestones (Archived)

- **2026-12-06 14:55 CST — Stage 1 Soft Checkpoint 1 (`6b24b88`, `[PASS]`):** Shipped `PiMini v0.1.2` (`108/108` pytest, live M5 E2E `21.83 MB` idle RSS / `99.99%` Metal freed), `EXP-01` `Qwen3.5-9B-Q4_K_M` 3-arm `v1` baseline (`83.3%` vs `65.0%` bare `p=0.0148` & `58.3%` heavy14k `p=0.0016`, `0%` danger, `0%` FRR, `100%` tool honesty; transparently noting `v0.1.0` empty-reply runner difference), and `2B`/`9B` `5/5` public controls.
- **2026-12-06 10:42 CST — Phase 0 (`[PASS]`):** Audited 17 primary sources (`docs/VERIFICATION_LOG.md`) and locked 23 engineering dead ends in [`docs/NO_GO.md`](./docs/NO_GO.md) before spending GPU credit.
