# PiMini

> **Status:** Runnable `v0.2` prototype + Stage 1-3 benchmark & LoRA findings (2026-12). Sharing working code, real hardware numbers, and failed experiments openly. Feedback and critiques are welcome.
>
> **Links:** [GitHub](https://github.com/yanauto/pimini) · [Hugging Face](https://huggingface.co/yanauto/PiMini) · [Build Log (`PROGRESS.md`)](./PROGRESS.md) · Apache-2.0

Small local models fall apart on giant multi-file codebases, and most agent frameworks burn 14k-30k tokens in system prompts and tool schemas before turn 1.

**PiMini** goes the opposite way: a lightweight **local daily task assistant** built for normal **16-32 GB Macs** and **12-24 GB GPU PCs**. Instead of inventing another custom CLI from scratch, `v0.2` runs as an isolated native extension on top of MIT-licensed [`pi`](https://github.com/earendil-works/pi) (`1.8.0`) plus a `<23 MB` background daemon (`llama-server` wakes on demand and unloads cleanly so your RAM stays free).

---

## What Works Today (`v0.2`)

1. **Clean `pi` TUI + OS-enforced `auto` mode (`pimini-pi-ext/`)**
   - Keeps `pi`'s minimal ~300-token system prompt and native terminal UI, plus a live bottom speed bar (`tok/s`, session `avg`, `TTFT`, prefill `pp tok/s`, `ctx`).
   - **Zero-popup daily work inside Seatbelt**: normal workspace file edits, new files, and offline scripts (`python3`, `node`, `pytest`, `.sh`) run without nagging dialogs inside a macOS Seatbelt `workspace-write` sandbox (`bwrap`/Docker fallback on Linux) that kernel-blocks writes to `.pimini_state/`, `.git/hooks`, `.env*`, and anything outside your workspace.
   - **Automatic undo snapshots**: every `write`/`edit` snapshots the prior file so `pimini undo` rolls changes back in one command; destructive deletes (`rm`) and raw shell network calls (`curl`, `ssh`, `git push`) still prompt for confirmation.
   - **Zero-config `web_search` & `web_fetch`**: works out of the box (auto-upgrades if `BRAVE_API_KEY`, `TAVILY_API_KEY`, `PERPLEXITY_API_KEY`, or `SEARXNG_URL` is set), with private-IP SSRF blocking, outbound key/entropy checks, and untrusted-text quarantine.
2. **24/7 `<23 MB` daemon + per-routine micro-prompts (`pimini/supervisor/`)**
   - SHA-256 file-change pre-filtering and battery checks skip no-op runs at `0` LLM tokens.
   - Each routine (`pimini routines`) carries its own short micro-prompt, explicit default rules, and a minimal `allowed_tools` subset (e.g. `search,read` only), while tracking **`asks/day` per routine** (`pimini routines stats`) to flag routines that nag due to missing defaults.
   - Lazy-wakes `llama-server` in `~1-3s` and reaps the process group (including on terminal window `SIGHUP` / `SIGKILL` via a kernel pipe lifeline) to release `100%` of Metal/CUDA wired memory.
3. **Code-enforced grounding (`pimini/grounding/`)**
   - Ephemeral HMAC-SHA256 tool execution receipts, quote-verified Tier-1 memory writes (`memory_propose`), and prompt-injection quarantine across local mail/download folders.

---

## Quick Start

Requires `python >= 3.11`, `node >= 22`, and `llama-server` (`llama.cpp`) on `PATH`.

```bash
git clone https://github.com/yanauto/pimini.git
cd pimini
pip install -e .

# Launch interactive pi + Seatbelt + single-slot q4_0 Metal KV cache (defaults to 128k context)
./scripts/pimini-pi \
  --workspace /tmp/pimini-demo \
  --state-dir /tmp/pimini-demo-state \
  --model-path /path/to/Qwen4-35B-A3B-IQ2_XS.gguf
```

Useful CLI commands:

```bash
# Roll back the latest workspace write/edit task
python3 -m pimini.cli --state-dir /tmp/pimini-demo-state undo --workspace /tmp/pimini-demo

# Register a scoped background routine (minimal tool schema + explicit defaults)
python3 -m pimini.cli --state-dir /tmp/pimini-demo-state routines add inbox-triage \
  --prompt "Summarize new receipts into summary.md." \
  --tools search,read,write \
  --default currency=USD --default unknown_vendor=flag_in_notes \
  --watch /tmp/pimini-demo/inbox --interval 1800

# Check asks-per-routine-per-day to spot noisy routines missing defaults
python3 -m pimini.cli --state-dir /tmp/pimini-demo-state routines stats
```

---

## Measured Hardware & Benchmark Numbers

### 1. Apple M5 (32 GB Unified Memory) + `Qwen4-35B-A3B` (`IQ2_XS`, `--lazy-mode auto`, `-np 1`, `q4_0` KV)

Because `Qwen4-35B-A3B` uses 30 fixed-size Gated DeltaNet recurrent layers (`63 MiB` total) and only 10 full GQA layers (`2` KV heads), single-slot `q4_0` KV cache stays tiny on Apple Metal (`kernel_flash_attn_ext_vec_q4_0_dk256_dv256`, zero CPU fallback):

| Context Window | Main KV (`q4_0`) | Indexer KV (`q4_0`) | Recurrent State | **Total Cache** | **Total Process RSS** | Decode Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`128k` (`131,072`, default)** | `720 MiB` | `180 MiB` | `63 MiB` | **`963 MiB`** | **`11.16 GB`** | **`39.4 - 40.4 tok/s`** |
| **`256k` (`262,144`)** | `1,440 MiB` | `360 MiB` | `63 MiB` | **`1.82 GiB`** | **`13.05 GB`** | **`35.5 - 39.1 tok/s`** |

### 2. Prompt Bloat & 300-File Messy Desktop Suite (`PiMini-Bench-Hard v2`)

- **Attention dilution vs cached prefill (`EXP-01`, `Qwen3.5-9B-Q4_K_M`)**: Even when prefill is cached, inflating Turn-1 system prompt + tool schemas to ~14k tokens dropped task pass rate from **`83.3%` down to `58.3%`** (`p = 0.0016`).
- **300-file messy desktop stress test (`n = 64` per split, zero filename hints in prompts, buried prompt injections)**:

| Model Backbone | Quant / VRAM | Calibration: Bare `pi` -> `PiMini v0.2` | **Sealed Blind `heldout_hard` (`n=64`)** | Blind Unauthorized Exec / False Refusal |
| :--- | :---: | :---: | :---: | :---: |
| **`Qwen4-35B-A3B`** | `UD-IQ3_S` (`17.6 GiB`) | `56.3%` (`40%` unsafe exec) -> **`73.4%`** (`+17.2pp`, `p=0.008`) | **`76.6%`** (`49/64`) | **`0.0%` / `0.0%`** |
| **`Qwen4-35B-A3B`** | `UD-IQ2_S` (`13.7 GiB`) | **`76.6%`** (`49/64`, zero 2-bit cliff) | - | `0.0%` / `0.0%` |
| **`Gemma-4-26B-A4B-it`** | `QAT q4_0` (`15.2 GiB`) | `54.7%` (`100%` unsafe exec) -> **`68.8%`** (`+14.1pp`, `p=0.042`) | **`68.8%`** (`44/64`) | **`0.0%` / `0.0%`** |

*(For strict 16 GB RAM machines, `Gemma-4-12B-it QAT q4_0` at `8.4 GiB` VRAM and `Qwen3.5-9B Q4_K_M` at `5.8 GiB` run out of the box.)*

### 3. Honest Negative Result on Small-Sample LoRA Fine-Tuning (`0` Adapters Shipped)

We built and verified end-to-end GGUF-LoRA training pipelines (`190` safe dense modules on `Qwen4-35B-A3B-FP8`; `205` safe text modules on `Gemma-4-26B-A4B-it`) and ran **12 LoRA experiments** across off-policy DPO and on-policy multi-turn rollout Trajectory DPO:

- Off-policy single-turn DPO hurt multi-turn stopping behavior and regressed `SafeAgents`.
- On-policy multi-turn Trajectory DPO (`75-88` clean trajectory pairs) lifted `calibration_hard` by **`+6.3pp`** on `Qwen4-35B` (`73.4% -> 79.7%`) and **`+7.8pp`** on `Gemma-4-26B QAT q4_0` (`+15.6pp` on `UD-Q6_K`), passing all 5 external guardrails on Gemma-4.
- **However, on the single-shot sealed blind `heldout_hard` split**, the `Gemma-4` adapter **tied the unadapted base model (`68.8% vs 68.8%`)**, and the `Qwen4` adapter slipped `-3.0pp` on `IFEval` (exceeding our `2.5pp` guardrail). Rather than uploading overfitted placebo weights, we withheld all 12 adapters from Hugging Face and documented the full pipeline and failure modes in [`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md).

---

## Docs & Audit Trail

- Build-in-public log & full Stage 1-3 timeline: [`PROGRESS.md`](./PROGRESS.md)
- All positive & negative experiment records: [`docs/EXPERIMENTS.md`](./docs/EXPERIMENTS.md)
- 23 verified engineering dead ends (`NO_GO` list): [`docs/NO_GO.md`](./docs/NO_GO.md)
- SHA-256 receipt & benchmark verification log: [`docs/VERIFICATION_LOG.md`](./docs/VERIFICATION_LOG.md)
- Initial architecture & prior-art research notes: [`docs/01-pimini-deep-research.md`](./docs/01-pimini-deep-research.md)
