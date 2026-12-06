# PiMini Architecture & Prior-Art Notes

> **Status:** Working literature scan & architecture baseline (2026-12-06, UTC+8). Drafted with LLM assistance and actively being validated against hardware benchmarks.

**Core references:** Maarten Grootendorst's *A Visual Guide to Agent Harnesses* (2026-11-30 snapshot comparison), `NousResearch/hermes-agent` issues (#13983, #46082, #58005, #61265, #81837), `openclaw/openclaw` incident reports (2026-02 email wipe, CVE-2026-32048, ClawHavoc), `earendil-works/pi` (`Pi Durable`, `pi-mom`), `ZeroClaw` / `NanoClaw` / `PicoClaw` / `OpenFang`, `jundot/omlx`, `llama-swap`, and 2025-2026 grounding & memory-safety papers (`arXiv:2509.04664`, `2506.09038`, `2603.10060`, `2605.21102`, `2609.19425`, `2605.17028`, `2609.13889`, `2607.06595`, `2607.14651`, `2601.03027`, `2509.25760`, `2604.17073`, `2609.38850`, `2611.25135`, `2502.17125`).

---

## 1. Core Takeaways

1. **Why standard agent frameworks crush small local models:**
   - **Hermes Agent** (~344K core / 1.3M total LOC) burns **~13.9k tokens on Turn 1** (~4.0k startup files + ~9.9k across 21 tool schemas; real-world setups in #13983 hit 16k-18k), forcing a 64K context floor and multi-minute local prefill stalls (#61265).
   - **OpenClaw** (~1.6M / 4.9M LOC) burns **~14.2k tokens on Turn 1** (~10.5k startup files).
   - **`pi`** (`earendil-works/pi`, ~116K / 176K LOC) starts at **~1.4k tokens** with 4 core tools (`read`, `write`, `edit`, `bash`) — roughly **10x lighter** before the first user turn.
2. **80-90% of hallucination & 24/7 reliability comes from deterministic harness checks (under 15 ms, 0 GPU), not model weights alone:**
   - Reasoning fine-tuning alone can degrade abstention by 24% (*AbstentionBench*, `arXiv:2506.09038`), and raw JSON parsing + MCP tool-name collisions cause 27%-60% tool hallucinations on both 7B and 675B models (`arXiv:2609.19425`).
   - Most failures can be caught in code via **HMAC tool execution receipts**, **closed-world grammar-constrained tool parsing**, **normalized substring citation checks**, and a lightweight **396M `LettuceDetect-large` faithfulness gate**, leaving post-training to cover the remaining epistemic edge cases.
3. **Hardware reality requires a 3-tier sleep/wake runtime and two hardware profiles:**
   - Fitting `Qwen4-35B-A3B` onto a 16 GB daily-driver laptop alongside a browser and IDE will swap-thrash regardless of pruning (even 50% expert-pruned builds take ~11.5-14.2 GB hot RAM, and pruning beyond 25% severely degrades factual recall).
   - **Solution:** Run a tiny deterministic daemon (**Tier -1**, under 15 MB) + lightweight CPU/Metal gatekeeper (**Tier 0**, under 2 GB) -> wake the main worker (**Tier 1**) on demand and unload after idle TTL (`Qwen3.5-9B` for 16 GB machines; pruned/quantized `Qwen4-35B-A3B` for 32 GB Macs & 12-16 GB GPUs with 32 GB system RAM).

---

## 2. Harness Comparison & Minimal `pi` Extensions

### 2.1 Turn-1 Overhead Across Existing Harnesses

| Framework | Codebase (Core / Total) | Turn-1 Context Overhead | 24/7 & Isolation Primitives | Bottlenecks / Strengths on 12-32 GB Local Setups |
| :--- | :--- | :--- | :--- | :--- |
| **Hermes Agent** (`NousResearch`) | 344K / 1.3M LOC (Py/TS) | **~13.9k** (4.0k files + 9.9k for 21 tools; 16-18k in #13983) | `/loop`, `SKILL.md` self-authoring, chat gateways | Heavy schema overhead; slow `llama.cpp` prefill (#61265); 64K floor strains 16-32 GB RAM; background reflection competes for single-GPU compute. |
| **OpenClaw** (embeds `pi`) | 1.6M / 4.9M LOC (TS) | **~14.2k** (10.5k startup files + 3.7k for 7 tools) | 30+ channels, 30m heartbeat, memory flush, night dreaming | ~1 GB+ Node control plane; large prompt tax; documented failure modes (compaction amnesia, CVE-2026-32048 sub-session sandbox drop, 73.7% PMPA memory poisoning). |
| **OpenCode** (`v2.0.29`) | 115K / 385K LOC (TS) | **~5.4k** (2.1k prompt + 3.3k for 12 tools) | Stateless HTTP + SQLite resume, read-only sub-agents | Clean patterns worth borrowing: SQLite session resume, read-only sub-agents compressing 40K search output into 200-token summaries, single-flag read-only mode. |
| **`pi`** (`earendil-works/pi`) | 116K / 176K LOC (TS) | **~1.4k** (4 core tools: `read`/`write`/`edit`/`bash`) | RPC, JSONL tree, `Pi Durable` checkpoints, `pi-mom` file queue | **Best baseline:** 10x lower Turn-1 token tax; surgical edits; truncated tail logs; live steering. `pi`-adapted LoRAs cut step counts (59 -> 23) and token usage by 4.5x. |
| **ZeroClaw / NanoClaw / OpenFang** | 500 - 137K LOC (Rust/Go/TS) | Minimal (tool-dependent) | Ephemeral containers (`NanoClaw`), WASM + audit chain (`OpenFang`) | Proves a 24/7 daemon shell needs under 10 MB RAM with default-deny sandboxing, though models aren't co-tuned for their loops. |

### 2.2 Six Thin Additions Over Core `pi`

1. **Event-driven triggers (no blind 30m LLM heartbeats):** `pi-mom` file-drop queues + OS-native watchers (`launchd` `WatchPaths` / `FSEvents`, Linux `inotify`) + **0-LLM deterministic pre-filters** (wake the model only when file hashes, IMAP UIDs, or diffs actually change).
2. **Crash recovery:** `Pi Durable` SQLite/JSONL checkpoints (`kill -9` safe) + mandatory idempotency keys on external side effects.
3. **Externalized memory (lean MVP):** Git-versioned Markdown ground truth (with SHA-256 provenance and trust tiers) + rebuildable SQLite index (starting with zero-RAM FTS5 BM25 + 30-day decay; optional vector index only on 32 GB setups). Unverified model outputs never overwrite core rules.
4. **Sandboxing & approval gates:** Break Simon Willison's "lethal trifecta" (untrusted input + private data + external write/network access). Use OS sandboxing (`anthropic/sandbox-runtime`, `agent-safehouse`, or `apple/container`), default read-only mounts, and write to `staging/` awaiting human approval for destructive or external actions. Enforce strict sandbox inheritance on sub-sessions.
5. **Loop circuit breakers & out-of-band kill switch:** Hard `MAX_TURNS` / `MAX_WALL_CLOCK` limits, automatic trip when identical `(tool, args_hash)` repeats 3+ times, and an **out-of-band `SIGKILL` stop** rather than queuing `"STOP"` messages behind active inference.
6. **Idle unload & power hygiene:** On macOS, use `jundot/omlx` (idle TTL unload + reclaimable `mmap` + SSD-tiered KV cache). On Linux/Windows NVIDIA GPUs, use `llama-swap` process termination (avoiding `llama-server --sleep-idle-seconds` holding CUDA contexts at 50-100 W idle draw). Gate background maintenance on AC power (`pmset -g batt`).

---

## 3. Grounding & Memory-Safety Stack

### 3.1 Why Quantized/Pruned Small Models Hallucinate More in 24/7 Loops

- **Four recurring failure modes:**
  1. *Parametric guessing:* Standard RLVR rewards lucky guesses (`arXiv:2509.04664`); reasoning SFT hurts abstention (`arXiv:2506.09038`).
  2. *Multi-step context drift & quantization rounding:* Multi-turn summarization compounds closed-domain errors (*VeriTrail*, ICLR 2026), while 4-bit rounding drops rare PII/ID tokens (`arXiv:2609.25014`).
  3. *Tool & action fabrication:* Raw JSON tool parsing sees 11x higher malformed/hallucinated calls, and flat multi-MCP namespaces trigger 27%-60% tool collisions (`arXiv:2609.19425`).
  4. *Memory poisoning loops:* Day-1 hallucinations or untrusted email/message content written into `MEMORY.md` become trusted context by Day 7 (*PMPA*, *GhostWriter*, *MemPoison*).
- **Compression guardrails:**
  - **4-bit (`Q4_K_M` / `IQ4_NL`):** Pair with activation-aware quantization (MACaQ), keep sensitive layers in BF16, and rely on code-level verification.
  - **2-3 bit (`IQ2`):** Avoid for unattended 24/7 tool loops due to severe logit distortion.
  - **MoE expert pruning (`REAP` / `HOPE`, `arXiv:2609.18916`):** Pruning removes long-tail factual pathways permanently. Cap expert pruning at **25% max**, and treat the local model strictly as a **bounded context processor**, not a world-knowledge encyclopedia.

### 3.2 Five-Layer Grounding Funnel (Ordered by Engineering ROI)

| Layer | Mechanism & Reference | Latency / Compute | What It Catches |
| :--- | :--- | :--- | :--- |
| **1** | **HMAC Tool Execution Receipts** (*NabaOS*, `arXiv:2603.10060`) | Under 15 ms / 0 GPU | Host signs every tool run (`exit_code`, `stdout_sha256`, `files_mutated`, `record_count`, `truncated`). Catches 94.2% fake tool refs, 87.6% count fabrications, and 91.3% false "not found" claims. UI reads receipts directly. |
| **2** | **Closed-World Grammar Parsing + `mcp_<server>__<tool>` Isolation** (`arXiv:2609.19425`) | Under 1 ms / 0 GPU | Grammar-constrained decoding (GBNF) + strict schema validation before execution; eliminates raw JSON fabrication and multi-MCP naming collisions. |
| **3** | **Normalized Substring Citation Check** (*VerbatimRAG*, `arXiv:2605.21102`) | Under 1 ms / 0 GPU | For same-language file Q&A, require `{statement, citations: [{file_path, file_sha256, exact_quote}]}` and verify whitespace-normalized quotes against disk files; mark mismatches `[UNVERIFIED]`. |
| **4** | **Deterministic-First PII Redaction Pipeline** | Under 25 ms / CPU | Regex + checksum rules (Luhn, IBAN, API keys/tokens) + span-offset masking with zero-diff verification on unmasked text (optional local NER sidecar when needed). |
| **5** | **Lightweight Faithfulness Gate (`LettuceDetect-large`, 396M MIT, `arXiv:2502.17125`)** | 17-33 ms / Under 1 GB | Achieves **79.22% RAGTruth F1** at 396M params (matching 27B `Cloudflare/clef` at 1/68th the size; note that 9B `clef-flash` scores only 35.6% on RAGTruth and is skipped). Triggered only on outbound summaries and memory writes. |

### 3.3 Preventing Memory Poisoning

1. **Two-tier storage:**
   - **Tier-0 (Immutable raw sources):** Read-only source files/snapshots with SHA-256 hashes; never mutated by the LLM.
   - **Tier-1 (Structured Git memory):** Every entry carries `trust_tier` (`T0_USER_DIRECT`, `T1_VERIFIED_TOOL`, `T2_EXTERNAL_UNTRUSTED`, `T3_MODEL_INFERENCE`), `provenance` (`source_uri`, `source_sha256`, `exact_quote`), and `ttl_days`.
2. **Three invariants:**
   - *No trust bootstrapping:* `T2`/`T3` entries cannot promote themselves to `T1` or authorize irreversible actions without re-checking Tier-0 raw files.
   - *Write-time gating:* External messages/files cannot modify system rules or `SKILL.md`; memory writes must pass quote verification + `LettuceDetect`.
   - *Source invalidation & diff review:* Hash changes in Tier-0 automatically invalidate derived memories; daily maintenance produces a short `git diff` summary for quick human review.

### 3.4 Post-Training Plan & Explicit Non-Goals

- **Targeted LoRA adaptation:**
  - Freeze routed experts/vision towers on MoE builds and train compact dense-layer LoRA adapters (`self_attn`, `linear_attn`, `shared_expert`) for clean GGUF export.
  - **Stage A (Offline preference tuning):** Faithfulness & context DPO (*F-DPO* `arXiv:2601.03027` + *Context-DPO* `arXiv:2412.15280`) over RAGTruth, Bi'anBench, counterfactual conflicts, and local receipt/citation pairs.
  - **Stage B (Calibrated abstention):** Ternary reward structure (*TruthRL* `arXiv:2509.25760` + *Abstain-R1* `arXiv:2604.17073`) rewarding verified answers, giving partial credit only for *specific* missing-evidence abstentions (0 reward for lazy refusals), and penalizing unsupported claims. Evaluate with **AURC / Coverage@Risk / ECE** (`arXiv:2609.38850`) on post-quantized GGUFs rather than raw refusal-inflated NHR.
- **Explicit NO-GOs (skipped on purpose):**
  - *Contrastive decoding (`DoLa` / `CAD` / `CFG`):* `CFG` was removed in `llama.cpp#10774`; `CAD` halves throughput via 2x forward passes.
  - *Multi-sample Semantic Entropy:* 5x-10x latency overhead and drops near 0.54 AUROC under 4-bit quantization (`arXiv:2606.02628`).
  - *Off-the-shelf hidden-state probes:* Vulnerable to prompt-template leakage (*PARALLAX*, `arXiv:2605.17028`).

---

## 4. Hardware Budgets & Three-Tier Runtime

### 4.1 Real-World Coexistence Budgets (Alongside Browser + IDE)

> **Model note (as of 2026-12):** Official Qwen4 open weights currently start at `Qwen/Qwen4-35B-A3B` (MoE, 3B active), with sub-10B dense Qwen4 variants not yet released. Profile S (16 GB RAM) therefore uses **`Qwen3.5-9B`**, while Profile M (32 GB RAM / 12-16 GB VRAM) runs pruned/quantized **`Qwen4-35B-A3B`**.

| Target Hardware | OS + Browser Baseline | Resident Budget (Tier -1 + Tier 0) | On-Demand Peak (Tier 1) | Idle / Active Power | Recommended Model Profile |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **16 GB MacBook / Mac Mini** | 7-10 GB | **Under 1.5 GB** | **5-7.5 GB** | 2-4 W / 18-35 W | **Profile S:** `Qwen3.5-9B` (~6.5 GB Q4/MACaQ). Do not force 35B-A3B onto 16 GB daily drivers. |
| **32 GB Mac (M-series)** | 8-12 GB | **Under 2.5 GB** | **14-19 GB** | 3-6 W / 25-45 W | **Profile M:** `Qwen4-35B-A3B` (<=25% HOPE pruned, ~12.6 GB) + `oMLX` lazy `mmap` PLE + SSD KV cache (30-50+ tok/s). |
| **12 GB GPU PC + 32 GB RAM** | 8-12 GB RAM + 1.5 GB VRAM | **0 GB VRAM** (`llama-swap` kill) | ~10.5 GB VRAM + 12-16 GB RAM | 10-12 W GPU idle | **Profile S** (`Qwen3.5-9B` full VRAM, 45-85 tok/s) or **Profile M** with CPU-resident PLE. |
| **16 GB GPU PC + 32 GB RAM** | 8-12 GB RAM + 1.5 GB VRAM | **0 GB VRAM** (`llama-swap` kill) | ~13-14.5 GB VRAM + 12-15 GB RAM | 10-12 W GPU idle / 250 W active | **Profile M:** Pruned/quantized `Qwen4-35B-A3B` (~12.6 GB) in VRAM + PLE in system RAM (70-120+ tok/s). |

### 4.2 Three-Tier Execution Flow

1. **Tier -1 — Deterministic `pi` Daemon (under 15 MB RAM, ~0 W idle)**
   - ~1.4k Turn-1 prompt overhead, 4-5 core tools, compact routine-specific prompts.
   - 0-LLM event pre-filters, HMAC tool receipts, grammar-constrained tool calls, normalized quote checks, `Pi Durable` checkpoints, OS sandbox + `staging/` approval queue, and Git/SQLite memory.
2. **Tier 0 — Lightweight Gatekeeper (under 1.5-2 GB RAM, CPU/Metal, 20-50 ms)**
   - `LettuceDetect-large` (396M) faithfulness gate on memory writes and summaries.
   - Tiny router (`Qwen3.5-2B/4B` or `LFM3-1.7B` with classification head) deciding whether an event needs Tier 1 wake-up and selecting only the 1-2 relevant routine schemas.
3. **Tier 1 — On-Demand Worker (`oMLX` on Mac / `llama-swap` on PC, auto-unloads after 120s idle)**
   - **Profile S (16 GB):** Task-tuned `Qwen3.5-9B`.
   - **Profile M (32 GB / 16 GB GPU):** `Qwen4-35B-A3B` (<=25% HOPE pruning + MACaQ quantization + dense-layer task/grounding LoRA).

---

## 5. Roadmap & Open Questions

### Incremental Milestones
- **Milestone 0 (Harness & Eval Baseline, 0 GPU):** Minimal `pi` daemon + `Pi Durable` + HMAC receipts + substring quote verifier + PII redactor + two-tier Git/SQLite memory + `oMLX`/`llama-swap` idle unload, locked against a reproducible local evaluation suite (local file Q&A, PII redaction, multi-day memory-poisoning replay, RAGTruth, When2Call).
- **Milestone 1 (Quantization & Pruning Baseline):** Controlled ablations on `Qwen4-35B-A3B` (PLE quantization sensitivity + <=25% HOPE pruning + MACaQ) targeting 32 GB Macs and 16 GB GPUs.
- **Milestone 2 (Tier-0 Router & Gatekeeper):** Train and benchmark the lightweight wake/routing head against 24-hour personal event logs.
- **Milestone 3 (Task & Grounding LoRA):** Dense-layer F-DPO + calibrated abstention tuning for short-step `pi` routines, validated directly on post-quantized GGUF builds.

### Open Questions Under Test
- Exact hallucination and PII recall delta when combining <=25% HOPE expert pruning with `IQ3_S`/`IQ4_XS` MACaQ quantization on `Qwen4-35B-A3B`.
- False-wake vs. missed-event rates of the Tier-0 router + `LettuceDetect-large` over 24-hour real-world filesystem/message logs.
- 72-hour memory footprint and idle power curves of `Pi Durable` + `oMLX` SSD-tiered KV caching under repeated sleep/wake cycles on Apple Silicon.
