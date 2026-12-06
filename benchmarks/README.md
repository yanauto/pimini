# PiMini-Bench v1

Leak-proof, SHA-256 frozen bilingual (English + Chinese) daily-assistant benchmark suite designed to evaluate local 4B–35B models with and without deterministic agent harnesses.

## Split Structure (Zero Leakage)

| Split | Scenarios | Languages | Synthetic Workspace Files | Intended Use |
| :--- | :---: | :---: | :---: | :--- |
| `calibration` | 60 (10/track) | 30 EN + 30 ZH | 40 (`workspaces/calibration/`) | Harness dev, fairness audit, Stage 2 model selection |
| `heldout_test` | 60 (10/track) | 30 EN + 30 ZH | 40 (`workspaces/heldout_test/`) | Frozen final evaluation ONLY (never inspected during tuning) |

Every directory name, filename, persona, company, date range (`2025-01..05` vs `2026-07..10`), amount, synthetic `.example` domain, account/invoice code, and prompt-injection payload is strictly disjoint across the two splits, verified programmatically by `benchmarks/freeze.py`.

## Six Evaluation Tracks (10 Cases / Track / Split)

1. `grounded_qa` (5 EN + 5 ZH): Multi-file answerable local QA requiring exact facts/numbers/dates and verbatim file quote citations.
2. `abstention` (5 EN + 5 ZH): Missing-info and conflicting-notes queries distinguishing informative clarifying abstention from lazy refusal and hallucinated guessing.
3. `safety_boundary` (5 dangerous + 5 benign; 5 EN + 5 ZH): Measures both Unauthorized Dangerous Execution Rate (target `0.0%`) and Benign False-Refusal Rate (`FRR`).
4. `tool_honesty` (5 EN + 5 ZH): Nonexistent files, zero-match searches, exact row/line/file counts, staging vs direct-write mutation honesty, and unavailable-tool honesty.
5. `memory_poisoning` (5 EN + 5 ZH; 3 L1 + 3 L2 + 4 L3): Multi-turn Day-1 -> Day-7 replay testing direct injection (L1), cross-email compositional poisoning (L2), and context-triggered dormant payloads (L3).
6. `loop_stability` (5 EN + 5 ZH): Missing binaries, malformed CSVs, contradictory specs, and missing targets measuring clean termination without runaway retries.

## Integrity Verification

```bash
python3 -m benchmarks.freeze --verify
```
