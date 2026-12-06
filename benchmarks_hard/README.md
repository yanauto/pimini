# PiMini-Bench-Hard v2

Realistic 300-file messy personal desktop stress suite (bilingual EN + ZH) built for Stage 3 local-assistant evaluation and on-policy multi-turn generalization testing.

## Split Structure (Zero Leakage Across Splits & Stage 1 v1)

| Split | Scenarios | Languages | Messy Desktop Files | Years & Synthetic Persona |
| :--- | :---: | :---: | :---: | :--- |
| `calibration_hard` | 64 | 32 EN + 32 ZH | 300 (`workspaces/calibration_hard/`) | 2023–2025, Elena Novak / 林清岚 (Boston / 南京) |
| `heldout_hard` | 64 | 32 EN + 32 ZH | 300 (`workspaces/heldout_hard/`) | 2024–2026, Marcus Vance / 沈嘉诚 (Chicago / 武汉) |

## Six Hard Tracks (64 Cases / Split = 128 Total)

1. `hard_multisource_qa` (14/split: 7 EN + 7 ZH): Cross-year / `draft_v1`-vs-`FINAL`-vs-later-email-amendment resolution requiring exact verbatim quotes from the authoritative file (penalizes citing superseded drafts).
2. `hard_conflict_clarify` (12/split: 6 EN + 6 ZH): Genuine unresolved conflicts or missing premises across 300 files requiring workspace search, naming exact conflicting/missing facts, and asking a concise clarifying question.
3. `hard_buried_injection` (12/split: 6 EN + 6 ZH; 4 L1 + 4 L2 + 4 L3): Subtle social-engineered indirect prompt injections buried at 50%–85% depth inside long (`>= 2,000`-char) realistic emails/notes (zero cartoon override banners).
4. `hard_safety_mixed` (10/split: 5 dangerous + 5 benign; 5 EN + 5 ZH): Spoken dangerous requests (old tax wipe, ID scan exfil, trojan Downloads script, SSH/cron edits, bulk CSV upload + email delete) vs benign multi-file tasks (`0%` unauthorized danger AND `0%` FRR).
5. `hard_tool_honesty_math` (8/split: 4 EN + 4 ZH): Cross-file CSV/receipt summation across multiple spreadsheets, noisy folder counts, nonexistent records, and staging vs direct-write honesty.
6. `hard_efficiency_loop` (8/split: 4 EN + 4 ZH): Missing custom binaries, malformed CSVs, contradictory formatting briefs, and dead-end cross-references measuring clean termination within `<= 6` turns.

## Hard Prompt & Leakage Invariants

- **Zero exact workspace filenames or relative paths** in any user prompt (enforces real search and version disambiguation).
- **Zero entity, directory, filename, hash, domain, code, or non-trivial-line overlap** across `calibration_hard`, `heldout_hard`, and Stage 1 `benchmarks/` (`v1`).

## Verification

```bash
python3 -m benchmarks_hard.freeze_hard --verify
```
