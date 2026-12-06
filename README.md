# PiMini

> **Status:** Early research & architecture stage (2026-12). Sharing design notes, benchmarks, and dead ends openly as I build it out. Feedback and critiques are very welcome.
>
> **Links:** [GitHub](https://github.com/yanauto/pimini) · [Hugging Face](https://huggingface.co/yanauto/PiMini) · Apache-2.0

Small local models struggle with massive codebases, and most agent frameworks burn 10k-14k tokens just to boot up.

**PiMini** goes the opposite way: a narrow, lightweight **24/7 local assistant** built for normal **16-32 GB Macs** and **12-16 GB GPU PCs**. It handles everyday files and local routines on your own machine without sending private data to the cloud.

## What I'm Building & Testing

1. **Minimal `pi`-style agent harness**
   Tiny Turn-1 prompt overhead, idle model unload so RAM stays free and fans stay quiet, plus OS sandboxing and hard approval gates before running anything risky.
2. **Code-enforced grounding checks**
   Instead of trusting a small model not to hallucinate, verify tool execution receipts in code, check exact quotes against local files, and track where stored memory entries actually came from.
3. **Task-tuned small local models**
   Lightweight local models (Qwen3.5-9B for 16 GB RAM; pruned Qwen4-35B-A3B for 32 GB Macs & 16 GB GPUs) fine-tuned specifically for scoped daily tasks rather than heavy coding or open-ended chat.

## Design Notes

- Architecture & prior-art notes (harness overhead comparison, grounding checks, memory safety, idle unload/wake): [docs/01-pimini-deep-research.md](./docs/01-pimini-deep-research.md)
