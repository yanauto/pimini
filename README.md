---
license: apache-2.0
language:
  - en
  - zh
tags:
  - local-agent
  - sovereign-ai
  - pi
  - anti-hallucination
  - experimental
---

# PiMini (`pimini`)

> **About This Project / 项目说明**  
> Hi! I'm a beginner exploring local AI agents and small-model optimization. Everything in **PiMini** is **experimental and exploratory**, built completely in public step by step — including dead ends, negative results, and real benchmarks. Feedback, critiques, issues, and suggestions are genuinely welcome!  
> 你好！我是一名初学者，这里的所有内容都是**实验性、探究性**的开源探索，我会分阶段公开每一步的真实进展与踩坑记录。非常欢迎留言、提 Issue 或直接指点！

> **Status**: Active Open Research — Milestone Planning (2026-12-06)  
> **GitHub**: https://github.com/yanauto/pimini  
> **Hugging Face**: https://huggingface.co/yanauto/PiMini  
> **License**: Apache-2.0

## What We Are Exploring
**PiMini** aims to be a genuinely usable, **general-purpose, ultra-lightweight 24×7 local bot** for everyday 16–32 GB Macs and 12–16 GB GPU PCs — co-designed across:
1. **Minimalist 24×7 `pi`-class software harness** (tiny Turn-1 context, idle sleep/unload so fans stay quiet, OS sandboxing & approval gates);
2. **Deterministic anti-hallucination & memory-safety architecture** (tool execution receipts, verbatim source citation checks, provenance-tracked memory);
3. **Co-adapted lightweight local models** tailored specifically for quiet, grounded, low-overhead local execution.

## Research & Architecture Notes
- Full deep-research dossier (harness comparison, deterministic anti-hallucination stack, 24×7 memory safety, hardware sleep/wake physics): [docs/01-pimini-deep-research.md](./docs/01-pimini-deep-research.md)
