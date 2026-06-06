# GOAL

Maximize **effective tokens/sec** (prefill + decode wall-clock, batch=1) for Qwen3-4B,
Qwen3-8B, Llama-3.2-3B, and Llama-3.1-8B on THIS base M4 Mac mini (16 GB, ~100 GB/s
achievable bandwidth, Metal 4 API, NO M5 matmul accelerators), by discovering a stack of
**small, individually-modest, microarchitecture-level optimizations** (each ~1–10%) that
combine into a **1.3–1.8× aggregate decode speedup at equal output quality**, and writing
each one up so it is **reproducible and shareable** with other Apple-Silicon users.

Method: a disciplined keep/revert experiment loop against a fixed benchmark harness,
guided by GPU performance counters. Build the harness first. Stay scoped to this one
machine — reject portability. Hold a quality gate (lossless track: KL ≈ 0 vs the bf16
reference; fast track: KL < 1%). Never keep a change that fails to beat the current best
stack at equal quality or that breaks the 16 GB budget. Log every experiment to the
ledger. Run autonomously for 2+ days, resuming automatically across the 5-hour usage
windows; persist all state to disk so a cold start can continue seamlessly.

Definition of done: a documented, reproduced stack of optimizations with a measured
aggregate speedup and a per-optimization writeup in `state/SHAREABLE_FINDINGS.md`.
