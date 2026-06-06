# RESUME_STATE  (rewrite this at the end of EVERY session)

> A fresh agent reads this first (after CLAUDE.md) to continue with zero chat history.
> Keep it short, current, and honest. If you don't know where you are, say so here and STOP.

## Run status
- Phase: BASELINE (phases: setup → baseline → bound-analysis → banking → research → writeup)
- Last session ended: 2026-06-06 (session 1, in progress)
- Machine verified as base M4 (Mac16,10): **YES** — sysinfo.py passed.
  - Mac16,10, Apple M4, 10 GPU cores (family 9), 16.0 GB, page=16KB, cacheline=128B,
    macOS 26.3 (build 25D125), Metal 4. results/sysinfo.json written.
- Tool/OS builds: mlx=0.31.2, mlx-metal=0.31.2, mlx-lm=0.31.3, numpy=2.4.6,
  transformers=5.10.2, macOS=26.3/25D125. (llama.cpp not installed — MLX-only so far.)
- Python: venv at `.venv` built with **python3.13** (3.13.13). NOTE: system `python3` is
  3.14.5 which has NO mlx wheels yet — always use the venv (`source .venv/bin/activate`).
  uv 0.11.13 is available and was used to build the venv / install deps (fast).

## Environment setup — DONE
- venv created (python3.13), requirements installed, MLX GPU smoke test passed
  (matmul runs on Device(gpu,0); get_peak_memory/reset_peak_memory/clear_cache/set_wired_limit
  all present).
- xctrace 16.0 present (full Xcode at /Applications/Xcode.app) → Metal System Trace bound
  analysis IS possible on this machine.

## Models
- Downloaded to HF cache (~/.cache/huggingface/hub): Llama-3.2-3B-Instruct-4bit (1.7G),
  Qwen3-4B-4bit (2.1G). Meta-Llama-3.1-8B-Instruct-4bit + Qwen3-8B-4bit + bf16 references
  (Llama-3.2-3B-bf16, Qwen3-4B-bf16) downloading in background (results/tmp/download.log).
- 8B bf16 references intentionally NOT downloaded (won't fit alongside in 16GB) — for 8B
  quality gate use highest-precision build that fits (8-bit) and NOTE it, per download script.

## Current best stack
- Config file: results/best_stack.json  (does not exist yet — no keepers)
- Aggregate effective tok/s vs baseline: n/a (baseline not yet established)

## In flight (mid-experiment, must resolve first)
- BASELINE MATRIX running in background: `bash runner/run_baselines.sh` (PID was 33236),
  log results/tmp/baselines.log, watcher task b28qj2xwo notifies on completion. Writes
  results/baselines/<model>_ctx<C>.json + results/baselines/SUMMARY.csv (one row per config as
  it finishes — RESUMABLE: if interrupted, check the CSV and re-run only the missing configs
  via MODELS/CONTEXTS env vars in the script).
  Done so far: Llama-3.2-3B @256 (eff 25.4/dec 27.9), @2048 (eff 18.2/dec 25.4); @8192 + the
  other 3 models pending.

## Immediate next step (when baselines finish)
1. Read results/baselines/SUMMARY.csv; sanity-check vs docs/01 ceilings (8B-Q4 should be ~18-22
   eff; >30 would signal a measurement bug). Write the per-model baseline table here.
2. Bound analysis (GUI-free): tabulate effective_bw = model_gb×decode_tps vs ~100 GB/s. Early
   signal: 3B sits at ~43-47 GB/s = ~45% of ceiling => DEQUANT/COMPUTE-bound (matches UVA
   19-46% buffer-util finding), NOT bandwidth-saturated. Confirm via cross-model GB/s scaling.
   Optionally archive ONE Metal trace (harness/profile_gpu.sh); can't parse .trace headless, so
   the conclusion rests on the bandwidth math.
3. Run e01: `python runner/experiments/e01_run.py --model mlx-community/Qwen3-8B-4bit
   --context 8192 --workload rag --pairs 10 --bits 8` (then Llama-3.1-8B). Gate + ledger auto.

## STRATEGY NOTE (derived this session — read before choosing experiments)
- Machine looks DEQUANT/COMPUTE-bound at Q4 (~45% of bandwidth ceiling), not bandwidth-bound.
  So pure-bandwidth flag levers (KV quant) may give LESS than the catalog's 5-15% here — e01 is
  a falsifiable test. The biggest reachable BOUND-AGNOSTIC win is SPECULATIVE DECODING (fewer
  forward passes per accepted token helps regardless of bound), esp. PLD/n-gram on
  input-grounded workloads (code/RAG/summarization). Prioritize e15. The dequant diagnosis
  makes e09 (in-loop dequant minimization) the top KERNEL item — needs from-source MLX build.

## Open questions / risks
- Bench.py uses mlx_lm.stream_generate; KV-quant knobs (kv_bits/kv_group_size/
  quantized_kv_start) are passed only if the installed mlx-lm accepts them — verify they take
  effect (mlx-lm 0.31.3 should support them via the cache; confirm the fused path).
- Kernel-level catalog items (e05,e06,e07,e09,e10,e12) need a custom MLX build from source
  (pip install is binary). Treat those as research-grade / later; bank flag- and Python-level
  wins first (e01 KV quant, KV group-size/quantized-kv-start tuning, mx.set_wired_limit to
  avoid paging, mx.compile, speculative/PLD decoding e15).
- 16 GB budget: only ever load ONE model at a time for bench; quality.py loads candidate+ref
  together — fine for 3B/4B (4bit+bf16), tight for 8B (use 8-bit ref, short positions).
