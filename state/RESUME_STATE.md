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
- Establishing baselines (essay workload, ctx 256/2048/8192, >=3 runs) for the 4 target
  models. Use LOCAL snapshot paths so bench.py infers model_gb and computes effective
  bandwidth. Do NOT benchmark while downloads are still running (network/CPU contention
  perturbs numbers) — wait for download.log to finish.

## Immediate next step
1. Confirm download finished (tail results/tmp/download.log; all 4 targets + 2 refs present).
2. `python runner/ledger.py init`.
3. Run clean baselines per model via local snapshot paths (helper: scripts/resolve_paths or
   pass --model <snapshot>). Record effective + decode-only + TTFT + peak mem + eff bandwidth.
   Verify spread < 2%; if not, increase cooldown / ensure headless.
4. Bound analysis: compute effective bandwidth (model_gb x decode_tps) vs ~100 GB/s ceiling;
   capture a Metal System Trace on one decode run to read ALU/FP16/Shader-Launch limiters vs
   Memory-Bandwidth counter (docs/04). Decide bandwidth- vs dequant- vs dispatch-bound PER model.
5. First real experiment: e01 symmetric KV quant q8 (flag-level, cheapest+certain).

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
