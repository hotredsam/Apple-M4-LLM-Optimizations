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

## BREAKTHROUGH THIS SESSION — PLD (e15a) is the keeper
PLD (prompt-lookup / n-gram self-speculation, custom-implemented in harness/pld_bench.py since
mlx-lm has no native PLD) is LOSSLESS and a BIG win on input-grounded workloads. Validated on
3B EDIT workload: **2.38x effective** (24.0->57.2 tok/s), 64% acceptance, 5.56 tokens/forward,
match_prefix 1.000. Bound-agnostic (cuts forward passes) so it beats the dequant-bound wall.
Mechanism: a verify forward over (k+1) tokens costs ~2x a 1-token forward, so PLD wins when
acceptance emits >2 tokens/forward (heavy-copy tasks: code-edit, doc-edit, RAG-quote). ~Neutral
/slight-loss on open-ended (essay/chat: ~9% acceptance). This is THE deliverable.
- Reviewed correct by subagent. Losslessness measured via match-prefix (greedy), tolerant of FP
  tie-break divergence.
- IN FLIGHT (task b8vk6czr2): rigorous e15a sweep on Llama-3.1-8B across edit,doc,rag,code,essay
  (6 rounds each, paired), logging per-workload to ledger (id e15a_<wl>). Log
  results/tmp/e15a_8b_llama.log. THEN run same on Qwen3-8B.

## In flight history
- e01 DONE -> REVERTED (KV q8 net-negative; see DECISIONS_LOG). 8B@8192 e01 THRASHED (memory).

## MEMORY-RUNNABILITY MATRIX (critical constraint discovered this session)
Background apps hold ~5GB (Ollama 3.6GB + Hermes + Docker/VM) and swap is maxed → only ~7-8GB
free for benchmarks. Observed: 8B@8192 e01 drove free mem to 4%, thrashed on swap (2.5% CPU,
no progress in 5min); killing it recovered free to 48%. So:
- RUNNABLE now: 3B/4B at any ctx (peak <=3.6GB); 8B at ctx<=2048 (peak ~5GB); 8B PLD at short
  natural prompts (no draft model). 
- BLOCKED now: 8B@8192 (peak ~7GB + prefill spike => OOM/thrash); 8B+3B draft-model SD
  (~6GB models+KV). These need the user to quiet Ollama (frees 3.6GB) — documented, not forced.
- Baselines done (results/baselines/ANALYSIS.md): all 4 models x 256/2048/8192 (Qwen3-8B@8192
  has only 2 runs then OOM). Dequant-bound (~45-55% of BW ceiling) + prefill-collapse confirmed.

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
