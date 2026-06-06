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

## KEY RESULT THIS SESSION — PLD (e15a) is the one reachable win (workload+model dependent)
PLD (prompt-lookup / n-gram self-speculation, custom-built in harness/pld_bench.py; mlx-lm has
no native PLD). Argmax-faithful (quality-neutral; not bit-exact — batched-verify FP can take an
equal-valid greedy branch; plain greedy IS deterministic, confirmed). Bound-agnostic (cuts
forward passes) so it beats the dequant wall. Reviewed correct by subagent.
- 3B EDIT: 2.38x effective (24->57 tok/s), 64% accept, 5.56 tok/fwd. HUGE.
- 8B (Llama-3.1) NON-adaptive: EDIT 1.15x, DOC 1.44x (KEEPERS); rag/code/essay 0.70-0.74x (NET
  LOSS — 8B copies less literally, 5-8% accept). So PLD is a PER-WORKLOAD win, not universal.
- Mechanism: ~11-tok verify forward ≈ 2x a 1-tok forward => need >2 tok/fwd (i.e. high accept)
  to win. Copy-heavy (edit/doc/RAG-quote) win; open-ended lose.
- ADAPTIVE mode (sticky skip-when-copy-poor + re-probe) bounds the open-ended downside but
  residual loss remains from prototype per-step PYTHON overhead (3B essay -29%->-17%); on slower
  8B the relative overhead is smaller. Honest framing in SHAREABLE_FINDINGS: PLD = per-workload
  toggle (enable for code/doc edit, RAG-quote, summarize-extract; off/adaptive for chat/essay).
- IN FLIGHT (task bouqkh9vm): canonical ADAPTIVE e15a on Llama-3.1-8B (edit,doc,rag,code,essay,
  6 rounds). Log results/tmp/e15a_8b_llama_adaptive.log. Non-adaptive results saved in
  results/e15a_*Llama*.json + ledger (e15a_<wl> rows).
- SHAREABLE_FINDINGS.md PLD writeup is DRAFTED (update 8B table with canonical adaptive numbers
  when bouqkh9vm finishes).

## PLD TUNED: max_draft=24 is optimal (was 12) — Qwen3-8B doc 2.33x -> 2.94x (bit-exact)
max_draft sweep (Qwen3-8B doc): md8=1.59x, md16=2.31x, md24=2.94x, md32=2.19x. Optimum 24:
beyond it the longer verify forward costs more than the extra acceptance. Confirming md24 on
other keepers (task b0why7gg4). If broadly better, update default max_draft 12->24 in
pld_bench/e15a_run/pld_decode and refresh the findings table.

## PLD CONFIRMED ON BOTH 8B TARGETS (adaptive, paired, effective tok/s) — meets mission goal
- Llama-3.1-8B: edit 1.36x, doc 1.87x; open-ended 0.89-0.97x. Qwen3-8B: edit 1.76x, doc 2.33x;
  open-ended 0.90-0.96x. 3B edit 2.38x. Win scales with how verbatim the model copies input.
  Per-model table in SHAREABLE_FINDINGS. e15a = KEEPER for input-grounded workloads.
- e16 prefill_step_size: REVERTED (default 2048 already optimal). e01 KV quant: REVERTED.
  e03/e14: CLOSED (mlx-lm already does them). The only reachable win is PLD.

## NEXT (in flight + planned):
- IN FLIGHT (task be6xqr6vc): longdoc realistic long-ctx RAG-quote PLD demo on Llama-3.1-8B
  (results/pld_longdoc_llama8b.json) — strongest real-world case.
1. Clean-venv re-validation of PLD (fresh uv venv + pip + run pld_bench 3B edit; confirm ~2.3x)
   — satisfies DoD "reproduced from clean build / stranger can reproduce".
2. PHASE 3 (the real remaining opportunity): assess from-source MLX build for e09 (in-loop
   dequant minimization) — the highest-value KERNEL item on this dequant-bound machine. HIGH
   RISK (build thrash on loaded 16GB, deep Metal kernel work). Do feasibility recon FIRST
   (clone size, build cmd, qmv/dequant kernel location); set abort criteria; document as future
   work if not viable. Only attempt after PLD deliverable is finalized.
3. Create results/DONE ONLY when DoD met AND re-validated AND value exhausted (NOT before
   Monday goal unless truly complete). PLD deliverable is essentially DoD-complete already.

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
