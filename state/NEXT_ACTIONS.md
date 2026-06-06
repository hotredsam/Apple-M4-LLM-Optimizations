# NEXT_ACTIONS  (prioritized queue — keep ordered, append as you learn)

> Re-ordered 2026-06-06 after mlx-lm 0.31.3 API recon (docs/09) + noise calibration
> (DECISIONS_LOG M00). Principle: REACHABLE-at-flag-level + clears-the-noise-floor first;
> kernel-build items deferred. "cheap+certain before risky."

## REALITY GATES discovered this session (read before planning)
- Noise floor ≈ 5% with 8 paired runs (sem ~2%/8 pairs); effective-tok/s noise dominated by
  prefill/TTFT + co-resident contention (Ollama 3.6GB, Hermes, Docker/VM; swap maxed). Use
  paired ab_bench.py; for sub-5% effects use MORE pairs (12-20) or quiet background apps.
- Pip MLX wheel = NO kernel edits. Kernel items (e02 kernel,e05,e06,e07,e09,e10,e11,e12,e13,
  fused dequant+SDPA) need a from-source MLX build — DEFERRED (high risk on loaded 16GB box).
- CLOSED (framework already optimal — do NOT redo): e14 (model wired to 11.8GB during every
  gen) and e03 (decode loop already uses mx.async_eval, no per-layer barriers). See docs/09.

## Phase 0 — harness & baseline
1. [done] sysinfo verify machine (base M4 Mac16,10 confirmed)
2. [done] setup env + download 4 models (+3B/4B bf16 refs)
3. [in-progress] baseline all 4 models @ 4-bit, ctx 256/2048/8192 (results/baselines/, runner/
   run_baselines.sh running in background; CSV at results/baselines/SUMMARY.csv)
4. [ ] bound analysis: effective-bw vs ~100GB/s (already ~45% => dequant/compute-bound signal);
       confirm with ONE Metal System Trace (xctrace 16.0 present) reading ALU/FP16 vs
       Memory-Bandwidth vs Shader-Launch limiters on a decode run.

## Phase 1 — bank reachable, floor-clearing wins (flag/Python level)
5. [ ] e01 symmetric KV quant q8 (then gated q4) — paired ab_bench at ctx 8192 (rag/essay),
       gate with kv_quality.py. Biggest at long ctx. PRIMARY first experiment.
6. [ ] e16 prefill_step_size sweep (256/512/1024/2048/4096) at ctx 8192 — long-ctx TTFT/eff lever.
7. [ ] e17 mx.compile the per-step model forward (shapeless) — fusion (targets e02). Fragile;
       verify numerics KL~0; expect small/negative.
8. [ ] e15-draft speculative decode: Llama-3.2-3B-4bit drafts Meta-Llama-3.1-8B-4bit (shared
       tokenizer); sweep num_draft_tokens; headline EFFECTIVE per workload (chat/code/rag).
       Catalog predicts ~1.0x here — verify, keep only if >floor.

## Phase 2 — high-value custom (Python, higher effort)
9. [ ] e15a PLD / n-gram self-speculation (NO native support — implement custom verify loop on
       the loaded model). Highest ROI on code/RAG/summarization (input-grounded). Lossless.
10. [ ] kv_group_size {32,64,128} x quantized_kv_start tuning once e01 q-level chosen.

## Phase 3 — research-grade (only if Phase 1-2 banked AND time remains)
11. [ ] from-source MLX build to unlock kernel items (e09 dequant-min is the big one IF trace
        confirms dequant-bound; e06 threadgroup; e12 vectorized loads). Document build + risk.
12. [ ] e15b DFlash block-diffusion drafting on 3B/4B (memory-permitting).
13. [ ] full clean-build re-validation of the kept stack + finalize SHAREABLE_FINDINGS.

## Newly discovered ideas
- prefill_step_size as its own lever (e16). mx.compile forward (e17). Both flag-level.
- Consider downloading a tiny same-tokenizer draft (Llama-3.2-1B) for better SD economics if
  3B-drafts-8B underperforms (network permitting).
