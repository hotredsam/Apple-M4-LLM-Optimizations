# NEXT_ACTIONS  (prioritized queue)

> Status 2026-06-06: reachable (flag/Python-level) optimization work is COMPLETE. See
> RESUME_STATE.md + SHAREABLE_FINDINGS.md. Only kernel-level work remains (deferred, risky).

## DONE
- [done] Phase 0: sysinfo verify, env (py3.13 venv), 4 models + refs, baselines (all 4 x 3 ctx),
  bound analysis (dequant-bound + prefill-collapse + 8B memory ceiling). results/baselines/.
- [done] Harness hardening: warmup + wired flags, paired ab_bench.py, kv_quality.py, pld_bench.py.
- [done] e01 KV quant -> REVERTED (net -13.8%). e16 prefill_step_size -> REVERTED (no-op).
  e03/e14 -> CLOSED (mlx-lm already does them).
- [done] e15a PLD = KEEPER. Implemented, adaptive, tuned (max_draft=24), all 4 models
  characterized, clean-venv re-validated, productionized (runner/pld_decode.py), written up.

## REMAINING — research-grade (the only path to a UNIVERSAL speedup); see RESUME_STATE
- [ ] e09 from-source MLX build: minimize in-loop dequant instructions in the qmv Metal kernel;
      + fused quantized-KV SDPA (mlx #3404, would also flip e01 to a win). HIGH RISK on this
      loaded 16GB machine — do ONLY with user present + machine quiesced. Documented as future work.

## OPTIONAL low-risk refinements (incremental; not blocking)
- [ ] ngram_max tuning sweep (2/3/4) on the keeper cases; more rounds for tighter CIs.
- [ ] teacher-forced KL quality gate (more rigorous than greedy match-prefix).
- [ ] PLD on more realistic long RAG prompts (bigger verbatim-copy contexts).
- [ ] Llama-3.1-8B doc at max_draft=24 (only measured at md12 = 1.87x; likely higher).

## Newly discovered ideas
- Adaptive PLD that skips non-copy regions also RAISES copy-heavy speedup (skips wasted verify
  on preambles) — confirmed. A production PLD with lower per-step overhead than this Python
  prototype would win more (the prototype's residual open-ended loss is Python overhead).
