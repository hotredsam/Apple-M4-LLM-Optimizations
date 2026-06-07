# NEXT_ACTIONS  (prioritized queue)

## Phase 4 — NOVEL exploration (NEW multi-day mission, 2026-06-06; bar reset, DONE cleared)
Prior run shipped PLD + draft-SD and proved the obvious space is mined out. New bar: NOVEL wins
(faster effective tok/s, or more quality/capability in 16 GB). Decode is DEQUANT/COMPUTE-bound →
favor pass-cutting / compute-cutting / idle-hardware levers, NOT byte-cutting. Fences (DO NOT
redo unless materially different + cite log): KV-quant, prefill_step_size, sync-kill, resident
weights, qmv dequant-min, fused-KV-SDPA-for-speed. Discipline unchanged (effective tok/s, paired
A/B, keep≥1.05 & t>2.5, argmax-faithful, 16GB, py3.13 venv, log everything). New ids e17+.
- [in-progress] e17 CONFIDENCE-GATED single-pass hybrid (dir #1): harness/hybrid_bench.py is built
  + argmax-faithful but naive n-gram-first loses on generative (0.62x essay: spurious short
  matches + draft-cache switch churn). GATE = require n-gram match length >= G (raise ngram_min)
  so it only fires on confident/long matches; on generative it falls through to the draft model
  (few switches → low churn). Sweep G in {1,2,3} on edit+essay+code; WIN = beats per-request
  routing on BOTH regimes. Most likely real win.
- [ ] e18 quant-FORMAT / group-size sweep (dir #2): affine-4bit vs MXFP4/NVFP4, group 32/64/128 —
  cheaper-to-dequant format → higher effective tok/s at acceptable argmax-faithfulness? (targets
  the compute-bound limiter directly). Needs the format-converted model weights (mlx_lm.convert).
- [ ] e19 heterogeneous SD (dir #3): draft on CPU/E-cores (or ANE) off the GPU bus. High novelty/risk.
- [ ] e20 dynamic draft length (dir #4): entropy/confidence-gate num_draft per step.
- [ ] e21 batch>1 / parallel-sampling headroom (dir #5): compute-bound => small batch may be ~free.
  Log as CAPABILITY finding (throughput/best-of-n), NOT a batch=1 latency regression.
- [done] e22 cross-products (dir #6): ASSESSED — batched-spec ragged/high-effort; dynamic-draft×PLD
  hybrid < routing (e17 reverted). Routing + batch is the composition. Not pursued.

### Phase 4 RESULTS (dirs 1-6 complete): KEPT e20 (dynamic draft length, improves draft-SD),
### e21 (batch>1 throughput capability). REVERTED/CLOSED e17 (hybrid), e18 (quant format),
### e19 (CPU draft). See DECISIONS_LOG + SHAREABLE_FINDINGS. DONE bar (a) met; continuing on
### own-hypotheses (mission: novelty is the point).

## Phase 4b — own hypotheses (NEW, not in the original 6)
- [ ] e23 PROMPT-CACHE REUSE across requests (shared-prefix prefill caching). mlx-lm has
  make_prompt_cache + save/load (models/cache.py, cache_prompt.py). Prefill a long SHARED prefix
  (system prompt) ONCE, reuse the KV cache for many short requests → eliminates re-prefill of the
  shared prefix → big EFFECTIVE tok/s win on the common long-system-prompt + short-turn workload.
  Reachable, honest (measure on a realistic shared-prefix workload). HIGH value, next up.
- [ ] e24 multi-candidate / tree draft (sample top-k drafts, verify via batch e21) — combines batch
  + speculation; needs tree-ish verify (mlx-lm lacks tree-attn) — scope carefully, likely hard.
- [ ] e25 quantized-activations or KV-offload-for-capacity — closer to fences/kernel; assess first.

## (Prior run — COMPLETE) reachable flag/Python work
> reachable (flag/Python-level) optimization work was completed in the prior run. See
> RESUME_STATE.md + SHAREABLE_FINDINGS.md. Kept: PLD, draft-SD. Kernel-level work deferred.

## DONE
- [done] Phase 0: sysinfo verify, env (py3.13 venv), 4 models + refs, baselines (all 4 x 3 ctx),
  bound analysis (dequant-bound + prefill-collapse + 8B memory ceiling). results/baselines/.
- [done] Harness hardening: warmup + wired flags, paired ab_bench.py, kv_quality.py, pld_bench.py.
- [done] e01 KV quant -> REVERTED (net -13.8%). e16 prefill_step_size -> REVERTED (no-op).
  e03/e14 -> CLOSED (mlx-lm already does them).
- [done] e15a PLD = KEEPER. Implemented, adaptive, tuned (max_draft=24), all 4 models
  characterized, clean-venv re-validated, productionized (runner/pld_decode.py), written up.

## REMAINING — kernel-level (path to a UNIVERSAL speedup); needs source/fork build, see RESUME_STATE
- [ ] EVALUATE existing fused quantized-KV SDPA kernels (mlx-qsdpa / turboquant-mlx / TheTom's
      fork) — would flip e01/KV-quant from -14% to a WIN and remove the memory spike (unblocking
      8B@8192). Highest-ROI kernel item. Gate with ab_bench.py + kv_quality.py. Needs a from-source
      MLX / fork install — do ONLY with Sam present + machine quiesced (heavy build).
- [ ] e09 (qmv dequant-min): DEPRIORITIZED — recon shows MLX's qmv kernel is already
      dequant-optimal (low headroom). Don't start here.

## OPTIONAL low-risk refinements (incremental; not blocking)
- [ ] ngram_max tuning sweep (2/3/4) on the keeper cases; more rounds for tighter CIs.
- [ ] teacher-forced KL quality gate (more rigorous than greedy match-prefix).
- [ ] PLD on more realistic long RAG prompts (bigger verbatim-copy contexts).
- [ ] Llama-3.1-8B doc at max_draft=24 (only measured at md12 = 1.87x; likely higher).

## Newly discovered ideas
- Adaptive PLD that skips non-copy regions also RAISES copy-heavy speedup (skips wasted verify
  on preambles) — confirmed. A production PLD with lower per-step overhead than this Python
  prototype would win more (the prototype's residual open-ended loss is Python overhead).
