# RESUME_STATE  (rewrite this at the end of EVERY session)

> A fresh agent reads this first (after CLAUDE.md) to continue with zero chat history.

## PHASE 6 — COMPOSITION MEASURED + e23 BIT-EXACT UPGRADE (2026-06-08, "make it better")
Sam: "make this bad boy even better." Two real outcomes:
1. **e23 UPGRADED argmax-faithful → BIT-EXACT** (the strongest new win). e23 reuse was NOT generally
   bit-exact (match_prefix vs naive full-prefill 0.46@gen160, 0.26@gen320 on Qwen3-4B). ROOT CAUSE
   (diag harness/_diag_align.py): naive full-prefill chunks [system+user] in 512s so its LAST system
   chunk spills into user tokens → different SHAPE than the cache's system-only chunk → MLX quantized
   matmul is ULP-shape-sensitive → system KV differs by ULPs → flips greedy near-ties (compounds over
   gen). FIX: prefill the shared prefix as its OWN forwards (boundary lands at prefix end) with a step
   MATCHED between the cache build and the baseline → prefix chunked into identically-shaped forwards →
   identical KV → BIT-EXACT. PROVEN: step512(unsplit)→0.27, aligned→1.000 every prompt. `aligned_step`
   is now `min(n,512)` (NOT a divisor — an earlier divisor-only version fell back to step=1 for PRIME n
   like 1499, catastrophically slow + baseline-crippling; caught in e29). Applied to cache_reuse_bench.py
   + compose_bench.py. Re-ran e23 Qwen3-4B aligned: 2.13× reuse AND worst match_prefix=1.000. Confirmed
   bit-exact on Llama-8B too. Strict quality upgrade, zero speed cost. Ledger e23align (kept, +112.6%).
2. **e27 — composition MEASURED, corrects Phase-4's theoretical "they STACK".** harness/compose_bench.py
   (3 paired conds A=full+plain, B=reuse+plain, C=reuse+dynamic-draft-spec; 16-20 diverse prompts, t
   over PROMPT-MEANS, order-permuted; 4-lens review caught+fixed a draft-cache off-by-N = cap-before-
   feed). FINDING: cache-reuse (B/A) is the robust universal BIT-EXACT win (Qwen 1.50×@160→1.26×@320,
   8B 1.50×); speculation-on-top (C/B) does NOT reliably stack — NEUTRAL on fast Qwen-4B (0.91-1.00,
   draft not repaid on fast target) and MEMORY-LIMITED on 8B (C/B=0.82× — algo works, accept 67%
   tok/fwd 2.34, but 8B+1B+TWO sys caches=5.67GB peak thrashes the 16GB box). => the two keepers serve
   DIFFERENT workloads more than they stack (reuse: long-shared-prefix/agent; draft-SD: from-scratch
   w/o big cached prefix). Ledger e27 (kept, +50.2%). DROPPED e28 multi-turn (standard practice, not novel).
MACHINE NOTE: this session hit heavy transient memory pressure (16GB: down to ~50MB free, ~5GB
compressor under external Chrome/Docker/VM load) — 8B stalled, so benchmarking pivoted to light
Qwen3-4B+0.6B for clean numbers; PAIRED ratios survive thrash, 8B taken opportunistically. New harnesses:
compose_bench.py, multiturn_bench.py, _diag_reuse.py, _diag_align.py. results/e27_compose_*.json, e23_qwen4b_aligned.json.
3. **e29 — reuse × PLD: the composition that DOES stack on 16GB (zero extra memory)** [KEPT]. PLD needs
   no draft model / no 2nd cache (n-gram lookup over the cached prefix is free), so it composes with
   cache-reuse where draft-SD (e27) couldn't. RAG/doc-QA (long doc cached once + query that quotes it).
   harness/reuse_pld_bench.py. Meta-Llama-3.1-8B: B/A=1.78× (bit-exact) × C/B=2.35× (PLD, t=3.7, accept
   33%, tok/fwd 6.35) = C/A=**4.19× composed, peak 5.02GB NO thrash** (vs e27 reuse×draftSD 5.67GB
   thrash C/B=0.82). Qwen3-4B weaker C/B=1.14× (copy-gated, paraphrases). => for copy-heavy/RAG, stack
   the MEMORY-FREE decode lever (PLD) with cache-reuse, not the memory-competing one (draft-SD). Ledger
   e29 (kept, +319.6%). Caught+fixed the aligned_step prime-len step=1 artifact here.

## HOURLY RESEARCH LOOP (Sam /loop, 2026-06-08 → 2026-06-15, 7 days)
Each hour: review previous benchmark → 5-10 new hypotheses → log to state/HYPOTHESES_LOG.md → choose best
→ run ONE paired benchmark (background, light Qwen default, 8B only in a free window) → keep/revert by
discipline → commit → reschedule +3600s. Stops after 2026-06-15. Driven by ScheduleWakeup; the loop
supersedes results/DONE. Iteration 1 logged: H1 = PLD ngram_min=2 (improve copy-efficiency on reused
cache). A fresh agent: read state/HYPOTHESES_LOG.md for the loop's running log + next action.

MACHINE NOTE: this session hit heavy transient memory pressure (16GB: down to ~50MB free, ~5GB
compressor under external Chrome/Docker/VM load) — 8B stalled, so benchmarking pivoted to light
Qwen3-4B+0.6B for clean numbers; PAIRED ratios survive thrash, 8B taken opportunistically. New harnesses:
compose_bench.py, multiturn_bench.py, reuse_pld_bench.py, _diag_reuse.py, _diag_align.py.
results/e27_compose_*.json, e29_reuse_pld_*.json, e23_qwen4b_aligned.json. Also: graphify knowledge graph
built at graphify-out/ (331 nodes, 31 communities) — `graphify query "..."` for codebase Q&A.
=> Phase 6 banked (e23 bit-exact, e27 + e29 composition); hourly loop now running.

## PHASE 5 — KERNEL FRONTIER (Sam-authorized 2026-06-07) — PURSUED & TAPPED OUT
Scoped via workflow wggjh1frj. mx.fast.metal_kernel = JIT custom kernels, no rebuild (a 4-bit qmv IS
buildable). Target was the #3553 small-M qmv cliff (the speculative-verify shape). RESULT (e26):
the cliff is a MEASUREMENT ARTIFACT — rigorous best-of-5/200-iter/20-warmup shows qmv FLAT for M=1..4
(1.0-1.27x M1) on both MLP shapes; per-row cost DROPS with M (MLX already amortizes small-M dequant).
M=1 qmv dequant-optimal; from-scratch JIT qmv 1.56x slower (ties only by copying MLX verbatim); MLX
already fuses qmv/norm/rope+async_eval. => KERNEL FRONTIER TAPPED OUT (decode SPEED). Did NOT build a
kernel to fix a non-existent cliff. from-source build NO-GO (mem). Skeptic discipline paid off: ~10min
re-measure killed the premise, saved ~1 day. Proven frontier = pass-reduction (PLD/draft-SD/cache-reuse).
=> results/DONE re-written (kernel frontier, the last open direction, now closed with evidence).

## PHASE 4 — NOVEL EXPLORATION (NEW mission, started 2026-06-06; DONE bar reset; see autoresume/session_prompt.md)
Higher bar: NOVEL wins only; hard fences on settled dead-ends. Progress this run:
- e23 prompt-cache REUSE (Phase 4b own-hyp): KEPT — STRONGEST. ~2.5x per-request effective on the
  long-system-prompt+short-turn workload (Llama 3.80->9.66 bit-exact; Qwen3 3.97->9.90 argmax-faithful).
  Attacks PREFILL => STACKS with PLD/draft-SD. harness/cache_reuse_bench.py. (Fixed off-by-one trim.)
- e21 batch>1 throughput: KEPT (CAPABILITY) — ~1.9x total tok/s at B=4 on both 8B (saturates B4,
  compute-bound); best-of-4 ~2x not 4x (quality lever in 16GB). harness/batch_bench.py.
- e20 dynamic confidence-gated draft length: KEPT — beats fixed num_draft (essay 1.16->1.33x,
  code 1.11->1.19x; even beats native fixed draft-SD 1.29x). conf_thresh~0.7, max~8. Improves
  draft-SD. Needs custom loop (harness/hybrid_bench.py --ngram-min 99 --num-draft 8 --conf-thresh 0.7).
- e17 single-pass gated hybrid (PLD+draft): REVERTED — argmax-faithful but dominated by routing.
- e18 quant-format (mxfp4/nvfp4): REVERTED — affine int4 fastest+best; float formats slower. Closed.
- e19 heterogeneous CPU draft: CLOSED — 1B on CPU is 11.3x slower than GPU (192 vs 17 ms/tok);
  draft on critical path => loses; even pipelined, CPU draft >> GPU verify. M4 CPU too slow.
- e22 cross-products: ASSESSED, not pursued — batched-speculative = ragged/high-effort/risky;
  dynamic-draft×PLD hybrid expected < routing (e17 was reverted). Routing + batch is the composition.
DIRECTIONS 1-6 ALL COVERED. Result: 2 NEW keepers (e20 dynamic draft, e21 batch capability) +
4 negatives/closed (e17,e18,e19,e22). DONE bar (a) MET. New harnesses: harness/batch_bench.py,
harness/hybrid_bench.py (dual-cache, conf_thresh, ngram gate; argmax-faithful).
PHASE 4 RESULT: 3 NEW keepers (e23 prompt-cache reuse ~2.5x; e20 dynamic draft length; e21 batch
capability) + negatives (e17,e18,e19) + assessed-not-pursued (e22, e24 multi-candidate, e25). The
reachable flag/Python-level NOVEL space is now substantially EXPLORED. Remaining frontier is
KERNEL/TRAINING-level (out of cheap+certain scope): e24 batched-multi-candidate (needs a cheap
batched-cache-collapse primitive; batch is ~half-price/candidate so payoff<risk), tree/Medusa/EAGLE
heads (training + tree-attn mlx-lm lacks), quant-activations + fused-KV (Metal kernel). DONE bar (a)
met (3 keepers) AND reachable space ~exhausted (b) => results/DONE written. To push the kernel
frontier, rm results/DONE + (optionally) authorize a from-source MLX build, as before.

## Run status
- Phase: WRITEUP / reachable-work COMPLETE (phases: setup→baseline→bound→banking→research→writeup)
- Last updated: 2026-06-06 (session 1).
- Machine verified base M4 (Mac16,10), 16GB, 10-core GPU, macOS 26.3, Metal 4. results/sysinfo.json.
- Env: `.venv` built with **python3.13** (system python3 is 3.14 = NO mlx wheels). Always
  `source .venv/bin/activate`. mlx 0.31.2 / mlx-lm 0.31.3. uv available.
- Git repo initialized (all changes reversible; ~30 commits).

## RESULT: TWO keepers covering both workload regimes (PLD copy-heavy + draft-SD open-ended)
**e15-draft draft-model SD** (Llama-3.2-1B drafting Llama-3.1-8B, mlx-lm native draft_model,
num_draft 1-2): ESSAY 1.29x (nd2,t=22), CHAT 1.19x (nd1,t=3.7) — lossless, on OPEN-ENDED
generation where PLD is neutral. Optimum num_draft is LOW (1-2; higher costs more than it buys
on this dequant-bound machine). +0.66GB for the draft. Falsifies catalog's ~1.0x (was a
bandwidth-bound assumption). Harness: harness/sd_bench.py (default nd=2). Ledger: e15draft_*.
=> PLD (copy-heavy) + draft-SD (open-ended) now give a lossless speedup across BOTH regimes.

## (PLD keeper detail below)
## RESULT: PLD keeper, mission target met for input-grounded workloads
**e15a PLD (Prompt-Lookup Decoding)** — custom-built (mlx-lm has no native PLD). CANONICAL config
= adaptive=1, max_draft=24, ngram_max=3 (the tool defaults). Argmax-faithful (distribution-
lossless; not bit-exact vs sequential greedy due to batched-verify FP). Effective-tok/s, 6 paired
rounds, ledger-backed + results/e15a_*.json (ONE consistent set after the 2026-06-06 audit
reconciliation):
  | model | edit | doc | longdoc | code | essay |
  | Qwen3-4B | 1.38 | 1.94 | 1.12 | 0.84 | 0.99 |
  | Llama-3.1-8B | 1.45 | 2.02 | 1.27 | 0.93 | 0.91 |
  | Qwen3-8B | 1.90 | 2.94 | 1.09 | 0.92 | 0.97 |
  | Llama-3.2-3B | ~2.3-2.9 edit-only smoke (no full sweep) |
Keepers = edit/doc/longdoc on all swept models (speedup>=1.05, t>2.5); code/essay reverted
(near-neutral, the open-ended floor). Both 8B targets meet/exceed 1.3-1.8x on edit/doc.
Clean-venv re-validated (fresh install reproduces). Deliverable: state/SHAREABLE_FINDINGS.md,
README.md (Results), results/best_stack.json, tool runner/pld_decode.py, impl harness/pld_bench.py.
AUDIT (2026-06-06) fixed: pstdev->stdev SEM bug; kv_quality fail-loud; 'lossless'->'argmax-faithful';
ledger note wording; md12/md24+adaptive-label inconsistency (via the canonical re-run). PLD core
verified correct by a code-review agent.

## Negatives / closed (do NOT redo — see SHAREABLE_FINDINGS + DECISIONS_LOG)
- e01 KV quant: REVERTED (effective -13.8%, peak mem +0.82GB; non-fused quant tax).
- e16 prefill_step_size: REVERTED (default 2048 already optimal).
- e03 / e14: CLOSED (mlx-lm already does async_eval + wires model to 11.8GB).
- Forced wired memory: hurts stability here.

## Bound analysis (results/baselines/ANALYSIS.md)
Dequant/compute-bound at Q4 (~45-55% of ~100GB/s ceiling); long-ctx effective is
prefill-dominated; 8B@8192 is memory-blocked under load (OOM/thrash). These explain why
flag-level byte-cutting wins don't exist here and PLD (cuts forward passes) does.

## In flight
- (none) — all background experiments complete.

## THE REMAINING OPPORTUNITY (kernel work; sharpened by a 2026-06 source/issue recon)
Path to a UNIVERSAL (workload-independent) win = fused quantized-KV SDPA, which removes the exact
tax that made e01/KV-quant lose here. NOT in mainline MLX (issue #3404 open) but EXISTING
community kernels do it: **mlx-qsdpa** (1.7x vs two-call path), **turboquant-mlx** (4.6x KV
compression ~98% FP16 speed), TheTom's MLX fork. => actionable next step = EVALUATE those (not
hand-write a kernel). e09 (qmv dequant-min) is DEPRIORITIZED: recon shows MLX's qmv_fast/qdot is
already dequant-optimal (in-place nibble masks + input pre-scaling, scale-per-group, simd_sum),
so low headroom. Needs a from-source MLX build / community fork install — NOT attempted
autonomously (heavy build would peg this loaded 16GB box + disturb Sam's Ollama/Honcho). Do with
Sam present + machine quiesced. Full sourced detail in SHAREABLE_FINDINGS "Future work".

## Lower-value refinements still possible (optional, low-risk)
- ngram_max tuning (2/3/4); more rounds for tighter CIs; PLD on more realistic long RAG prompts.
- A teacher-forced KL quality gate (more rigorous than greedy match-prefix) for KV/PLD.

## Measurement notes (critical for trusting deltas)
Machine is loaded (Ollama 3.6GB, Hermes, Docker/VM; swap maxed) → absolute tok/s drifts 5-25%.
Use PAIRED interleaved A/B (harness/ab_bench.py) or pld_bench's interleaved rounds; never trust
single-shot deltas. Quieting background apps would tighten the floor (NOT done — user's services).

## results/DONE: NOT created. Reason: mission's UNIVERSAL speedup needs the kernel work above;
PLD is a strong but workload-conditional win. Also the active /goal is "don't stop until Mon
Jun 9 08:00 AKT", so the loop continues. Create DONE only if the kernel work lands a universal
win AND it's re-validated, or per explicit user direction.
