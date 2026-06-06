# RESUME_STATE  (rewrite this at the end of EVERY session)

> A fresh agent reads this first (after CLAUDE.md) to continue with zero chat history.

## Run status
- Phase: WRITEUP / reachable-work COMPLETE (phases: setup→baseline→bound→banking→research→writeup)
- Last updated: 2026-06-06 (session 1).
- Machine verified base M4 (Mac16,10), 16GB, 10-core GPU, macOS 26.3, Metal 4. results/sysinfo.json.
- Env: `.venv` built with **python3.13** (system python3 is 3.14 = NO mlx wheels). Always
  `source .venv/bin/activate`. mlx 0.31.2 / mlx-lm 0.31.3. uv available.
- Git repo initialized (all changes reversible; ~30 commits).

## RESULT: one keeper (PLD), mission target met for input-grounded workloads
**e15a PLD (Prompt-Lookup Decoding)** — custom-built (mlx-lm has no native PLD), adaptive,
**max_draft=24** (tuned). Argmax-faithful (distribution-lossless; not bit-exact vs sequential
greedy due to batched-verify FP). Effective-tok/s speedup on input-grounded workloads:
  3B edit 2.3-2.9x | Qwen3-4B edit 1.51x / doc 1.84x | Llama-3.1-8B edit 1.46x / doc ~1.9x /
  longdoc 1.34x (bit-exact) | Qwen3-8B edit 2.09x / doc 2.94x. Open-ended ~0.89-0.97x (adaptive).
All 4 target models characterized. Clean-venv re-validated (3B edit 2.9x from fresh install).
Deliverable: state/SHAREABLE_FINDINGS.md, README.md (Results), results/best_stack.json, and the
usable tool runner/pld_decode.py. Implementation: harness/pld_bench.py (pld_generate/pld_lookup).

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

## THE ONLY REMAINING OPPORTUNITY (intentionally not attempted autonomously)
From-source MLX build for **e09 (in-loop dequant minimization)** + fused quantized-KV SDPA
(mlx #3404) = the path to a UNIVERSAL (workload-independent) decode speedup on this
dequant-bound machine. NOT attempted because the C++/Metal build would peg this loaded,
swap-saturated 16GB machine for ~1h and interfere with the user's other services (Ollama hosts
their Honcho); each kernel iteration is a full rebuild; and the ~5% noise floor needs a quiet
machine to resolve a kernel-level gain. Recommended: do it only with the user present + machine
quiesced. Documented in SHAREABLE_FINDINGS "Future work".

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
