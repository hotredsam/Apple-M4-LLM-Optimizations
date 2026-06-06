# 05 — Experiment Protocol (keep / revert + decision tree)

Every experiment is one falsifiable hypothesis with an expected magnitude and a decision
rule fixed BEFORE you run it. The ledger (`runner/ledger.py`) is the source of truth.

## The loop
1. **Pick** the next item from `state/NEXT_ACTIONS.md` (seeded from `runner/catalog.yaml`),
   respecting the bound analysis (docs/04) and "cheap+certain before risky."
2. **Hypothesis:** one line — "I expect <change> to improve <metric> by ~X% because <reason>,
   and it targets the <bandwidth/dequant/dispatch/occupancy> bound."
3. **Implement the smallest version.** One variable at a time. Keep the diff reversible
   (git branch or a saved patch).
4. **Benchmark vs the current best stack** (not vs raw baseline): `harness/bench.py`, ≥3 runs,
   cooldowns, headless. Capture a trace if the result is surprising.
5. **Quality gate:** `harness/quality.py`. Lossless track requires KL ≈ 0; fast track allows
   KL < 1%. Fail ⇒ revert.
6. **Decision rule** (default): KEEP iff effective tok/s improves the current best stack by a
   margin greater than the measured run-to-run spread AND the quality gate passes AND peak
   memory stays within budget. Otherwise REVERT.
7. **Log to ledger** (kept or reverted) with config, all metrics, predicted vs actual delta,
   and the limiter before/after.
8. **If kept, re-measure the FULL stack** (wins are correlated). Update the best-stack config.
9. **Update state files** and, for keepers, write the shareable writeup.

## Branching decision rules ("if the experiment produces X, do Y")
- **Baseline variance > 2%** → fix the harness (fans/headless/cooldown/seed) before any
  experiment. Do not optimize against a noisy baseline.
- **Limiter = bandwidth-bound** → run e01, e07, e12, e14; defer e09 (dequant) as it won't help.
- **Limiter = dequant/compute-bound** → run e09, e02, e03, e05, e11; defer pure-bandwidth e07.
- **Limiter = dispatch-bound** → run e03, e02 first; everything else after.
- **e01 at 8-bit passes gate** → keep; then try 4-bit KV: if KL < 1% keep, if 1–5% keep only
  for a "long-context" profile, if > 5% revert to 8-bit.
- **A custom kernel can't beat MLX's `mx.compile`/qmv baseline by > 10%** → drop the hand
  kernel; hand that shape to autotuning (threadgroup/tile sweep) instead.
- **Speculative (e15): PLD acceptance high on code/RAG** → keep PLD for those workloads. If
  draft-model SD ≤ 1.05× single-stream → drop it (bus contention). If DFlash acceptance is
  good but 8B+draft OOMs → run DFlash only on the 3B/4B targets and document the memory limit.
- **Any kernel candidate fails correctness** → never record its speedup; discard.
- **A win doesn't reproduce on re-measure of the full stack** → it was an artifact or it
  interacts negatively; revert and log the interaction.

## Stacking discipline
Maintain a single composed **best-stack** config (e.g., `results/best_stack.json`). After
each keeper, re-run the full benchmark with the whole stack enabled. Periodically (every few
keepers) re-validate the entire stack from a clean build to catch silent interactions. The
aggregate number reported in findings is always the freshly-measured full stack, never the
product of individual deltas.

## Budgeting the 2 days (guideline, adapt to findings)
- **Hours 0–2:** harness + sysinfo + baselines + bound analysis.
- **Day 1:** bank cheap+certain wins (e01, e02, e05, e06, e08, e11, e12, e14) and PLD (e15a).
- **Day 1→2:** mid/high-risk, limiter-directed (e03, e07, e09, e13).
- **Day 2:** research-grade (e10, custom fused dequant+SDPA, DFlash on small models), then a
  full clean-build re-validation and the findings writeup.
