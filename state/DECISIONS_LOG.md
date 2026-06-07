# DECISIONS_LOG  (append-only; one entry per experiment, kept or reverted)

> Mirrors the ledger but in prose, for fast human/agent skim. Newest at top.
> Format:
> ## [YYYY-MM-DD HH:MM] eNN <title> — KEPT|REVERTED (+X.X% effective, KL=…)
> Hypothesis: …
> What changed: …
> Result: effective tok/s baseline→new (median of R runs, spread …); decode-only …; peak mem …
> Limiter before→after: …
> Decision & why: …
> Repro: <commands / patch ref>

## [2026-06-06 ~23:00] e17 confidence-gated single-pass HYBRID speculator — REVERTED (Phase 4, dir#1)
Hypothesis: a single decode that uses n-gram drafts (PLD) when a CONFIDENT/long match exists else
a draft-model proposal would beat per-request routing on BOTH regimes. Built harness/hybrid_bench.py
(dual-KV-cache, lazy draft-cache catch-up; ARGMAX-FAITHFUL — losslessness check passes). Gate =
require n-gram match length >= G (raise ngram_min); higher G drops spurious short matches on
generative text (→ fewer n-gram/model switches → less catch-up churn).
3B sweep confirmed the GATE WORKS: essay 0.73→0.90→0.96x as G=1→2→3 (all lossless); edit ~4.5-4.9x
(n-gram dominates). But 3B is a bad draft-SD target (small fast target) so generative can't beat
draft-SD there. 8B sweep (the decision case): essay g3 1.31x (t=6.5 — only TIES draft-SD 1.29x);
edit g2 median 1.25x BUT paired t=-0.1 (WORSE than routing-to-PLD 1.45x — the Python per-step
overhead + draft-cache catch-up on n-gram misses eats PLD's edge); code noisy (g2 1.13x t=1.6,
g3 contradictory). High run-to-run variance (median vs paired-delta disagree) from variable
n-gram/model switching. DECISION: REVERT — dominated by per-request routing (worse on copy-heavy,
only ties on essay, noisy on code). Keep-rule (≥1.05 & t>2.5 on BOTH regimes) not met. Mechanism:
unifying in one Python pass costs more (overhead + switching) than the routing decision saves; a
native C++ hybrid might differ but that's a kernel/library effort. Routing (copy-heavy→PLD,
generative→draft-SD) remains the recommendation. Lossless construction validated; not a keeper.
Repro: harness/hybrid_bench.py --ngram-min G ... (results/tmp/e17_8b_*.json).

## [2026-06-06 ~12:30] e15-draft draft-model speculative decoding — KEPT (open-ended complement to PLD)
Hypothesis: a small draft model could speed up OPEN-ENDED generation (chat/essay) where PLD is
neutral (nothing to copy). Catalog predicted ~1.0x (bandwidth-bound assumption). Tested on this
(dequant-bound) machine with mlx-lm native speculative decoding: Llama-3.2-1B-4bit (0.66GB)
drafting Meta-Llama-3.1-8B-4bit (shared tokenizer), paired vs plain, harness/sd_bench.py.
Result (effective tok/s): ESSAY 1.29x (nd=2, +30.5%, t=22, accept_frac 60%); CHAT 1.19x (nd=1,
+14.9%, t=3.7). num_draft sweep showed the optimum is LOW: essay nd1/2/4/6/8 =
1.16/1.29/1.10/0.95/0.81x; chat nd1/2/4 = 1.19/1.05/0.78x — higher nd raises accept FRACTION but
costs more (draft forwards + larger verify) than it buys on a dequant-bound GPU. Lossless
(argmax-faithful, same accept rule as PLD). Peak 5.0GB (8B+1B fits at short/med ctx; +0.66GB
worsens the long-ctx ceiling). DECISION: KEEP as the open-ended complement to PLD. This
FALSIFIES the catalog's ~1.0x draft-SD prediction for THIS machine (it assumed bandwidth-bound;
dequant-bound flips it — amortizing the expensive 8B verify over a cheap 1B draft's accepts pays).
=> PLD (copy-heavy 1.45-2.94x) + draft-SD (open-ended 1.05-1.29x) cover BOTH regimes losslessly.
Limits: modest + workload-sensitive (tracks draft<->target agreement). Repro:
sd_bench.py --target <8B> --draft mlx-community/Llama-3.2-1B-Instruct-4bit --workload essay --num-draft 2.

## [2026-06-06 ~10:00] AUDIT + CANONICAL RECONCILIATION — METHODOLOGY (deliverable cleanup)
A multi-agent adversarial audit of the deliverable (consistency / PLD-claim verify / missed-
opportunity / code-review) found the PLD CORE correct and the conclusion sound, but flagged real
issues: (1) statistics bug — pstdev (population) used for SEM, inflating paired t-stats ~5-10%
=> FIXED to statistics.stdev (sample) in ab_bench/pld_bench/e15a_run; (2) a consistency defect —
the "tuned max_draft=24" headline numbers came from pld_bench (whose --adaptive defaults to 0),
so they were NON-adaptive yet labeled "adaptive PLD", while the ledger/best_stack/writeup still
held the older adaptive-md12 numbers (two mismatched sets); (3) overclaim — README said flatly
"lossless" (only argmax-faithful holds); (4) kv_quality could silently fall back to non-greedy
sampling => FIXED fail-loud; (5) self-contradictory ledger note "bit-exact match_prefix 0.07" =>
reworded. The opportunity-hunter confirmed the reachable surface is genuinely ~exhausted (its
"worth-trying" items — async-verify/incremental-ngram, M=3 draft-width snap — are marginal: the
verify sync is inherent to the accept step; the n-gram scan is cheap vs the forward).
RESOLUTION: re-ran ONE canonical config (adaptive=1, max_draft=24, ngram_max=3 — the tool
defaults) across Qwen3-4B / Llama-3.1-8B / Qwen3-8B, 6 paired rounds, cleared+relogged the ledger,
and reconciled SHAREABLE_FINDINGS + README + best_stack.json + RESUME_STATE to that single source
of truth. Canonical results: Llama-3.1-8B edit 1.45x/doc 2.02x/longdoc 1.27x; Qwen3-8B edit
1.90x/doc 2.94x/longdoc 1.09x; Qwen3-4B edit 1.38x/doc 1.94x/longdoc 1.12x; open-ended 0.84-0.99x.
Conclusion unchanged (PLD is the one real win; both 8B meet 1.3-1.8x on copy-heavy) but now
internally consistent and correctly labeled. Also verified (zero-risk recon) the kernel frontier:
fused-KV-SDPA community kernels (mlx-qsdpa/turboquant) are MEMORY tools, ~0.5-0.78x FP16 on GQA =>
no universal speed win there either; MLX qmv is already dequant-optimal. Net: no universal decode
speed win at flag OR kernel level — triply confirmed.

## [2026-06-06 ~03:50] e15a PLD on Qwen3-8B-4bit (adaptive) — KEPT (confirms 2nd 8B target)
Adaptive PLD, 6 paired rounds, gen 224. Results: edit 1.76x (accept 60%), doc 2.33x (accept
75%) — both EXCEED the mission target; rag 0.90x, code 0.92x, essay 0.96x (open-ended,
near-neutral). Qwen3-8B copies input MORE literally than Llama-3.1-8B (doc accept 75% vs 49%),
so PLD wins are larger. Confirms PLD generalizes across both mission 8B targets. lossless flag
varies by input (FP batched-verify path divergence) but all argmax-faithful (quality-neutral).
KEEP for input-grounded workloads. Repro: e15a_run.py --model mlx-community/Qwen3-8B-4bit
  --workloads edit,doc,rag,code,essay --adaptive 1.

## [2026-06-06 ~03:50] e15a PLD on Llama-3.1-8B-4bit (adaptive) — KEPT
edit 1.36x (bit-exact lossless), doc 1.87x (argmax-faithful); open-ended 0.89-0.97x. See
SHAREABLE_FINDINGS for the full mechanism + per-model table.

## [2026-06-06 ~03:30] e16 prefill_step_size sweep (Qwen3-4B ctx8192) — REVERTED (no win)
Hypothesis: prefill dominates long-ctx effective (Finding 2); tuning the prompt chunk size
might speed prefill. Predicted +5%.
What changed: swept prefill_step_size {512,1024,2048,4096,8192} (interleaved 4 rounds, lossless
by construction). Result: default 2048 is already optimal — 512=-3.2%, 1024=-1.6%, 4096=-0.2%,
8192=-2.0% effective (all within the ~3% noise). TTFT essentially flat (25.6-27.5s).
Decision: REVERT. Prefill is compute-bound (large matmuls); chunk size changes neither the
total FLOPs nor (much) the dispatch/memory profile here, so there's no lever. The long-ctx
prefill bottleneck needs a faster attention/prefill KERNEL (from-source MLX), not a flag.
Repro: python runner/experiments/e16_prefill_sweep.py --model mlx-community/Qwen3-4B-4bit
  --context 8192. Output results/e16_*.json.

## [2026-06-06 ~02:00] e01 Symmetric KV quant (q8) @ Qwen3-4B ctx8192 — REVERTED (effective -13.8%)
Hypothesis: q8 KV cuts KV bytes/token => +5-15% at long ctx (catalog). Predicted +10%.
What changed: stream_generate kv_bits=8, kv_group_size=64, quantized_kv_start=0 (paired vs
full-precision KV). 6 interleaved pairs, ctx 8192, rag, gen 256. (8B@8192 intended but it
THRASHED/OOM'd under load — ran on the memory-safe 4B instead.)
Result (paired, t-stats are decisive on this loaded machine):
  - EFFECTIVE: 5.86 -> 5.05 tok/s = -13.8% (t=-30.3, win 0/6) — rock-solid NEGATIVE.
  - DECODE-only: 14.59 -> 15.79 = +9.0% (t=9.1) — the genuine KV-bandwidth benefit IS there.
  - TTFT/prefill: 25.87 -> 34.31s = +32.6% — quantizing the 8192-tok KV during prefill is the
    penalty; since effective@long-ctx/short-gen is prefill-dominated (Finding 2), it wins.
  - PEAK MEM: 3.62 -> 4.44 GB = +0.82 GB HIGHER (not lower!). The non-fused to_quantized holds
    full + quantized KV transiently — the docs/04 "dequant-copy memory spike" pitfall. So q8 KV
    does NOT help fit context / avoid OOM here; it makes the peak WORSE.
  - Quality gate (kv_quality greedy) "failed" (match_prefix 0.66) but that's greedy-divergence
    amplification, not proven quality loss; moot — decision reverts on effective regardless.
Limiter before->after: dequant-bound (unchanged); KV quant is a bandwidth lever on a
non-bandwidth-bound machine => low ceiling, and the non-fused conversion tax makes it net-neg.
Decision & why: REVERT. Net effective-negative AND memory-negative on mlx-lm 0.31.3. KV quant
would only be a win with a FUSED quantized-KV SDPA kernel (mlx #3404, absent) AND in a
decode-dominated regime (long ctx + LONG generation). Recorded as a shareable negative.
Repro: python runner/experiments/e01_run.py --model mlx-community/Qwen3-4B-4bit --context 8192
  --workload rag --pairs 6 --warmup 1 --bits 8
Next: this makes PREFILL the priority for long-ctx effective (e16 prefill_step_size) and
decode-pass-reduction (PLD e15a) the priority for decode — both bound-agnostic.

## [2026-06-06 ~01:00] M00 Harness hardening + noise calibration — METHODOLOGY (not an optimization)
Hypothesis: the stock bench.py would give >2% spread on this loaded shared machine, defeating
small-win detection; paired interleaved A/B can cancel common-mode drift.
What changed: (a) added `--warmup` (discard cold run: Metal kernel compile + GPU clock ramp)
and `--wired-limit-gb` to harness/bench.py; (b) built harness/ab_bench.py — paired interleaved
A,B,A,B measurement reporting median A/B, paired Δ%, win-rate, and a t-like stat; (c) built
harness/kv_quality.py — end-to-end greedy-agreement gate for KV-quant (the stock quality.py
only compares WEIGHTS via one forward pass and never exercises the KV path).
Result (3B@2048, essay): stock bench 5-run spread 34% (cold run 1) → 10% with warmup.
Wiring 5GB on the 3B made spread WORSE (16.7%) — forcing wired memory on a swap-saturated
machine evicts other apps and adds churn; do NOT wire small models. NULL A==B paired test
(8 pairs): median A=17.52 vs B=17.48 tok/s, mean paired Δ +0.65%, t=0.3, win-rate 50% →
correctly INCONCLUSIVE (harness is unbiased). Paired-delta sd ≈ 6% (sem 2.15% over 8 pairs).
Limiter before→after: n/a (measurement infra).
Decision & why: KEEP the harness changes. Operational consequence: noise floor ≈ 5% with 8
pairs; effective-tok/s noise is dominated by prefill/TTFT variance + fast (~10s) contention
transients (Ollama 3.6GB resident, Hermes pythons, Docker/VM, swap maxed at 17.4/18.4GB).
Decode-only pairs are much tighter than effective. => To bank sub-5% wins, use more pairs
(sem ∝ 1/√n) and/or the user quiets background apps; otherwise focus on big levers (KV quant
at long ctx, speculative decoding) that clear the floor. We will NOT kill Ollama (hosts the
user's Honcho memory layer) — documented as a recommended manual step instead.
Repro: `python harness/ab_bench.py --model <3B path> --context 2048 --gen 256 --pairs 8 --warmup 2`
with A==B (all kv flags None). Output: results/tmp/null_3b.json.
