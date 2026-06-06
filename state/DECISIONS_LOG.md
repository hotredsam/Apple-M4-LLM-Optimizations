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
