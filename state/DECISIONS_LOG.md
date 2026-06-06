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
