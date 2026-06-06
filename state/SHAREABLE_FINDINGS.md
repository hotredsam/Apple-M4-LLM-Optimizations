# SHAREABLE_FINDINGS  (the project's actual deliverable)

A clean, public-facing writeup of every optimization that survived on the base M4 Mac mini,
written so a stranger with the same machine can reproduce it. This is what gets shared.

## Headline
- Machine: base M4 Mac mini (Mac16,10), 16 GB, macOS <build>, mlx <ver> / mlx-lm <ver>.
- Aggregate result (full stack, freshly measured): <baseline> → <best> effective tok/s on
  <model> = <X.XX×>, at quality KL <…> vs bf16 (lossless track).
- Per-model table: <fill in>.

## The stack (in apply order)
| # | optimization | effective Δ (in-stack) | quality (KL) | maturity | notes |
|---|--------------|------------------------|--------------|----------|-------|
|   |              |                        |              |          |       |

## Per-optimization writeups
### <eNN — title>
- **What it is / mechanism:** …
- **The change (exact):** … (code/flag/patch)
- **Measured on this machine:** baseline→new effective tok/s (median of R, spread), decode-only,
  prefill, peak mem; limiter before→after.
- **Quality:** mean/max KL, top-1 agreement.
- **Stacks with:** … / **Conflicts with:** …
- **Reproduce:** exact commands.
- **Generality:** expected to help which other Apple-Silicon chips, and why.

## Negative results (so others don't repeat them)
- **KV-cache quant (q8) is net-NEGATIVE on the base M4 with mlx-lm 0.31.3 (no fused kernel).**
  Measured (Qwen3-4B-4bit, ctx 8192, gen 256, 6 paired runs): effective tok/s -13.8%
  (t=-30.3, every pair worse), even though decode-only IMPROVED +9.0% (t=9.1). Mechanism: with
  quantized_kv_start=0 the 8192-token KV is quantized DURING prefill, costing +32.6% TTFT
  (25.9->34.3s); because long-context effective tok/s is prefill-dominated, that wipes out the
  decode gain. Worse, peak memory ROSE +0.82 GB (3.62->4.44) because the non-fused to_quantized
  holds full+quantized KV transiently (a dequant-copy spike) — so it does NOT help fit context
  or avoid OOM either. Takeaway: on this machine/version KV quant only helps decode-only, and
  only pays off in a decode-DOMINATED regime (long ctx + long generation) AND would need a
  fused quantized-KV SDPA kernel (mlx-explore/mlx #3404, absent in 0.31.3). Don't enable
  --kv-bits for latency on a base M4 today.
- **e14 (keep weights resident) and e03 (kill per-layer eval/sync barriers): already done by
  mlx-lm.** stream_generate wires the model to ~11.8 GB for the whole generation; the decode
  loop already uses mx.async_eval (no per-token blocking sync). No Python-level win available;
  don't reimplement (docs/09).
- **Forcing extra wired memory (mx.set_wired_limit) on small models hurt** measurement
  stability on this swap-saturated box (3B@2048 spread 8.6% -> 16.7%): evicting other apps
  causes churn. mlx-lm already sets the right wired limit during generation anyway.

## Caveats
- Numbers are for this exact machine/build; re-measure on yours. Effective tok/s (incl.
  prefill), temp 0, headless, >=3 runs.
