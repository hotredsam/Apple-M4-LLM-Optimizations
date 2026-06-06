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
- <thing tried, correctly measured, didn't help, why>

## Caveats
- Numbers are for this exact machine/build; re-measure on yours. Effective tok/s (incl.
  prefill), temp 0, headless, >=3 runs.
