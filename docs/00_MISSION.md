# 00 — Mission & Definition of Done

## Mission
Discover a stack of **small (each ~1–10%), microarchitecture-level, stackable** optimizations
for local LLM **decode** on a **base M4 Mac mini**, combining into a **1.3–1.8× aggregate
effective-tok/s speedup at equal output quality**, and document each one so it is
**reproducible and shareable** with the broad Apple-Silicon installed base.

## Why the weakest machine, on purpose
The base M4 is the most bandwidth-starved current Apple Silicon (120 GB/s spec vs 273 on
Pro, 546 on Max). Decode throughput scales nearly linearly with achievable bandwidth, so
byte- and pass-reducing wins yield their *largest relative* gains here, and anything proven
on the base M4 transfers up to every larger chip and to the millions of M1–M4 machines that
will never get the M5's matmul accelerators. Small wins here have outsized reach.

## Success criteria
- **Primary:** measured aggregate **effective tok/s** improvement over the day-1 baseline on
  the four target models at the lossless quality gate. Target ≥1.3× (stretch ≥1.8×) on the
  8B models; report per-model.
- **Secondary:** long-context (8K, 32K) effective tok/s; peak memory; tok/s per watt.
- **The actual deliverable:** `state/SHAREABLE_FINDINGS.md` — a per-optimization writeup
  (mechanism, exact change, measured delta on this machine, how to reproduce, maturity, and
  whether it stacks) plus the composed best-stack config and an honest aggregate number.

## Definition of done
A documented, reproduced stack with a measured aggregate speedup, every keeper independently
verified (≥3 runs, cooldowns), every claim quality-gated, and the findings written so a
stranger with a base M4 can reproduce them. Negative results are recorded too.

## Non-goals
Portability to other hardware. Multi-user serving throughput (we optimize batch=1 latency).
Training. Beating a 5090. Chasing the ANE for decode. Headline numbers that aren't
end-to-end.
