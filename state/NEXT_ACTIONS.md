# NEXT_ACTIONS  (prioritized queue — keep ordered, append as you learn)

> Seeded from docs/03_OPTIMIZATION_CATALOG.md. Re-order based on the bound analysis
> (docs/04). Mark items [done]/[reverted]/[in-progress]. Cheap+certain before risky.

## Phase 0 — harness & baseline (do first)
1. [ ] sysinfo verify machine (harness/sysinfo.py)
2. [ ] setup env + download the 4 models (make setup; make models)
3. [ ] baseline all 4 models @ default 4-bit: effective + decode-only + prefill + TTFT +
       peak mem, at 256/2048/8192 ctx, >=3 runs w/ cooldowns. Store bf16 reference dists.
4. [ ] bound analysis per model via Metal trace (bandwidth vs dequant vs dispatch vs occupancy)

## Phase 1 — bank cheap + certain wins (limiter-permitting)
5. [ ] e01 symmetric KV quant @ 8-bit (then gated 4-bit)
6. [ ] e06 threadgroup-size occupancy sweep
7. [ ] e08 page-align + 128B-line buffers
8. [ ] e12 vectorized half8/uint4 loads
9. [ ] e05 FP16 storage + FP32 accumulate
10. [ ] e11 fast-math / metal::precise selective
11. [ ] e14 keep weights resident / avoid re-reads
12. [ ] e02 fuse RMSNorm+RoPE
13. [ ] e15a PLD / n-gram speculative decoding for code/RAG/summarization workloads

## Phase 2 — mid/high-risk, limiter-directed
14. [ ] e03 eliminate per-layer mx.eval/synchronize barriers
15. [ ] e07 reorder / separated-scale weight layout for coalescing
16. [ ] e09 minimize in-loop dequant instructions (if dequant-bound)
17. [ ] e13 avoid the M=3 qmv cliff (if touching speculation/small batch)
18. [ ] e04 confirm/tune quad_sum QMV for your shapes

## Phase 3 — research-grade (only after Phase 1 banked)
19. [ ] e10 simdgroup_async_copy load/compute overlap
20. [ ] fused dequant+SDPA over quantized KV (mlx #3404 style)
21. [ ] e15b DFlash block-diffusion drafting on the 3B/4B targets (memory-permitting)
22. [ ] full clean-build re-validation of the stack + findings writeup

## Newly discovered ideas (add your own here)
- 
