# 03 — Optimization Catalog (the experiment menu)

The machine-readable version is `runner/catalog.yaml` (the agent updates `status`/`result`
there and in the ledger). Magnitudes are **hypotheses from cross-platform evidence**, not
promises; they are correlated and will NOT sum linearly — always re-measure the full stack.
Maturity: **D** = documented, **R** = reverse-engineered, **S** = speculative.

Order of attack: bank the **Low**-difficulty, **D**-maturity items first, then mid-risk,
then the research-grade items — and only after the limiter analysis (docs/04) says they
apply.

| id | optimization | expect | diff | mature | measure | bound it targets |
|----|--------------|--------|------|--------|---------|------------------|
| e01 | **Symmetric KV-cache quant** (Q8/Q8, then Q4/Q4) to unlock the fused FA path | 5–15% + memory | Low | D | tok/s; confirm fused path taken | bandwidth (long ctx) |
| e02 | **Fuse RMSNorm+RoPE** into one dispatch | 2–5% | Med | D | dispatch count in trace | dispatch |
| e03 | **Eliminate per-layer mx.eval()/synchronize barriers** | 5–20% | Med | R | CPU↔GPU sync trace | dispatch |
| e04 | **quad_sum QMV** for D=128 heads (verify MLX already does; tune) | up to 2–5× on that kernel | Med | D | qmv microbench | bandwidth/ALU |
| e05 | **FP16 storage + FP32-accumulate** reductions | 3–8% + accuracy | Low | D | tok/s + KL | ALU/bandwidth |
| e06 | **Threadgroup size tuned to the 10-core GPU** occupancy | 2–10% | Low | D | Occupancy counter | occupancy |
| e07 | **Reorder / separated-scale weight layout** for coalescing | 5–15% | Med | R | Memory Bandwidth counter | bandwidth |
| e08 | **Page-align (16 KB) + 128 B-line weight/KV buffers** | 1–3% | Low | D | TLB/bandwidth counters | bandwidth/TLB |
| e09 | **Minimize in-loop dequant instructions** (the big one at Q4) | 5–15% at low bit | High | R | ALU limiter | dequant/compute |
| e10 | **simdgroup_async_copy** to overlap load/compute | 3–10% | High | R | shader timeline | latency hiding |
| e11 | **fast-math / metal::precise** selective precision | 1–4% | Low | D | ALU + KL | ALU |
| e12 | **Vectorized half8/uint4 loads** | 2–6% | Low | D | instruction count | bandwidth |
| e13 | **Avoid the M=3 qmv cost cliff** (batch/tile choice; MLX #3553) | up to ~28% in that regime | Med | open bug | qmv microbench at M=3 | scheduling |
| e14 | **Keep weights resident / avoid re-reads**; fuse to avoid re-reading activations | 2–5% | Low | D | Memory Bandwidth counter | bandwidth |
| e15 | **Speculative decoding** (PLD/n-gram first; then DFlash/draft-model) | 1.2–3× (workload-dep.) | High | mixed | acceptance rate + effective tok/s | passes/token |

## Per-item notes
- **e01 KV quant:** mlx-lm has native `--kv-bits {4,8}`, `--kv-group-size`, `--quantized-kv-start`.
  8-bit is the safe near-lossless default; 4-bit can wreck quality on small models — gate it.
  Symmetric K/V dtype is what unlocks the fused attention path; verify the fast path is taken.
  KV quant matters most at long context and is also what lets 8B fit more context in 16 GB.
- **e03 dispatch fusion:** highest expected payoff among the "plumbing" wins and independent
  of the bandwidth question. Look for per-layer `mx.eval`/`synchronize` and small back-to-back
  kernels. Fuse conv+act, qkv-split+norm, dequant+matvec, dequant+SDPA.
- **e04 quad_sum:** MLX PR #1503 already replaced simd_sum (4 vals/thread at D=128) with
  quad_sum (32 vals/thread, 8 outputs/quadgroup). Confirm it's active for your shapes; the win
  is in further tuning, not reinventing it.
- **e05/e11 precision:** FP16↔FP32 conversion at the operand boundary is free on family 9.
  Store FP16, accumulate the dot-product reduction in FP32 to protect accuracy; use FP16
  accumulate only where the KL gate stays green. fast-math is ON by default in Xcode; apply
  `metal::precise::` selectively where accuracy needs it.
- **e09 dequant minimization:** the highest-value item *if* the limiter analysis shows
  Q4 decode is ALU/dequant-bound (likely, per UVA). Reduce instructions per unpacked weight;
  exploit the packed layout; consider keeping scales in registers/threadgroup memory.
- **e10 simdgroup_async_copy:** the undocumented device→threadgroup async copy
  (`air.simdgroup_async_copy_2d`), Apple's analog of CUDA cp.async; used by MetalFlashAttention.
  Fragile across OS/compiler versions — treat as research-grade.
- **e13 M=3 cliff:** MLX issue #3553 documents a +28–37% non-linear qmv cost step at M=3 on
  asymmetric MLP shapes (matters for speculative-decode verify passes and small batches). If
  you touch speculation, pick draft lengths / tiling that avoid the cliff.
- **e15 speculative decoding:** on this bandwidth-bound machine, naive draft-model SD often
  yields ~1.0× single-stream (the draft competes for the bus). The reliable wins are:
  **prompt-lookup / n-gram (PLD)** = 2–4× on input-grounded tasks (code/RAG/summarization),
  zero draft model — highest ROI/effort; and **DFlash block-diffusion drafting** (MLX port
  exists; 16 tokens/pass, lossless) which can reach ~3× on bf16 targets but needs memory
  headroom (likely only fits the 3B/4B targets in 16 GB). EAGLE-3 needs tree-attention that
  mlx-lm lacks today. Measure acceptance and headline EFFECTIVE tok/s.

## Items explicitly de-prioritized
- **ANE for decode** — loses to GPU/CPU due to per-dispatch IOSurface overhead; only useful
  for zero-idle-power or freeing the GPU. Do not spend the budget here.
- **AMX/SME for decode** — compute accelerators; can't beat GPU bandwidth on GEMV. Consider
  only for CPU-side prefill or a concurrent split.
- **Sub-3-bit weights on dense 4–8B** — quality collapses; stay at 4-bit, protect sensitive
  layers (Unsloth-Dynamic-style) if exploring 3-bit.

## Adding your own
Found a new micro-lever? Add a row to `runner/catalog.yaml`, give it an `eNN` id, write a
one-line hypothesis + expected magnitude + measurement, and queue it in
`state/NEXT_ACTIONS.md`. The point is to GROW this catalog.
