# 02 — M4 / Apple Family 9 Microarchitecture for Memory-Bound Decode

Mechanistic context for the optimization catalog. Mark in your mind what is **documented**
(Apple), **reverse-engineered** (applegpu / metal-benchmarks / Asahi / corsix), or
**speculative**. Reverse-engineered per-core numbers are mostly G13/M1-derived and assumed
to carry forward; treat them as hypotheses to confirm with profiling, not gospel.

## The single most important reframe
Folklore says "decode is bandwidth-bound, just cut bytes." That's only half true on the M4.
A rigorous kernel-level profiling study (UVA, arXiv 2508.08531, llama.cpp/Metal on M4 Pro)
measured **buffer-load utilization of only ~19–46%** across most quant precisions, rising to
~60% only for large-codebook IQ quants, and concluded that at low bit-widths **Apple Silicon
becomes bound by arithmetic (dequantization) more than by memory bandwidth.** So:
- **Always measure the limiter before choosing a lever.** If bandwidth is saturated → cut
  bytes (KV quant, layout, fewer reads). If the ALU/FP16 limiter is high and buffer-load is
  low → cut **dequant work in the matvec inner loop** and **fuse** to cut dispatches.
- This is why a catalog of *small* wins exists: the lost performance is spread across
  dequant overhead, dispatch/sync overhead, suboptimal tiling, and non-coalesced access —
  not one big thing.

## GPU execution model (Apple family 9)
- **32-wide SIMD-groups.** Each core ~128 ALUs as ~4 pipelines, each issuing 32-wide. Avoid
  divergence within a SIMD-group.
- **Dynamic Caching (new in family 9 / M3+):** on-chip memory is one flexible pool allocated
  in hardware at runtime across registers / threadgroup / tile / buffer-cache, instead of
  static partitioning. An occupancy manager raises occupancy as live register count drops
  and throttles to avoid cache thrashing. **Lever:** keep the decode inner loop's *live*
  register footprint small and steady so more SIMD-groups run concurrently and feed the
  dual-issue pipelines. Register pressure matters less than on M1/M2, but resident pressure
  still causes throttling.
- **Parallel FP16 / FP32 / INT pipelines (family 9):** up to ~2× ALU throughput *if
  occupancy is high enough to feed multiple SIMD-groups concurrently*. FP16 math runs at
  peak, uses fewer registers, and FP16↔FP32 conversion at the operand boundary is **free**.
  bfloat is supported in MSL but the fast native path is FP16; use bf16 mainly to match
  weight storage and avoid conversion loss.
- **simdgroup_matrix** is Apple's "tensor core" instruction: lowers register pressure and
  raises ALU utilization. Central to *prefill* GEMM; for *decode* GEMV the more relevant
  primitive is the fast **simd-shuffle / quad reduction** (256 B/cycle shuffle bandwidth,
  ~2× the per-lane shuffle bandwidth of contemporary discrete GPUs).
- **Reverse-engineered capacities (uncertain):** ~208 KiB register file per core (one
  source) vs a combined "~512 KB registers/L1" (another) — inconsistent; only the **32 KB
  threadgroup-memory max** is firmly documented. Confirm anything you depend on.

## Memory subsystem
- ~100 GB/s achievable (~83% of 120). The gap is refresh/timing, read/write turnaround, bank
  conflicts, TLB/page misses, and **contention with the CPU/OS on the shared controller**.
- **Coalescing:** structure reads so each SIMD-group consumes contiguous 128 B lines.
- **Quant block layout:** co-locate a group's packed weights with its scale/bias; "reorder /
  separated-scales" layouts dramatically improve coalescing (a transferable lesson from other
  vendors' DMMV paths processing 16 values/thread vs 2).
- **KV layout:** head-contiguous, aligned, so each step's K/V reads coalesce. **Symmetric KV
  quant (same dtype for K and V) unlocks the fused flash-attention fast path**; asymmetric
  (e.g., Q4 key / F16 value) silently falls back to a slow non-fused path.
- **16 KB pages** reduce TLB pressure for big contiguous weight buffers — page-align them.

## CPU side: AMX & SME (prefill, not decode)
- **SME/SME2** confirmed on M4 (>2.3 FP32 TFLOPS peak; fast path needs FMLA accumulating into
  the ZA tile — naive register FMLA is ~8× slower). llama.cpp already auto-uses SME via
  KleidiAI microkernels.
- **AMX** (per-P-cluster outer-product coprocessor, reverse-engineered) is a CPU GEMM
  accelerator.
- **Verdict:** single-token decode is GEMV at ~O(1) FLOP/byte — far below the compute
  roofline (GPU ≈ 2.9 FP32 / ~8.6 FP16 TFLOPS vs the ~100 GB/s wall). AMX/SME cannot beat the
  GPU's bandwidth on weight streaming. Their realistic roles: CPU-side **prefill**, a possible
  concurrent CPU/GPU layer split, or sampling/quant-conversion helpers — **not** the decode
  hot loop. Don't spend the budget making decode CPU-bound.

## Why dispatch/sync overhead is a top lever
Decode launches many tiny Metal kernels with per-layer CPU↔GPU sync. Independent projects
report decode being substantially **dispatch-bound**, with figures like "2 raw kernel calls ×
28 layers = 56 sync barriers per forward pass." Fusing dispatches (RMSNorm+RoPE, qkv-split +
norm, dequant+matvec, dequant+SDPA) and eliminating per-layer `mx.eval()`/synchronize
barriers are among the highest-leverage small wins, independent of the bandwidth question.

## Tooling that exposes the truth
Xcode Metal Debugger + Instruments **Metal System Trace**: GPU Timeline, **Occupancy**
counter, **Memory Bandwidth** counters, and ~150 performance **limiters** (ALU, FP16, FP32,
Texture, **Shader Launch**). Family 9 added Shader Cost Graphs, Performance Heat Maps, Shader
Execution History. `harness/profile_gpu.sh` captures a trace via `xctrace`. **Caveat:** high
occupancy at half clock-rate ≠ saturation — normalize counters against clock.
