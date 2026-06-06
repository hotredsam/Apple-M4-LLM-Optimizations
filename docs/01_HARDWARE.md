# 01 — Hardware Ground-Truth (verify with harness/sysinfo.py)

Captured from the target machine. `sysinfo.py` will FAIL LOUDLY if the live machine differs
(e.g., a Pro/Max), because most online "M4" numbers are mislabeled larger chips.

## SoC
- Model: **Mac mini, `Mac16,10`** (`MU9E3LL/A`), Apple **M4** (base, non-Pro/Max).
- CPU: 10-core — **4 performance + 6 efficiency**. ARMv9.2-a. Has **SME/SME2** (streaming
  vector length 512-bit; ZA tile 4096 B). No non-streaming SVE.
- GPU: **10-core, Apple family 9** ("Apple9"); 32-wide SIMD; Dynamic Caching; parallel
  FP16/FP32/INT pipelines; max 32 KB threadgroup memory; Metal **4** (MTLTensor / ML
  command encoder / Shader ML available, but **no GPU Neural Accelerators / matmul units** —
  those are M5+).
- Neural Engine: 16-core, ~38 TOPS. **Not used for decode** in this project (it loses to
  GPU/CPU for autoregressive decode; see catalog notes).

## Memory
- **16 GB** unified LPDDR5X-7500, 120-bit bus @ 3750 MHz. **120 GB/s** theoretical.
- **~100 GB/s achievable** GPU STREAM (~83% of peak, per peer-reviewed measurement). Use
  ~100 GB/s as the empirical ceiling; ~83–85% efficiency is the realistic target.
- Practical weight budget after macOS + the display compositor: **~10–11 GB**.
- **16 KB** page size (good for TLB on large contiguous weight buffers — lay weights out
  contiguous + page-aligned). **128 B** cache line (coalesce so each 32-wide SIMD-group
  touches contiguous 128 B). **16 MB** shared L2 on the P-cluster.

## OS / display
- macOS **26.x**, Metal 4 toolchain present (clang/Xcode CLT).
- The reference machine drives a 5120×1440 display; the compositor consumes low-single-digit
  % of bandwidth and competes under GPU load. **Benchmark headless or at minimal resolution**
  for clean numbers. The mini's active cooling sustains clocks (unlike a fanless Air), so
  numbers here are more stable than most published M4 figures.

## The bandwidth law (frame everything by this)
`max decode tok/s ≈ achievable_bandwidth ÷ bytes_read_per_token`, where bytes/token ≈ active
weight bytes + KV bytes touched. At ~100 GB/s:
- Llama-3.2-3B Q4 (~1.9 GB): ceiling ~50 tok/s
- Qwen3-4B Q4 (~2.4 GB): ceiling ~42 tok/s
- 8B Q4 (~4.7 GB): ceiling ~21 tok/s
**Realistic 8B-Q4 baseline ≈ 18–22 tok/s.** If you measure >30 tok/s on an 8B, suspect a
decode-only (prefill-excluded) measurement or a mislabeled chip.
