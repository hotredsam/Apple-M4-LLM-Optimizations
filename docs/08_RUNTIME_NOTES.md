# 08 — Runtime / Tooling Notes (state as of mid-2026; verify live)

Re-verify exact versions during setup; tooling moves weekly.

- **MLX / mlx-lm** (~0.31.x; mlx-lm separate package): primary runtime, fastest for sub-14B
  dense. Native quant 1–8 bit + MX/NVFP4; native KV quant (`--kv-bits/--kv-group-size/
  --quantized-kv-start`); native speculative decoding (`--draft-model`, `--num-draft-tokens`);
  `mx.compile` (fusion + fixed-shape), lazy eval, dynamic graphs by default. The decode-
  critical kernel is the quantized QMV (`quad_sum`, PR #1503). Known live issue: M=3 qmv cost
  cliff (#3553). Left on the table: tree-attention for EAGLE; fused quantized-KV SDPA; server
  KV-quant flags.
- **llama.cpp / Metal**: best prefill (`-fa` flash attention; prerequisite for KV quant —
  value cache is more sensitive, q8_0 the safe choice); widest quant ecosystem (use **Unsloth
  Dynamic 2.0** GGUFs for best accuracy/size, incl. ARM-friendly Q4_0/Q4_NL). Generally a bit
  slower than MLX on small-dense decode. Use as the comparison baseline and for the broadest
  quant menu. Verify the build — a 2026 Metal commit regressed TG.
- **vllm-metal** (v0.2.x): unified paged varlen Metal kernel default; continuous batching /
  prefix caching. Mostly multi-user; its per-layer sync barriers (#188) are a documented leak
  and a study target, but not the batch=1 priority.
- **Ollama-on-MLX** (preview): MLX backend, but full benefit targets M5+/32GB; on a base M4 it
  largely routes through llama.cpp. Convenient, not the fast path here.
- **LM Studio MLX engine**: GUI, dual backend; beware UI tok/s overstating effective
  throughput; speculative decoding unsupported in its *batched* MLX path (use mlx-lm CLI for
  single-stream SD).
- **Speculative-decode building blocks**: PLD/n-gram (zero draft model; 2–4× on input-grounded
  tasks; mlx-lm issue #851 tracks a generic n-gram hasher — llama.cpp already has one);
  **DFlash** block-diffusion drafting (MLX port; 16 tokens/pass, lossless; ~3× on bf16 targets,
  memory-heavy); EAGLE-3 needs tree-attention mlx-lm lacks today.
- **KV-cache compression research to borrow**: KIVI (per-channel keys / per-token values,
  asymmetric 2-bit); TurboQuant/PolarQuant (3-bit, rotation + Lloyd-Max) with MLX ports — but
  without a fused kernel they pay a dequant-copy or dispatch tax, so a fused
  `scaled_dot_product_attention` over quantized KV is the real prize (mlx issue #3404).
- **Profiling**: `xcrun xctrace record --template "Metal System Trace" ...` (see
  `harness/profile_gpu.sh`); deep counters/limiters in the Instruments GUI. `powermetrics`
  (sudo) for power/thermal.

## Honest uncertainties to keep in mind
- The "MLX qmv hits >80% of bandwidth" assumption is unverified and likely overstated; the one
  rigorous kernel study found 19–46% buffer-load utilization and argued low-bit decode is
  often dequant/compute-bound. Profile before assuming.
- Reverse-engineered per-core register/L1 capacities are inconsistent across sources; only the
  32 KB threadgroup-memory max is firmly documented.
- Catalog magnitudes are cross-platform estimates; treat as hypotheses.
