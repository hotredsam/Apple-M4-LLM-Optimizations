# 04 — Measurement Methodology (the measurement IS the product)

If the numbers are wrong, everything downstream is wrong. Trust only `harness/bench.py` on
this machine.

## Metrics to record for every run
- **Effective tok/s** = output_tokens ÷ total wall-clock (INCLUDING prefill). This is the
  headline. It is the only number that reflects what a user feels.
- **Decode-only tok/s** = generation tokens ÷ generation time. Record it, but never let it
  masquerade as the headline.
- **Prefill tok/s** and **TTFT** (time to first token).
- **Peak memory** (must stay within budget).
- **Effective bandwidth** = model_bytes_per_token × decode_tok/s. Compare to ~100 GB/s to
  see how close to the wall you are.
- Quality: **mean & max KL vs the bf16 reference** + top-1 agreement (`harness/quality.py`).

## Protocol
- Pin the workload: fixed prompts (`harness/workloads/prompts.jsonl`) across categories
  (chat, code-edit, RAG-with-context, long-essay) at fixed context lengths 256 / 2048 / 8192.
- **≥3 runs per config with cooldowns** between runs; report median and spread. If spread
  >2%, increase cooldown, run headless, and re-run before trusting the result.
- **Headless / minimal display** during benchmarks (the compositor steals bandwidth).
- Fix the seed; temperature 0 for quality comparisons. MLX output can vary run-to-run due to
  Metal FP execution order — average and note it.
- Record the exact `mlx`, `mlx-lm`, `llama.cpp` build and the macOS build with every result
  (tooling regresses; a March-2026 llama.cpp build regressed Metal TG ~13%).

## Decide the bound BEFORE choosing a lever (this is the crux)
Capture a Metal System Trace (`harness/profile_gpu.sh`) and read the limiters:
- **Memory Bandwidth counter near saturation (>~80% of ~100 GB/s effective)** → you are
  bandwidth-bound → prioritize byte-cutting: KV quant (e01), weight layout (e07), vectorized
  loads (e12), avoid re-reads (e14), and ultimately speculative decoding (e15). Stop trying
  to make the kernel faster per byte.
- **Buffer-load utilization low (<~50%) AND ALU/FP16 limiter high** → you are
  **dequant/compute-bound** (the likely case at Q4 per UVA arXiv 2508.08531) → prioritize
  dequant-instruction minimization (e09), fusion (e02/e03), precision (e05/e11). Bandwidth
  tricks will NOT help here.
- **Shader Launch limiter high or CPU sync dominates the timeline** → you are
  **dispatch-bound** → fuse dispatches and kill per-layer sync barriers (e03/e02) first,
  regardless of bandwidth.
- **Occupancy low with all limiters low** → raise occupancy: smaller/steadier live register
  footprint, threadgroup-size tuning (e06), reduce threadgroup-memory allocations.
Normalize counters against clock rate (high occupancy at half clock ≠ saturation).

## Attributing a gain (anti-fooling checklist)
Before recording a "win," rule out:
1. Decode-only vs effective confusion (did prefill change?).
2. Thermal/clock differences between runs (cooldowns; check powermetrics).
3. Warm-cache vs cold-cache (first run discarded or consistent warmup).
4. Quality regression hiding as speed (run the KL gate — always).
5. Run-to-run variance (≥3 runs, report spread).
6. Memory headroom changes that alter paging behavior.
A correctly-measured **negative** result is a real result — log it.

## Common pitfalls (seen in the wild)
- UI tok/s (LM Studio etc.) overstating effective throughput; prefill collapse at long
  context (51 tok/s shown, ~3 tok/s effective at 8.5K ctx in one documented case).
- Mislabeled chips: most published "M4" numbers are M4 Pro (273 GB/s) or Max (546 GB/s).
- Quantized-KV without a fused kernel paying a full fp16 dequant copy (memory spike) or
  Python-dispatch overhead — net slowdown. Verify the fused path is actually taken.
