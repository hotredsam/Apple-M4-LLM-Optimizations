# 09 — mlx-lm 0.31.3 API reconnaissance (what's reachable WITHOUT a custom MLX build)

Read of the *installed* mlx-lm 0.31.3 source (`.venv/.../mlx_lm/generate.py`), 2026-06-06.
This decides which catalog items are reachable at the Python/flag level vs which need a
from-source MLX rebuild (binary wheel = no kernel edits). Re-verify if the version changes.

## Already optimal in the framework (do NOT reimplement — these are CLOSED)
- **e14 "keep weights resident / avoid re-reads": ALREADY DONE.** `stream_generate` runs the
  whole decode under `with wired_limit(model, [generation_stream])`, which calls
  `mx.set_wired_limit(max_recommended_working_set_size)` = **11.84 GB** for the duration and
  restores it after. So the model+KV are wired during every generation by default. Our
  `bench.py --wired-limit-gb` flag is therefore REDUNDANT for generation (it only matters for
  non-stream_generate forward passes, e.g. quality.py). Consequence: run-to-run noise is NOT
  model-page swapping during decode — it is GPU-clock / memory-controller contention from
  co-resident processes (Ollama, Hermes, Docker/VM). Only quieting those tightens the floor.
- **e03 "eliminate per-layer mx.eval()/synchronize barriers": LARGELY DONE.** `generate_step`
  pipelines with `mx.async_eval(next_y, next_logprobs)` (computes the next token while yielding
  the current one), uses lazy graphs (no per-layer eval inside the forward), and only
  `mx.clear_cache()` every 256 steps. There is no per-layer CPU<->GPU barrier to remove at the
  Python level. Any remaining dispatch-fusion win is INSIDE the Metal kernels (needs source).

## Reachable at the flag/Python level (these are our real experiment surface)
- **e01 KV-cache quant** — `kv_bits` (4/8), `kv_group_size` (default 64), `quantized_kv_start`
  (default 0 = quantize from token 0). Forwarded by `stream_generate(**kwargs)` ->
  `generate_step` -> `maybe_quantize_kv_cache` -> `cache.to_quantized(group_size, bits)`.
  CONFIRMED the flags take effect. Gate quality with harness/kv_quality.py (greedy agreement),
  NOT quality.py (which only compares weights).
- **prefill_step_size** (default 2048) — prompt is processed in chunks of this size; a lever for
  long-context TTFT / effective tok/s. Cheap to sweep. Add as eNN.
- **max_kv_size** — sliding-window KV (drops old entries except first 4). NOT lossless (changes
  outputs at long ctx) — only for a "long-ctx/lossy" profile, never the lossless number.
- **Speculative decoding** — `stream_generate(..., draft_model=<nn.Module>, num_draft_tokens=N)`
  -> `speculative_generate_step`. Needs an actual draft MODEL. There is NO native
  prompt-lookup/n-gram (PLD) path. Same-tokenizer draft pairs we have on disk:
  Llama-3.2-3B-4bit can draft for Meta-Llama-3.1-8B-4bit (shared 128k Llama tokenizer).
  Qwen3-4B can nominally draft Qwen3-8B but 4B->8B is poor economics (draft ~half of target).
  Catalog predicts ~1.0x for draft-model SD on a bandwidth/dequant-bound machine — TEST it.
- **PLD / n-gram self-speculation (e15a, the high-ROI item)** — NOT in mlx-lm; must be
  implemented as a custom verify loop on top of the loaded model (propose n-gram-matched draft
  tokens from the prompt/context, verify in one batched target forward, accept longest match).
  Highest expected win on input-grounded workloads (code/RAG/summarization). Medium effort.
- **mx.compile the decode forward (targets e02 fusion)** — only the SAMPLERS are
  `@mx.compile`d in mlx-lm (sample_utils.py); the model `__call__` is NOT compiled (dynamic
  cache shapes). Wrapping the per-step model call in `mx.compile(shapeless=True)` is a reachable
  (but fragile) fusion experiment. Add as eNN; expect small or negative; verify carefully.

## Needs a from-source MLX build (deferred / research-grade)
e02 (kernel-level RMSNorm+RoPE fuse), e05, e06 (threadgroup tuning), e07 (weight layout),
e09 (dequant-instruction minimization), e10 (simdgroup_async_copy), e11, e12 (vectorized
loads), e13 (M=3 qmv cliff), fused dequant+SDPA. All require editing/compiling MLX's Metal
kernels — a multi-hour, high-risk build on this loaded 16GB machine. Bank the flag-level wins
first (CLAUDE.md: cheap+certain before risky); attempt a source build only with ample time.

## Practical decode facts (this build)
- Default sampler when none given: `mx.argmax` (greedy) — so temp-0 determinism is the default
  in generate_step. Good for the quality gate.
- `mx.clear_cache()` is called during prefill chunks and every 256 decode steps.
- GenerationResponse exposes prompt_tps, generation_tps, prompt_tokens, generation_tokens,
  peak_memory — bench.py consumes these.
