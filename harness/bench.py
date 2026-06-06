#!/usr/bin/env python3
"""Benchmark MLX LLM decode the HONEST way: effective tok/s (incl. prefill) is the headline.

Records effective + decode-only + prefill tok/s, TTFT, peak memory, and effective bandwidth.
Designed for the base M4 Mac mini. Degrades gracefully across mlx-lm API versions and emits
JSON to results/ for the ledger.

Examples:
  python harness/bench.py --model mlx-community/Qwen3-8B-4bit --context 2048 --gen 256 --runs 3
  python harness/bench.py --model <path> --kv-bits 8 --workload code --runs 5
"""
import argparse
import gc
import json
import os
import statistics
import time
from datetime import datetime, timezone

# Bytes/token estimate is filled from the model if possible; otherwise pass --model-gb.
def _now():
    return time.perf_counter()


def load_prompts(workload, context_tokens):
    """Return a single prompt string sized to roughly `context_tokens` by repetition.

    Uses harness/workloads/prompts.jsonl categories: chat|code|rag|essay. The exact token
    count is approximate; the harness reports the real measured prompt_tokens.
    """
    path = os.path.join(os.path.dirname(__file__), "workloads", "prompts.jsonl")
    base = None
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("category") == workload:
                    base = obj["prompt"]
                    break
    if base is None:
        base = "You are a helpful assistant. Explain how a CPU cache works, step by step."
    # crude pad to approximate the requested context (≈4 chars/token)
    target_chars = max(len(base), context_tokens * 4)
    if len(base) < target_chars:
        filler = " The quick brown fox jumps over the lazy dog."
        base = base + filler * ((target_chars - len(base)) // len(filler) + 1)
    return base


def peak_mem_gb():
    try:
        import mlx.core as mx
        try:
            return mx.get_peak_memory() / (1024**3)  # newer mlx
        except AttributeError:
            return mx.metal.get_peak_memory() / (1024**3)  # older mlx
    except Exception:
        return None


def reset_peak_mem():
    try:
        import mlx.core as mx
        for fn in ("reset_peak_memory", "clear_cache"):
            f = getattr(mx, fn, None) or getattr(getattr(mx, "metal", None), fn, None)
            if f:
                try:
                    f()
                except Exception:
                    pass
    except Exception:
        pass


def run_once(model, tokenizer, prompt, gen_tokens, kv_bits, kv_group_size,
             quantized_kv_start, extra_kwargs=None):
    """One generation. Returns dict of measured quantities using wall-clock for honesty.

    extra_kwargs: optional dict of additional stream_generate/generate_step kwargs (e.g.
    {"prefill_step_size": 4096}) — lets ab_bench run ANY flag-level experiment, not just KV.
    """
    from mlx_lm import stream_generate

    reset_peak_mem()
    kwargs = dict(max_tokens=gen_tokens)
    # Pass quantized-KV knobs only if supported by this mlx-lm version.
    for k, v in (("kv_bits", kv_bits), ("kv_group_size", kv_group_size),
                 ("quantized_kv_start", quantized_kv_start)):
        if v is not None:
            kwargs[k] = v
    if extra_kwargs:
        kwargs.update(extra_kwargs)

    t_start = _now()
    t_first = None
    n_gen = 0
    last = None
    try:
        gen = stream_generate(model, tokenizer, prompt, **kwargs)
    except TypeError:
        # strip unsupported kwargs and retry
        for k in ("kv_bits", "kv_group_size", "quantized_kv_start"):
            kwargs.pop(k, None)
        gen = stream_generate(model, tokenizer, prompt, **kwargs)

    for resp in gen:
        if t_first is None:
            t_first = _now()  # first token emitted => prefill done
        n_gen += 1
        last = resp
    t_end = _now()

    # Library-reported tps if available (prefill vs decode), else derive.
    prompt_tps = getattr(last, "prompt_tps", None)
    gen_tps = getattr(last, "generation_tps", None)
    prompt_tokens = getattr(last, "prompt_tokens", None)
    gen_tokens_actual = getattr(last, "generation_tokens", n_gen) or n_gen

    ttft = (t_first - t_start) if t_first else None
    total_wall = t_end - t_start
    decode_wall = (t_end - t_first) if t_first else total_wall
    effective_tps = gen_tokens_actual / total_wall if total_wall > 0 else None
    decode_tps = (gen_tokens_actual / decode_wall) if decode_wall > 0 else None

    return {
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens_actual,
        "ttft_s": ttft,
        "total_wall_s": total_wall,
        "effective_tps": effective_tps,
        "decode_tps": decode_tps,
        "lib_prompt_tps": prompt_tps,
        "lib_generation_tps": gen_tps,
        "peak_mem_gb": peak_mem_gb(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo or local path to an MLX model")
    ap.add_argument("--context", type=int, default=2048, help="approx prompt tokens")
    ap.add_argument("--gen", type=int, default=256, help="tokens to generate")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=10.0, help="seconds between runs")
    ap.add_argument("--workload", default="chat",
                    choices=["chat", "code", "rag", "essay", "edit", "doc", "longdoc"])
    ap.add_argument("--kv-bits", type=int, default=None)
    ap.add_argument("--kv-group-size", type=int, default=None)
    ap.add_argument("--quantized-kv-start", type=int, default=None)
    ap.add_argument("--model-gb", type=float, default=None,
                    help="on-disk weight GB for effective-bandwidth calc (else inferred)")
    ap.add_argument("--label", default="", help="free-text experiment label for the ledger")
    ap.add_argument("--out", default=None, help="path to write JSON result")
    ap.add_argument("--warmup", type=int, default=1,
                    help="discarded warmup generations before measured runs "
                         "(absorbs Metal kernel compile + GPU clock ramp + cold caches)")
    ap.add_argument("--wired-limit-gb", type=float, default=None, dest="wired_limit_gb",
                    help="mx.set_wired_limit(GB) to keep weights resident and avoid swap "
                         "thrash on this 16GB machine (max recommended working set ~11.8GB)")
    args = ap.parse_args()

    from mlx_lm import load
    import mlx.core as mx
    if args.wired_limit_gb:
        try:
            prev = mx.set_wired_limit(int(args.wired_limit_gb * (1024**3)))
            print(f"  set_wired_limit -> {args.wired_limit_gb:.1f} GB (prev {prev/1024**3:.2f} GB)")
        except Exception as e:
            print(f"  WARNING: set_wired_limit({args.wired_limit_gb}GB) failed: {e}")
    t0 = _now()
    model, tokenizer = load(args.model)
    load_s = _now() - t0

    prompt = load_prompts(args.workload, args.context)

    # Warmup: compile kernels, ramp GPU clocks, warm caches. Discarded, not measured.
    # docs/04 requires "first run discarded or consistent warmup" — this enforces it.
    for _ in range(max(0, args.warmup)):
        run_once(model, tokenizer, prompt, min(args.gen, 64), args.kv_bits,
                 args.kv_group_size, args.quantized_kv_start)

    runs = []
    for i in range(args.runs):
        r = run_once(model, tokenizer, prompt, args.gen, args.kv_bits,
                     args.kv_group_size, args.quantized_kv_start)
        runs.append(r)
        print(f"  run {i+1}/{args.runs}: effective={r['effective_tps']:.2f} tok/s  "
              f"decode={r['decode_tps']:.2f}  ttft={r['ttft_s']:.3f}s  "
              f"prompt_tok={r['prompt_tokens']}  peak_mem={r['peak_mem_gb']}")
        if i < args.runs - 1:
            gc.collect()
            time.sleep(args.cooldown)

    def med(key):
        vals = [x[key] for x in runs if x[key] is not None]
        return statistics.median(vals) if vals else None

    def spread(key):
        vals = [x[key] for x in runs if x[key] is not None]
        if len(vals) < 2:
            return 0.0
        return (max(vals) - min(vals)) / statistics.median(vals)

    model_gb = args.model_gb
    if model_gb is None:
        # try to infer from local dir size
        try:
            if os.path.isdir(args.model):
                tot = 0
                for root, _, files in os.walk(args.model):
                    for fn in files:
                        if fn.endswith((".safetensors", ".gguf", ".npz", ".bin")):
                            tot += os.path.getsize(os.path.join(root, fn))
                model_gb = tot / (1024**3) if tot else None
        except Exception:
            model_gb = None

    eff = med("effective_tps")
    dec = med("decode_tps")
    eff_bw = (model_gb * dec) if (model_gb and dec) else None

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "model_gb": model_gb,
        "context": args.context,
        "gen": args.gen,
        "workload": args.workload,
        "kv_bits": args.kv_bits,
        "kv_group_size": args.kv_group_size,
        "quantized_kv_start": args.quantized_kv_start,
        "warmup": args.warmup,
        "wired_limit_gb": args.wired_limit_gb,
        "label": args.label,
        "runs": runs,
        "load_s": load_s,
        "median_effective_tps": eff,
        "median_decode_tps": dec,
        "median_ttft_s": med("ttft_s"),
        "effective_tps_spread": spread("effective_tps"),
        "median_peak_mem_gb": med("peak_mem_gb"),
        "effective_bandwidth_GBs": eff_bw,
    }

    print("\nSUMMARY")
    print(f"  model: {args.model}  (~{model_gb:.2f} GB)" if model_gb else f"  model: {args.model}")
    print(f"  EFFECTIVE tok/s (headline): {eff:.2f}  (spread {result['effective_tps_spread']*100:.1f}%)")
    print(f"  decode-only tok/s:          {dec:.2f}")
    print(f"  TTFT: {result['median_ttft_s']:.3f}s   peak mem: {result['median_peak_mem_gb']} GB")
    if eff_bw:
        print(f"  effective bandwidth: {eff_bw:.1f} GB/s  (~{eff_bw/100*100:.0f}% of ~100 GB/s ceiling)")
    if result["effective_tps_spread"] > 0.02:
        print("  WARNING: spread > 2% — fix harness noise (headless/cooldown/seed) before trusting deltas.")

    out = args.out or f"results/bench_{int(time.time())}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
