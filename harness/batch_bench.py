#!/usr/bin/env python3
"""e21 — batch>1 / parallel-sampling CAPABILITY headroom.

Decode here is dequant/compute-bound, not bandwidth-bound. A batched forward over B streams reads
& dequantizes the shared weights ONCE, so total throughput may rise far above B=1 (batching is
"nearly free" until compute saturates). That's a CAPABILITY win for throughput / best-of-N /
multi-stream within 16 GB — NOT a batch=1 latency win (per-stream latency only drops). This
measures the curve: total tok/s and per-stream tok/s vs batch B.

mlx-lm's stream_generate is single-stream, so this is a minimal batched lockstep greedy decoder
(B copies of the prompt; same shapes the model already supports as [B, T]).

Usage:
  python harness/batch_bench.py --model <path> --context 256 --gen 128 --batches 1,2,4,8 --runs 3
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import load_prompts


def batch_decode(model, prompt_ids, B, gen, prefill_step=512):
    import mlx.core as mx
    from mlx_lm.models import cache as cm
    c = cm.make_prompt_cache(model)
    x = mx.array([list(prompt_ids)] * B)          # [B, T]
    T = x.shape[1]
    t0 = time.perf_counter()
    # prefill all but the last token, chunked
    pos = 0
    while pos < T - 1:
        n = min(prefill_step, (T - 1) - pos)
        model(x[:, pos:pos + n], cache=c)
        mx.eval([cc.state for cc in c])
        pos += n
    # first decode token from the last prompt position
    logits = model(x[:, -1:], cache=c)            # [B, 1, V]
    y = mx.argmax(logits[:, -1, :], axis=-1)      # [B]
    mx.eval(y)
    t_first = time.perf_counter()
    n_steps = 1
    while n_steps < gen:
        logits = model(y[:, None], cache=c)        # [B,1,V]
        y = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(y)
        n_steps += 1
    t_end = time.perf_counter()
    total_tokens = B * n_steps
    decode_tokens = B * (n_steps)                  # tokens produced in the decode window
    return {
        "B": B,
        "total_tokens": total_tokens,
        "wall": t_end - t0,
        "ttft": t_first - t0,
        "total_tps": total_tokens / (t_end - t0),
        "decode_total_tps": decode_tokens / (t_end - t_first) if t_end > t_first else None,
        "per_stream_tps": (total_tokens / (t_end - t0)) / B,
        "peak_gb": (mx.get_peak_memory() / 1024**3) if hasattr(mx, "get_peak_memory") else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=4.0)
    ap.add_argument("--workload", default="essay")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import load
    model, tok = load(args.model)
    prompt = load_prompts(args.workload, args.context)
    pids = tok.encode(prompt)
    batches = [int(b) for b in args.batches.split(",")]

    # warmup each batch size (compile per-shape)
    for B in batches:
        try:
            batch_decode(model, pids, B, 8)
        except Exception as e:
            print(f"  warmup B={B} failed: {e}")

    rows = {}
    base_total = None
    for B in batches:
        runs = []
        ok = True
        for r in range(args.runs):
            try:
                runs.append(batch_decode(model, pids, B, args.gen))
            except Exception as e:
                print(f"  B={B} run failed (likely OOM): {e}"); ok = False; break
            time.sleep(args.cooldown)
        if not ok or not runs:
            print(f"  B={B}: FAILED/OOM"); rows[B] = None; continue
        med_total = statistics.median([x["total_tps"] for x in runs])
        med_decode = statistics.median([x["decode_total_tps"] for x in runs if x["decode_total_tps"]])
        med_per = statistics.median([x["per_stream_tps"] for x in runs])
        peak = statistics.median([x["peak_gb"] for x in runs if x["peak_gb"]])
        rows[B] = {"total_tps": med_total, "decode_total_tps": med_decode,
                   "per_stream_tps": med_per, "peak_gb": peak}
        if base_total is None:
            base_total = med_total
        print(f"  B={B:>2}: total={med_total:6.2f} tok/s  decode_total={med_decode:6.2f}  "
              f"per_stream={med_per:5.2f}  scaling={med_total/base_total:.2f}x  peak={peak:.2f}GB")

    print(f"\nBATCH CAPABILITY SUMMARY  model={args.model.split('/')[-1]} ctx={args.context} gen={args.gen}")
    print("  B | total tok/s | x vs B=1 | per-stream tok/s | peak GB")
    for B in batches:
        rw = rows.get(B)
        if rw:
            print(f"  {B:>2} | {rw['total_tps']:10.2f} | {rw['total_tps']/base_total:6.2f}x | "
                  f"{rw['per_stream_tps']:14.2f} | {rw['peak_gb']:.2f}")
        else:
            print(f"  {B:>2} | OOM/failed")
    out = args.out or f"results/batch_{args.model.replace('/','_')}_ctx{args.context}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"model": args.model, "context": args.context, "gen": args.gen,
               "rows": {str(k): v for k, v in rows.items()}}, open(out, "w"), indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
