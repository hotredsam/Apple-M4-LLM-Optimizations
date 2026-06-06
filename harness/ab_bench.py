#!/usr/bin/env python3
"""Paired, interleaved A/B benchmark — detect SMALL decode wins on a noisy shared machine.

Why this exists: this base M4 mini runs a full desktop (Ollama ~3.6GB resident, VMs, Docker)
with saturated swap, so ABSOLUTE effective tok/s drifts 10-30% run-to-run from external
contention (GPU clock throttling, memory-controller sharing, swap pressure). Measuring
A (n runs) then B (n runs) is swamped by that drift — you cannot see a 5% win under 20% noise.

Fix: INTERLEAVE A and B (A,B,A,B,...). Common-mode drift affects neighbouring A and B almost
equally, so it cancels in the PAIRED difference d_i = B_i - A_i. The paired delta resolves
wins far below the absolute spread. We report:
  - median A, median B effective tok/s (and decode-only),
  - median paired delta %,
  - win-rate (fraction of pairs with B>A),
  - a t-like statistic mean(d)/sem(d) (|t|>~2.5 over >=6 pairs ~ real),
so the keep/revert rule can fire on small but CONSISTENT effects.

A and B are two sets of generate-kwargs applied to the SAME loaded model (flag-level
experiments: kv-bits / kv-group-size / quantized-kv-start). For experiments that need
different WEIGHTS, use two processes and the plain bench.py (note the weaker pairing).

Example:
  python harness/ab_bench.py --model <path> --context 8192 --gen 256 --pairs 8 \
     --workload rag --b-kv-bits 8 --b-kv-group-size 64 --label e01_q8
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import run_once, load_prompts  # reuse the exact measurement core


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--pairs", type=int, default=8, help="number of interleaved A,B pairs")
    ap.add_argument("--cooldown", type=float, default=5.0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--workload", default="essay", choices=["chat", "code", "rag", "essay"])
    ap.add_argument("--wired-limit-gb", type=float, default=None, dest="wired_limit_gb")
    # Config A (baseline / current best stack). Defaults = no KV quant.
    ap.add_argument("--a-kv-bits", type=int, default=None, dest="a_kv_bits")
    ap.add_argument("--a-kv-group-size", type=int, default=None, dest="a_kv_group_size")
    ap.add_argument("--a-quantized-kv-start", type=int, default=None, dest="a_quantized_kv_start")
    # Config B (the change under test).
    ap.add_argument("--b-kv-bits", type=int, default=None, dest="b_kv_bits")
    ap.add_argument("--b-kv-group-size", type=int, default=None, dest="b_kv_group_size")
    ap.add_argument("--b-quantized-kv-start", type=int, default=None, dest="b_quantized_kv_start")
    # Arbitrary extra generate kwargs as JSON (e.g. '{"prefill_step_size": 4096}') — lets this
    # tool pair ANY flag-level experiment, not just KV quant.
    ap.add_argument("--a-extra", default=None, help="JSON dict of extra generate kwargs for A")
    ap.add_argument("--b-extra", default=None, help="JSON dict of extra generate kwargs for B")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    a_extra = json.loads(args.a_extra) if args.a_extra else None
    b_extra = json.loads(args.b_extra) if args.b_extra else None

    import mlx.core as mx
    if args.wired_limit_gb:
        try:
            prev = mx.set_wired_limit(int(args.wired_limit_gb * (1024**3)))
            print(f"  set_wired_limit -> {args.wired_limit_gb:.1f} GB (prev {prev/1024**3:.2f} GB)")
        except Exception as e:
            print(f"  WARNING: set_wired_limit failed: {e}")

    from mlx_lm import load
    t0 = time.perf_counter()
    model, tokenizer = load(args.model)
    load_s = time.perf_counter() - t0
    prompt = load_prompts(args.workload, args.context)

    def one(cfg, gen=None):
        return run_once(model, tokenizer, prompt, gen if gen is not None else args.gen,
                        cfg["kv_bits"], cfg["kv_group_size"], cfg["quantized_kv_start"],
                        extra_kwargs=cfg.get("extra"))

    A = {"kv_bits": args.a_kv_bits, "kv_group_size": args.a_kv_group_size,
         "quantized_kv_start": args.a_quantized_kv_start, "extra": a_extra}
    B = {"kv_bits": args.b_kv_bits, "kv_group_size": args.b_kv_group_size,
         "quantized_kv_start": args.b_quantized_kv_start, "extra": b_extra}
    print(f"  A = {A}")
    print(f"  B = {B}")

    # Warmup (compile kernels for BOTH configs, ramp clocks). Discarded.
    # Short gen: the decode kernel is identical regardless of token count.
    for _ in range(max(0, args.warmup)):
        one(A, gen=min(args.gen, 64)); one(B, gen=min(args.gen, 64))

    a_runs, b_runs = [], []
    for i in range(args.pairs):
        ra = one(A)
        time.sleep(args.cooldown)
        rb = one(B)
        a_runs.append(ra); b_runs.append(rb)
        da = (rb["effective_tps"] - ra["effective_tps"]) / ra["effective_tps"] * 100
        print(f"  pair {i+1}/{args.pairs}: A_eff={ra['effective_tps']:.2f} "
              f"B_eff={rb['effective_tps']:.2f}  paired Δ={da:+.1f}%  "
              f"(A_dec={ra['decode_tps']:.1f} B_dec={rb['decode_tps']:.1f})")
        if i < args.pairs - 1:
            gc.collect(); time.sleep(args.cooldown)

    a_eff = [r["effective_tps"] for r in a_runs]
    b_eff = [r["effective_tps"] for r in b_runs]
    a_dec = [r["decode_tps"] for r in a_runs]
    b_dec = [r["decode_tps"] for r in b_runs]
    # Paired relative deltas (effective).
    pdiff = [(b - a) / a * 100 for a, b in zip(a_eff, b_eff)]
    n = len(pdiff)
    mean_d = statistics.mean(pdiff)
    sd_d = statistics.stdev(pdiff) if n > 1 else 0.0  # sample stdev (n-1) for an honest SEM
    sem_d = (sd_d / (n ** 0.5)) if n > 1 else 0.0
    tstat = (mean_d / sem_d) if sem_d > 0 else float("inf")
    winrate = sum(1 for d in pdiff if d > 0) / n
    # Paired relative deltas (decode-only) — the true effect of a decode-side change, since
    # effective is diluted by (unchanged) prefill at long context.
    pdiff_dec = [(b - a) / a * 100 for a, b in zip(a_dec, b_dec) if a]
    nd = len(pdiff_dec)
    mean_dd = statistics.mean(pdiff_dec) if nd else 0.0
    sd_dd = statistics.stdev(pdiff_dec) if nd > 1 else 0.0
    sem_dd = (sd_dd / (nd ** 0.5)) if nd > 1 else 0.0
    tstat_dec = (mean_dd / sem_dd) if sem_dd > 0 else float("inf")
    winrate_dec = (sum(1 for d in pdiff_dec if d > 0) / nd) if nd else 0.0

    def spread(xs):
        xs = [x for x in xs if x is not None]
        return (max(xs) - min(xs)) / statistics.median(xs) if len(xs) > 1 else 0.0

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": args.model, "context": args.context, "gen": args.gen,
        "pairs": n, "workload": args.workload, "label": args.label,
        "wired_limit_gb": args.wired_limit_gb,
        "A": A, "B": B,
        "median_A_effective_tps": med(a_eff), "median_B_effective_tps": med(b_eff),
        "median_A_decode_tps": med(a_dec), "median_B_decode_tps": med(b_dec),
        "median_A_peak_mem_gb": med([r["peak_mem_gb"] for r in a_runs]),
        "median_B_peak_mem_gb": med([r["peak_mem_gb"] for r in b_runs]),
        "A_effective_spread": spread(a_eff), "B_effective_spread": spread(b_eff),
        "paired_delta_pct_each": pdiff,
        "mean_paired_delta_pct": mean_d,
        "sd_paired_delta_pct": sd_d,
        "sem_paired_delta_pct": sem_d,
        "t_stat": tstat,
        "win_rate": winrate,
        "paired_decode_delta_pct_each": pdiff_dec,
        "mean_paired_decode_delta_pct": mean_dd,
        "sem_paired_decode_delta_pct": sem_dd,
        "t_stat_decode": tstat_dec,
        "win_rate_decode": winrate_dec,
        "load_s": load_s,
        "a_runs": a_runs, "b_runs": b_runs,
    }

    print("\nPAIRED A/B SUMMARY")
    print(f"  median effective: A={med(a_eff):.2f}  B={med(b_eff):.2f} tok/s  "
          f"(absolute spreads A={spread(a_eff)*100:.1f}% B={spread(b_eff)*100:.1f}%)")
    print(f"  median decode-only: A={med(a_dec):.2f}  B={med(b_dec):.2f} tok/s")
    print(f"  PAIRED effective Δ: mean {mean_d:+.2f}%  (sd {sd_d:.2f}, sem {sem_d:.2f}, "
          f"t={tstat:.1f}, win-rate {winrate*100:.0f}%, n={n})")
    print(f"  PAIRED decode-only Δ: mean {mean_dd:+.2f}%  (sem {sem_dd:.2f}, "
          f"t={tstat_dec:.1f}, win-rate {winrate_dec*100:.0f}%)  <- true decode-side effect")
    print(f"  peak mem: A={result['median_A_peak_mem_gb']:.2f}  "
          f"B={result['median_B_peak_mem_gb']:.2f} GB")
    verdict = "REAL effect" if (abs(tstat) >= 2.5 and winrate in (0.0, 1.0) or abs(tstat) >= 3) \
        else ("likely real" if abs(tstat) >= 2.5 else "INCONCLUSIVE (within noise)")
    print(f"  paired verdict: {verdict}")

    out = args.out or f"results/tmp/ab_{int(time.time())}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
