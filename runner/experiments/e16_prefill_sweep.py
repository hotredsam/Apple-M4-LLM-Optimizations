#!/usr/bin/env python3
"""e16 — prefill_step_size sweep (the long-context EFFECTIVE-tok/s lever).

Baseline FINDING 2: at long context, effective tok/s is PREFILL-dominated (8B@8192: TTFT ~47s
dwarfs decode), so the biggest reachable effective win at long ctx is faster prefill.
mlx-lm chunks the prompt in `prefill_step_size` blocks (default 2048). This sweeps that size.

Numerically lossless (just chunk size) => KL=0 by construction, no quality gate needed.

Design: INTERLEAVED rounds — each round runs every candidate size once (same loaded model,
same prompt); repeat R rounds. Common-mode drift hits all sizes within a round ~equally, so
the per-size medians across rounds are comparable despite this machine's contention. Headline
metric = effective tok/s (and TTFT) vs the default 2048.

Usage:
  python runner/experiments/e16_prefill_sweep.py --model <repo> --context 8192 --gen 256 \
     --rounds 4 --sizes 512,1024,2048,4096,8192
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from bench import run_once, load_prompts  # noqa: E402


def resolve(repo):
    return subprocess.check_output(
        [sys.executable, os.path.join(ROOT, "runner", "resolve_model.py"), repo], text=True
    ).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--cooldown", type=float, default=4.0)
    ap.add_argument("--workload", default="rag")
    ap.add_argument("--sizes", default="512,1024,2048,4096,8192")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    mp = resolve(args.model)
    from mlx_lm import load
    model, tokenizer = load(mp)
    prompt = load_prompts(args.workload, args.context)

    # Warmup each size once (compile + clock ramp), discarded.
    for s in sizes:
        run_once(model, tokenizer, prompt, min(args.gen, 48), None, None, None,
                 extra_kwargs={"prefill_step_size": s})

    data = {s: {"eff": [], "ttft": [], "dec": []} for s in sizes}
    for r in range(args.rounds):
        for s in sizes:
            res = run_once(model, tokenizer, prompt, args.gen, None, None, None,
                           extra_kwargs={"prefill_step_size": s})
            data[s]["eff"].append(res["effective_tps"])
            data[s]["ttft"].append(res["ttft_s"])
            data[s]["dec"].append(res["decode_tps"])
            print(f"  round {r+1}/{args.rounds} psize={s:>5}: "
                  f"eff={res['effective_tps']:.2f} ttft={res['ttft_s']:.2f}s "
                  f"dec={res['decode_tps']:.2f}")
            time.sleep(args.cooldown)

    def med(xs):
        return statistics.median(xs) if xs else None

    summary = {s: {"eff": med(data[s]["eff"]), "ttft": med(data[s]["ttft"]),
                   "dec": med(data[s]["dec"])} for s in sizes}
    base = summary.get(2048) or summary[sizes[0]]
    base_eff = base["eff"]

    print("\nE16 PREFILL_STEP_SIZE SWEEP  (ctx %d, gen %d, %d rounds, model %s)"
          % (args.context, args.gen, args.rounds, args.model))
    print("  psize   eff t/s   Δ vs 2048   TTFT s   decode t/s")
    best = None
    for s in sizes:
        d = (summary[s]["eff"] - base_eff) / base_eff * 100 if base_eff else 0
        mark = "  <- default" if s == 2048 else ""
        print(f"  {s:>5}   {summary[s]['eff']:7.2f}   {d:+8.1f}%   "
              f"{summary[s]['ttft']:6.2f}   {summary[s]['dec']:7.2f}{mark}")
        if best is None or summary[s]["eff"] > summary[best]["eff"]:
            best = s
    bd = (summary[best]["eff"] - base_eff) / base_eff * 100 if base_eff else 0
    print(f"  BEST psize={best} (eff {summary[best]['eff']:.2f}, {bd:+.1f}% vs default 2048)")
    print("  NOTE: confirm a non-2048 winner with a PAIRED ab_bench run before keeping:")
    print(f"    python harness/ab_bench.py --model <path> --context {args.context} "
          f"--gen {args.gen} --pairs 10 --workload {args.workload} \\")
    print(f"      --b-extra '{{\"prefill_step_size\": {best}}}' --label e16_psize{best}")

    out = args.out or f"results/e16_{args.model.replace('/','_')}_ctx{args.context}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"model": args.model, "context": args.context, "gen": args.gen,
               "rounds": args.rounds, "summary": summary, "best": best,
               "best_delta_pct_vs_2048": bd}, open(out, "w"), indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
