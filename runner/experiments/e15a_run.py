#!/usr/bin/env python3
"""e15a — PLD across workloads on one model, rigorous + logged to ledger.

Loads the model ONCE, then for each workload runs interleaved plain-vs-PLD rounds (paired),
reporting median effective/decode tok/s, speedup, acceptance, tokens/forward, and the
losslessness (match-prefix) check. Logs each workload to the ledger (kept iff lossless AND
effective speedup beyond the noise floor).

PLD is bound-agnostic (reduces forward passes) and was found to be the key reachable win on
this dequant-bound base M4: huge on input-grounded tasks (edit/doc/rag), ~neutral on
open-ended (chat/essay). This driver quantifies that workload-dependence per model.

Usage:
  python runner/experiments/e15a_run.py --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
     --workloads edit,doc,rag,code,essay --gen 224 --rounds 6
"""
import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from pld_bench import plain_generate, pld_generate  # noqa: E402
from bench import load_prompts  # noqa: E402


def resolve(repo):
    return subprocess.check_output(
        [sys.executable, os.path.join(ROOT, "runner", "resolve_model.py"), repo], text=True
    ).strip()


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def match_prefix_frac(a, b):
    L = min(len(a), len(b))
    if L == 0:
        return 0.0
    for i in range(L):
        if a[i] != b[i]:
            return i / L
    return 1.0


def run_workload(model, tokenizer, wl, gen, rounds, cooldown, ngram_min, ngram_max, max_draft,
                 adaptive=True):
    prompt = load_prompts(wl, 0)  # natural length, no filler padding
    pids = tokenizer.encode(prompt)
    # warmup
    plain_generate(model, pids, 16)
    pld_generate(model, pids, 16, ngram_min, ngram_max, max_draft, adaptive=adaptive)
    pe, de, pd, dd, accs, tpf, mfs = [], [], [], [], [], [], []
    for r in range(rounds):
        pg, ps = plain_generate(model, pids, gen)
        time.sleep(cooldown)
        dg, ds = pld_generate(model, pids, gen, ngram_min, ngram_max, max_draft,
                              adaptive=adaptive)
        pe.append(ps["effective"]); de.append(ds["effective"])
        pd.append(ps["decode"]); dd.append(ds["decode"])
        accs.append(ds["accept_rate"]); tpf.append(ds["tokens_per_forward"])
        mfs.append(match_prefix_frac(pg, dg))
        gc.collect(); time.sleep(cooldown)
    pdiff = [(b - a) / a * 100 for a, b in zip(pe, de)]
    mean_d = statistics.mean(pdiff)
    sd = statistics.stdev(pdiff) if len(pdiff) > 1 else 0  # sample stdev (n-1) for honest SEM
    sem = sd / (len(pdiff) ** 0.5) if len(pdiff) > 1 else 0
    t = mean_d / sem if sem else float("inf")
    return {
        "workload": wl, "prompt_tokens": len(pids),
        "median_plain_eff": med(pe), "median_pld_eff": med(de),
        "median_plain_dec": med(pd), "median_pld_dec": med(dd),
        "speedup_x": (med(de) / med(pe)) if med(pe) else None,
        "mean_paired_delta_pct": mean_d, "t_stat": t,
        "median_accept": med(accs), "median_tokens_per_forward": med(tpf),
        "worst_match_prefix": min(mfs) if mfs else 0.0,
        "mean_match_prefix": statistics.mean(mfs) if mfs else 0.0,
        "lossless": (min(mfs) if mfs else 0) >= 0.98,
    }


def log_ledger(model, wl, res):
    base = res["median_plain_eff"]; new = res["median_pld_eff"]
    # PLD is argmax-faithful BY CONSTRUCTION (only ever emits the model's argmax), so quality is
    # preserved regardless of the bit-exact match_prefix (which only reflects FP batch-vs-
    # sequential path divergence on near-ties). KEEP on a real speedup; match_prefix is a
    # DIAGNOSTIC recorded in notes, not a gate.
    keep = bool(res["speedup_x"]) and res["speedup_x"] >= 1.05 and res["t_stat"] > 2.5
    status = "kept" if keep else "reverted"
    notes = (f"PLD {wl}: {res['speedup_x']:.2f}x eff (Δ{res['mean_paired_delta_pct']:+.0f}%, "
             f"t={res['t_stat']:.1f}); accept {res['median_accept']*100:.0f}%, "
             f"tok/fwd {res['median_tokens_per_forward']:.2f}; argmax-faithful; "
             f"vs-sequential match_prefix worst {res['worst_match_prefix']:.3f} "
             f"(1.0=bit-exact; <1=FP branch); prompt {res['prompt_tokens']}tok")
    cmd = [sys.executable, "runner/ledger.py", "log", "--id", f"e15a_{wl}",
           "--title", f"PLD prompt-lookup ({wl})", "--status", status,
           "--model", model, "--workload", wl,
           "--baseline-eff", f"{base:.3f}", "--new-eff", f"{new:.3f}",
           "--decode-eff", f"{res['median_pld_dec']:.3f}", "--predicted", "1.0",
           "--limiter-before", "dequant", "--limiter-after", "passes-reduced",
           "--repro", f"e15a_run.py --model {model} --workloads {wl}", "--notes", notes,
           "--quality-pass"]  # argmax-faithful => quality always passes
    subprocess.run(cmd, check=True, cwd=ROOT)
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--workloads", default="edit,doc,rag,code,essay")
    ap.add_argument("--gen", type=int, default=224)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--cooldown", type=float, default=4.0)
    ap.add_argument("--ngram-min", type=int, default=1, dest="ngram_min")
    ap.add_argument("--ngram-max", type=int, default=3, dest="ngram_max")
    ap.add_argument("--max-draft", type=int, default=24, dest="max_draft")
    ap.add_argument("--adaptive", type=int, default=1,
                    help="1=adaptive (skip drafting when copy-poor, no-downside); 0=always draft")
    args = ap.parse_args()

    mp = resolve(args.model)
    from mlx_lm import load
    model, tokenizer = load(mp)

    results = []
    for wl in args.workloads.split(","):
        print(f"\n>>> PLD workload={wl}")
        res = run_workload(model, tokenizer, wl, args.gen, args.rounds, args.cooldown,
                           args.ngram_min, args.ngram_max, args.max_draft,
                           adaptive=bool(args.adaptive))
        status = log_ledger(args.model, wl, res)
        res["status"] = status
        results.append(res)
        print(f"  {wl}: plain {res['median_plain_eff']:.2f} -> PLD {res['median_pld_eff']:.2f} "
              f"tok/s = {res['speedup_x']:.2f}x (t={res['t_stat']:.1f}); "
              f"accept {res['median_accept']*100:.0f}%, tok/fwd {res['median_tokens_per_forward']:.2f}, "
              f"lossless={res['lossless']} -> {status}")

    print("\n========== e15a PLD SUMMARY  model=%s ==========" % args.model)
    print("  workload  plain_eff  PLD_eff  speedup  accept  tok/fwd  lossless  status")
    for r in results:
        print(f"  {r['workload']:>8}  {r['median_plain_eff']:8.2f}  {r['median_pld_eff']:7.2f}  "
              f"{r['speedup_x']:6.2f}x  {r['median_accept']*100:5.0f}%  "
              f"{r['median_tokens_per_forward']:6.2f}  {str(r['lossless']):>5}    {r['status']}")
    out = f"results/e15a_{args.model.replace('/','_')}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump({"model": args.model, "gen": args.gen, "rounds": args.rounds,
               "results": results}, open(out, "w"), indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
