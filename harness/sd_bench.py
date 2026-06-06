#!/usr/bin/env python3
"""e15-draft — draft-model speculative decoding, the complement to PLD for OPEN-ENDED workloads.

PLD (prompt-lookup) only helps when the output copies the input (code/doc-edit, RAG-quote). On
open-ended generation (chat/essay) there is nothing to copy, so PLD is ~neutral. A DRAFT MODEL
can propose tokens from scratch, so it's the natural complement — IF the draft is cheap enough
and acceptance high enough to beat its cost on this dequant-bound machine (the catalog predicts
~1.0x for bandwidth-bound; we MEASURE it here since this machine is dequant-bound).

mlx-lm has this natively: stream_generate(..., draft_model=<nn.Module>, num_draft_tokens=K) ->
speculative_generate_step. Draft must share the target's tokenizer (e.g. Llama-3.2-1B drafting
Meta-Llama-3.1-8B). Output is the target model's own greedy decode (lossless in distribution).

Paired interleaved plain-vs-SD (cancels common-mode drift). Headline = EFFECTIVE tok/s.

Usage:
  python harness/sd_bench.py --target <8B repo|path> --draft <1B repo|path> \
     --workload essay --gen 224 --pairs 6 --num-draft 4
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import load_prompts


def run_stream(model, tokenizer, prompt, gen, draft_model=None, num_draft=4):
    """One generation via mlx-lm stream_generate. Returns effective/decode tok/s + acceptance."""
    from mlx_lm import stream_generate
    import mlx.core as mx
    for fn in ("reset_peak_memory",):
        f = getattr(mx, fn, None)
        if f:
            try: f()
            except Exception: pass
    kwargs = dict(max_tokens=gen)
    if draft_model is not None:
        kwargs["draft_model"] = draft_model
        kwargs["num_draft_tokens"] = num_draft
    t0 = time.perf_counter()
    t_first = None
    n = 0
    n_draft = 0
    for resp in stream_generate(model, tokenizer, prompt, **kwargs):
        if t_first is None:
            t_first = time.perf_counter()
        n += 1
        if getattr(resp, "from_draft", False):
            n_draft += 1
    t_end = time.perf_counter()
    return {
        "effective": n / (t_end - t0) if t_end > t0 else None,
        "decode": n / (t_end - t_first) if (t_first and t_end > t_first) else None,
        "ttft": (t_first - t0) if t_first else None,
        "gen": n,
        "accept_frac": (n_draft / n) if n else 0.0,  # fraction of emitted tokens that were accepted drafts
        "peak_gb": (mx.get_peak_memory() / 1024**3) if hasattr(mx, "get_peak_memory") else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--workload", default="essay", choices=["chat","code","rag","essay","edit","doc","longdoc"])
    ap.add_argument("--gen", type=int, default=224)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--cooldown", type=float, default=4.0)
    ap.add_argument("--num-draft", type=int, default=2, dest="num_draft")
    ap.add_argument("--context", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import load
    t0 = time.perf_counter()
    model, tokenizer = load(args.target)
    draft_model, draft_tok = load(args.draft)
    print(f"  loaded target+draft in {time.perf_counter()-t0:.1f}s")
    prompt = load_prompts(args.workload, args.context)

    # warmup both paths
    run_stream(model, tokenizer, prompt, 16)
    run_stream(model, tokenizer, prompt, 16, draft_model=draft_model, num_draft=args.num_draft)

    plain_eff, sd_eff, plain_dec, sd_dec, accs, peaks = [], [], [], [], [], []
    for i in range(args.pairs):
        a = run_stream(model, tokenizer, prompt, args.gen)
        time.sleep(args.cooldown)
        b = run_stream(model, tokenizer, prompt, args.gen, draft_model=draft_model, num_draft=args.num_draft)
        plain_eff.append(a["effective"]); sd_eff.append(b["effective"])
        plain_dec.append(a["decode"]); sd_dec.append(b["decode"])
        accs.append(b["accept_frac"]); peaks.append(b["peak_gb"])
        d = (b["effective"]-a["effective"])/a["effective"]*100
        print(f"  pair {i+1}/{args.pairs}: plain={a['effective']:.2f} SD={b['effective']:.2f} "
              f"Δ={d:+.1f}%  accept_frac={b['accept_frac']*100:.0f}%  peak={b['peak_gb']:.2f}GB")
        gc.collect(); time.sleep(args.cooldown)

    def med(x):
        x=[v for v in x if v is not None]; return statistics.median(x) if x else None
    pdiff=[(b-a)/a*100 for a,b in zip(plain_eff,sd_eff)]
    mean_d=statistics.mean(pdiff); sd_=statistics.stdev(pdiff) if len(pdiff)>1 else 0
    sem=sd_/(len(pdiff)**0.5) if len(pdiff)>1 else 0; t=mean_d/sem if sem else float('inf')
    res={"target":args.target,"draft":args.draft,"workload":args.workload,"num_draft":args.num_draft,
         "median_plain_eff":med(plain_eff),"median_sd_eff":med(sd_eff),
         "median_plain_dec":med(plain_dec),"median_sd_dec":med(sd_dec),
         "speedup_x":(med(sd_eff)/med(plain_eff)) if med(plain_eff) else None,
         "mean_paired_delta_pct":mean_d,"t_stat":t,"median_accept_frac":med(accs),
         "median_peak_gb":med(peaks),"pairs":len(pdiff)}
    print(f"\nSD SUMMARY target={args.target.split('/')[-1]} draft={args.draft.split('/')[-1]} "
          f"workload={args.workload} num_draft={args.num_draft}")
    print(f"  effective: plain={med(plain_eff):.2f} -> SD={med(sd_eff):.2f} = {res['speedup_x']:.2f}x "
          f"(paired Δ {mean_d:+.1f}%, t={t:.1f})")
    print(f"  accept_frac={med(accs)*100:.0f}%  peak={med(peaks):.2f}GB")
    out=args.out or f"results/sd_{args.target.replace('/','_')}_{args.workload}_nd{args.num_draft}.json"
    os.makedirs(os.path.dirname(out),exist_ok=True); json.dump(res,open(out,"w"),indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
