#!/usr/bin/env python3
"""e15-hybrid — single-pass HYBRID speculator: n-gram (PLD) draft when available, else draft-MODEL.

PLD wins on copy-heavy text, draft-SD wins on generate-from-scratch. This unifies them in ONE
decode: at each step propose drafts by n-gram lookup if the trailing n-gram matches the context
(free, PLD), else fall back to a small draft model's proposal (draft-SD). The target verifies in
one forward and accepts the longest greedy-matching prefix (+1 bonus), same as both. Goal:
automatic best-of-both on MIXED responses (e.g. "edit this code AND explain it") without
per-request routing.

Correctness design (validated by the losslessness check vs plain greedy):
- INVARIANT: at each step boundary, BOTH the target cache (tc) and draft cache (dc) hold exactly
  committed[:-1], and cur = committed[-1] (the last committed token, fed as the verify's 1st input).
- LAZY draft cache: on n-gram steps the draft model is NOT run (so PLD stays free on copy-heavy);
  the draft cache falls behind and is caught up (one forward over the missed tokens) only when a
  draft-MODEL proposal is next needed. After a model step, dc is trimmed/extended back to the
  invariant. trim_prompt_cache rolls back rejected drafts in both caches.

Argmax-faithful / lossless in distribution (same accept rule as PLD/SD). num_draft = model-draft
length; n-gram drafts use max_draft.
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
from pld_bench import pld_lookup, plain_generate


def _prefill(model, cache, ids):
    import mlx.core as mx
    y = mx.array(ids)
    while y.size > 1:
        n = min(2048, y.size - 1)
        model(y[:n][None], cache=cache)
        mx.eval([c.state for c in cache])
        y = y[n:]
        mx.clear_cache()
    # cache now holds ids[:-1]


def hybrid_generate(target, draft, prompt_ids, max_tokens, ngram_min, ngram_max, max_draft,
                    num_draft, stop_ids=None, conf_thresh=0.0):
    import mlx.core as mx
    from mlx_lm.models import cache as cm
    tc = cm.make_prompt_cache(target)
    dc = cm.make_prompt_cache(draft)
    if not cm.can_trim_prompt_cache(tc) or not cm.can_trim_prompt_cache(dc):
        raise RuntimeError("caches not trimmable; hybrid unsupported")
    stop = set(stop_ids) if stop_ids else None
    _prefill(target, tc, prompt_ids)   # tc holds prompt[:-1]
    _prefill(draft, dc, prompt_ids)    # dc holds prompt[:-1]
    committed = list(prompt_ids)
    dpos = len(committed) - 1           # number of committed tokens dc has processed (committed[:dpos])
    cur = committed[-1]
    gen_start = len(committed)
    stats = {"ngram_steps": 0, "model_steps": 0, "proposed": 0, "accepted": 0, "forwards": 0,
             "catchup_tokens": 0}
    t0 = time.perf_counter()
    t_first = None

    def argmax_step(model, cache, ids):
        lg = model(mx.array(ids)[None], cache=cache)
        out = mx.argmax(lg[0], axis=-1)
        mx.eval(out)
        return out.tolist()

    while (len(committed) - gen_start) < max_tokens:
        dtoks = pld_lookup(committed, ngram_min, ngram_max, max_draft)
        source = "ngram" if dtoks else "model"
        if source == "model":
            # lazy catch-up: bring dc to committed[:-1]
            miss = committed[dpos: len(committed) - 1]
            if miss:
                import mlx.core as mx2  # local alias ok
                draft(mx.array(miss)[None], cache=dc)
                mx.eval([c.state for c in dc])
                stats["catchup_tokens"] += len(miss)
            dpos = len(committed) - 1
            # propose draft tokens from cur (autoregressive on draft).
            # e20 DYNAMIC draft length: if conf_thresh>0, stop early when the draft model's top
            # probability drops below it (propose more only while confident; cap at num_draft).
            dtoks = []
            y = cur
            for _ in range(num_draft):
                lg = draft(mx.array([y])[None], cache=dc)
                row = lg[0, -1, :]
                y = int(mx.argmax(row).item())
                dtoks.append(y)
                if conf_thresh > 0.0:
                    p = float(mx.max(mx.softmax(row)).item())
                    if p < conf_thresh:
                        break
            # dc has now processed committed[:-1] + [cur] + dtoks[:-1]
        # cap drafts so we don't exceed max_tokens (need room for the +1 bonus)
        room = max_tokens - (len(committed) - gen_start) - 1
        dtoks = dtoks[: max(0, room)]
        # verify: target processes [cur] + dtoks in one forward
        ttoks = argmax_step(target, tc, [cur] + dtoks)
        if t_first is None:
            t_first = time.perf_counter()
        stats["forwards"] += 1
        stats["proposed"] += len(dtoks)
        stats[source + "_steps"] += 1
        # accept longest matching prefix
        n = 0
        for i in range(len(dtoks)):
            if ttoks[i] == dtoks[i]:
                n += 1
            else:
                break
        emitted = ttoks[: n + 1]
        stats["accepted"] += n
        # trim target cache: it holds committed + dtoks; keep committed + dtoks[:n]
        if len(dtoks) - n > 0:
            cm.trim_prompt_cache(tc, len(dtoks) - n)
        prev_len = len(committed)
        committed += emitted
        # restore dc invariant -> committed[:-1]
        if source == "model":
            dc_off = (prev_len - 1) + 1 + (len(dtoks) - 1)  # committed[:-1] + cur + dtoks[:-1]
            # = prev_len + len(dtoks) - 1
            target_off = len(committed) - 1
            if dc_off > target_off:
                cm.trim_prompt_cache(dc, dc_off - target_off)
            elif dc_off < target_off:
                miss2 = committed[dc_off: target_off]
                if miss2:
                    draft(mx.array(miss2)[None], cache=dc)
                    mx.eval([c.state for c in dc])
            dpos = target_off
        # for n-gram steps dc is untouched (dpos stays behind; lazy catch-up handles it later)
        cur = emitted[-1]
        if stop:
            hit = next((j for j, t in enumerate(emitted) if t in stop), None)
            if hit is not None:
                committed = committed[: len(committed) - (len(emitted) - 1 - hit)]
                break
    t_end = time.perf_counter()
    gen = committed[gen_start:][:max_tokens]
    return gen, {
        "ttft": (t_first - t0) if t_first else None,
        "total": t_end - t0,
        "decode": len(gen) / (t_end - t_first) if (t_first and t_end > t_first) else None,
        "effective": len(gen) / (t_end - t0),
        **stats,
        "accept_rate": (stats["accepted"] / stats["proposed"]) if stats["proposed"] else 0.0,
        "tokens_per_forward": len(gen) / stats["forwards"] if stats["forwards"] else 0.0,
    }


def match_prefix_frac(a, b):
    L = min(len(a), len(b))
    if L == 0:
        return 0.0
    for i in range(L):
        if a[i] != b[i]:
            return i / L
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--workload", default="edit",
                    choices=["chat", "code", "rag", "essay", "edit", "doc", "longdoc"])
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--cooldown", type=float, default=3.0)
    ap.add_argument("--ngram-max", type=int, default=3, dest="ngram_max")
    ap.add_argument("--ngram-min", type=int, default=1, dest="ngram_min")
    ap.add_argument("--max-draft", type=int, default=24, dest="max_draft")
    ap.add_argument("--num-draft", type=int, default=2, dest="num_draft")
    ap.add_argument("--conf-thresh", type=float, default=0.0, dest="conf_thresh",
                    help="e20 dynamic draft: stop drafting when draft top-prob < this (0=fixed length)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import load
    target, tok = load(args.target)
    draft, _ = load(args.draft)
    prompt = load_prompts(args.workload, 0)
    pids = tok.encode(prompt)

    # losslessness check vs plain greedy (must match modulo FP)
    pg, _ = plain_generate(target, pids, min(args.gen, 128))
    hg, hs0 = hybrid_generate(target, draft, pids, min(args.gen, 128),
                              args.ngram_min, args.ngram_max, args.max_draft, args.num_draft,
                              conf_thresh=args.conf_thresh)
    mf = match_prefix_frac(pg, hg)
    print(f"  LOSSLESS check (hybrid vs plain greedy): match_prefix={mf:.3f} "
          f"({'OK' if mf >= 0.98 else 'FAIL — cache bug?'})")

    # warmup
    plain_generate(target, pids, 16)
    hybrid_generate(target, draft, pids, 16, args.ngram_min, args.ngram_max, args.max_draft, args.num_draft, conf_thresh=args.conf_thresh)

    pe, he, accs, ng, md, tpf = [], [], [], [], [], []
    for i in range(args.pairs):
        _, ps = plain_generate(target, pids, args.gen)
        time.sleep(args.cooldown)
        hgen, hsx = hybrid_generate(target, draft, pids, args.gen, args.ngram_min,
                                    args.ngram_max, args.max_draft, args.num_draft,
                                    conf_thresh=args.conf_thresh)
        pe.append(ps["effective"]); he.append(hsx["effective"])
        accs.append(hsx["accept_rate"]); tpf.append(hsx["tokens_per_forward"])
        ng.append(hsx["ngram_steps"]); md.append(hsx["model_steps"])
        d = (hsx["effective"] - ps["effective"]) / ps["effective"] * 100
        print(f"  pair {i+1}/{args.pairs}: plain={ps['effective']:.2f} hybrid={hsx['effective']:.2f} "
              f"Δ={d:+.1f}%  ngram_steps={hsx['ngram_steps']} model_steps={hsx['model_steps']} "
              f"tok/fwd={hsx['tokens_per_forward']:.2f}")
        gc.collect(); time.sleep(args.cooldown)

    def med(x):
        x = [v for v in x if v is not None]
        return statistics.median(x) if x else None
    pdiff = [(b - a) / a * 100 for a, b in zip(pe, he)]
    mean_d = statistics.mean(pdiff)
    sd = statistics.stdev(pdiff) if len(pdiff) > 1 else 0
    sem = sd / (len(pdiff) ** 0.5) if len(pdiff) > 1 else 0
    t = mean_d / sem if sem else float("inf")
    res = {"target": args.target, "draft": args.draft, "workload": args.workload,
           "num_draft": args.num_draft, "max_draft": args.max_draft,
           "lossless_match_prefix": mf,
           "median_plain_eff": med(pe), "median_hybrid_eff": med(he),
           "speedup_x": (med(he) / med(pe)) if med(pe) else None,
           "mean_paired_delta_pct": mean_d, "t_stat": t,
           "median_accept_rate": med(accs), "median_tokens_per_forward": med(tpf),
           "median_ngram_steps": med(ng), "median_model_steps": med(md)}
    print(f"\nHYBRID SUMMARY target={args.target.split('/')[-1]} workload={args.workload}")
    print(f"  effective: plain={med(pe):.2f} -> hybrid={med(he):.2f} = {res['speedup_x']:.2f}x "
          f"(paired Δ {mean_d:+.1f}%, t={t:.1f})  lossless={mf:.3f}")
    print(f"  ngram_steps={med(ng):.0f} model_steps={med(md):.0f} tok/fwd={med(tpf):.2f}")
    out = args.out or f"results/hybrid_{args.target.replace('/','_')}_{args.workload}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
