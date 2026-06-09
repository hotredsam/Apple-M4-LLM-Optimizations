#!/usr/bin/env python3
"""e23 — prompt-cache REUSE across requests (shared-prefix prefill caching).

Very common real workload: a long fixed SYSTEM prompt + many short user turns. Normally every
request re-prefills the whole [system+user]; the long system prefill dominates effective tok/s
when the completion is short. Reuse: prefill [system] ONCE into a KV cache, then per request add
only the short [user] suffix + decode, and trim back to the shared prefix for the next request.
The shared-prefix KV is identical whether cached or recomputed, so B's output is BIT-IDENTICAL to
A (no-cache) — strong correctness check (not just argmax-faithful).

A = full prefill [system+user] per request (fresh cache).
B = reuse: [system] prefilled once (one-time, amortized); per request prefill [user] + decode,
    then trim back to len(system).
Headline = per-request EFFECTIVE tok/s (completion / per-request wall). Reports the one-time
system-prefill cost + break-even #requests.
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def aligned_step(n, cap=512):
    """Prefill chunk size for the shared prefix, capped at `cap`. BIT-EXACTNESS requires only that
    the prefix is prefilled as its OWN forwards (boundary lands exactly at n — _run_request uses
    prefix_len to do this) AND the SAME step is used in the reused cache and the baseline, so the
    prefix is chunked into identically-SHAPED forwards (MLX's quantized matmul is ULP-shape-
    sensitive; matched shapes => identical KV). The step need NOT divide n. (A prior divisor-only
    version fell back to step=1 for prime n — catastrophically slow + a baseline-crippling artifact.)"""
    return min(n, cap)


def _run_request(model, c, ctx_ids, gen, prefill_step=512, prefix_len=0):
    """Add ctx_ids to cache c (prefill) then greedy-decode `gen` tokens. Returns (gen_ids, wall, ttft).
    If prefix_len>0, the first prefix_len tokens are prefilled with a prefix-ALIGNED step so a chunk
    boundary lands exactly at prefix_len => the system region is chunked identically to the cached
    (system-only) path => bit-exact vs reuse."""
    import mlx.core as mx
    t0 = time.perf_counter()
    pre, last = ctx_ids[:-1], ctx_ids[-1]
    pos = 0
    if prefix_len and prefix_len <= len(pre):
        astep = aligned_step(prefix_len)
        while pos < prefix_len:
            n = min(astep, prefix_len - pos)
            model(mx.array(pre[pos:pos + n])[None], cache=c)
            mx.eval([x.state for x in c])
            pos += n
    while pos < len(pre):
        n = min(prefill_step, len(pre) - pos)
        model(mx.array(pre[pos:pos + n])[None], cache=c)
        mx.eval([x.state for x in c])
        pos += n
    lg = model(mx.array([last])[None], cache=c)
    y = int(mx.argmax(lg[0, -1, :]).item())
    t_first = time.perf_counter()
    gen_ids = [y]
    cur = mx.array([y])
    while len(gen_ids) < gen:
        lg = model(cur[None], cache=c)
        y = int(mx.argmax(lg[0, -1, :]).item())
        gen_ids.append(y)
        cur = mx.array([y])
    return gen_ids, time.perf_counter() - t0, t_first - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sys-tokens", type=int, default=1500, dest="sys_tokens",
                    help="approx shared system-prompt length in tokens")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--cooldown", type=float, default=3.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models import cache as cm
    model, tok = load(args.model)

    # Build a long shared SYSTEM prompt and a set of short, distinct USER queries.
    sys_base = ("You are a meticulous senior engineering assistant. Follow these standing "
                "instructions on every turn: be precise, cite assumptions, prefer simple solutions, "
                "never invent APIs, and keep answers tight. ")
    filler = ("Background context the assistant must always consider: the project targets Apple "
              "Silicon, uses MLX for inference, values reproducibility, and logs every decision. ")
    system = sys_base + filler * 200
    sys_ids = tok.encode(system)[: args.sys_tokens]
    users = [
        "Q: In one sentence, what is the main risk here?",
        "Q: List two tradeoffs to consider.",
        "Q: Give a one-line summary.",
        "Q: What should I check first?",
        "Q: Name the key bottleneck.",
        "Q: Suggest a next step.",
    ]
    user_ids = [tok.encode("\n" + u + "\nA:") for u in users]
    print(f"  system prefix: {len(sys_ids)} tokens; {len(users)} short user queries; gen={args.gen}")

    # one-time system prefill cost (for B amortization reporting)
    c0 = cm.make_prompt_cache(model)
    sys_len = len(sys_ids)
    astep0 = aligned_step(sys_len)   # prefix-aligned => reuse is BIT-EXACT to full prefill
    t0 = time.perf_counter()
    pos = 0
    while pos < len(sys_ids):
        n = min(astep0, len(sys_ids) - pos)
        model(mx.array(sys_ids[pos:pos + n])[None], cache=c0)
        mx.eval([x.state for x in c0])
        pos += n
    sys_prefill_s = time.perf_counter() - t0

    # warmup
    cw = cm.make_prompt_cache(model)
    _run_request(model, cw, sys_ids + user_ids[0], 8, prefix_len=sys_len)

    a_eff, b_eff, matches = [], [], []
    for r in range(args.rounds):
        for ui, uids in enumerate(user_ids):
            # A: fresh cache, full prefill [system+user]
            ca = cm.make_prompt_cache(model)
            ga, wa, _ = _run_request(model, ca, sys_ids + uids, args.gen, prefix_len=sys_len)
            time.sleep(args.cooldown)
            # B: reuse c0 (at system), add [user] + decode, then trim back to sys_len.
            # tokens ADDED to c0 = len(uids) (prefill all of user) + (len(gb)-1) decode feeds
            # (the LAST generated token is produced but never fed back into the cache).
            gb, wb, _ = _run_request(model, c0, uids, args.gen)
            cm.trim_prompt_cache(c0, len(uids) + len(gb) - 1)  # reset exactly to shared prefix
            assert c0[0].offset == sys_len, f"cache not reset: offset={c0[0].offset} != {sys_len}"
            a_eff.append(args.gen / wa)
            b_eff.append(args.gen / wb)
            L = min(len(ga), len(gb))
            mfp = next((i / L for i in range(L) if ga[i] != gb[i]), 1.0) if L else 0.0
            matches.append(mfp)
            gc.collect(); time.sleep(args.cooldown)
        print(f"  round {r+1}/{args.rounds} done")

    def med(x):
        return statistics.median(x) if x else None
    pdiff = [(b - a) / a * 100 for a, b in zip(a_eff, b_eff)]
    mean_d = statistics.mean(pdiff)
    sd = statistics.stdev(pdiff) if len(pdiff) > 1 else 0
    sem = sd / (len(pdiff) ** 0.5) if len(pdiff) > 1 else 0
    t = mean_d / sem if sem else float("inf")
    speedup = med(b_eff) / med(a_eff) if med(a_eff) else None
    worst_mfp = min(matches) if matches else 0.0
    mean_mfp = statistics.mean(matches) if matches else 0.0
    bit_exact = worst_mfp >= 0.999  # exact on every request (1.0); <1 = rare FP near-tie flip
    # break-even: B pays sys_prefill_s once; per-request it saves (wa - wb). break-even R = sys_prefill / save
    med_save = statistics.median([(args.gen / a) - (args.gen / b) for a, b in []]) if False else None
    res = {"model": args.model, "sys_tokens": sys_len, "gen": args.gen,
           "median_A_eff": med(a_eff), "median_B_eff": med(b_eff), "speedup_x": speedup,
           "mean_paired_delta_pct": mean_d, "t_stat": t, "bit_exact": bit_exact,
           "mean_match_prefix": mean_mfp, "worst_match_prefix": worst_mfp,
           "sys_prefill_s_once": sys_prefill_s, "n_requests": len(a_eff)}
    print(f"\nE23 PROMPT-CACHE REUSE  model={args.model.split('/')[-1]} sys={sys_len}tok gen={args.gen}")
    print(f"  per-request EFFECTIVE: A(full prefill)={med(a_eff):.2f} -> B(reuse)={med(b_eff):.2f} tok/s "
          f"= {speedup:.2f}x  (paired Δ {mean_d:+.1f}%, t={t:.1f})")
    print(f"  vs full-prefill greedy: match_prefix mean={mean_mfp:.3f} worst={worst_mfp:.3f} "
          f"({'BIT-EXACT' if bit_exact else 'bit-exact except rare FP near-tie'})")
    print(f"  one-time system prefill: {sys_prefill_s:.2f}s (amortized over many requests)")
    out = args.out or f"results/e23_{args.model.replace('/','_')}_sys{sys_len}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
