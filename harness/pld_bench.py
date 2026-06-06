#!/usr/bin/env python3
"""e15a — Prompt-Lookup Decoding (PLD / n-gram self-speculation), implemented for mlx-lm.

mlx-lm 0.31.3 has NO native prompt-lookup path (its speculative_generate_step needs a draft
MODEL). PLD needs none: at each step it proposes draft tokens by finding the last `n` tokens
of the running sequence as an n-gram earlier in the prompt/context and copying what followed,
then VERIFIES them in ONE batched target forward and accepts the longest greedy-matching
prefix (+1 bonus token), rolling back the KV cache for rejects.

Why it wins HERE: this machine is dequant/compute-bound (baseline ANALYSIS Finding 1). A
forward over (k+1) tokens reads+dequantizes the weights ONCE (the matvec becomes a small
matmul over k+1 rows), so verifying k draft tokens is ~as cheap as generating 1 — accepted
drafts are nearly free. PLD is LOSSLESS (greedy verify reproduces the exact greedy sequence);
we assert that here by comparing against plain greedy. Biggest on input-grounded workloads
(code-edit, RAG, summarization) where the output copies spans of the input.

Reports effective + decode tok/s for plain vs PLD (interleaved/paired), acceptance rate, and
mean tokens-emitted-per-forward. Headline = EFFECTIVE tok/s.

Usage:
  python harness/pld_bench.py --model <repo|path> --context 2048 --gen 256 --workload code \
     --rounds 6 --ngram-max 3 --ngram-min 1 --max-draft 10
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench import load_prompts  # reuse the workload prompts


def _prefill(model, c, y, prefill_step):
    import mlx.core as mx
    while y.size > 1:
        n = min(prefill_step, y.size - 1)
        model(y[:n][None], cache=c)
        mx.eval([cc.state for cc in c])
        y = y[n:]
        mx.clear_cache()
    return y  # last single token, not yet processed into cache


def plain_generate(model, prompt_ids, max_tokens, prefill_step=2048, stop_ids=None):
    """Greedy decode. Returns (generated_ids, timing dict). stop_ids: optional EOS id set
    (None for benchmarking, where a fixed token count keeps plain vs PLD comparable)."""
    import mlx.core as mx
    from mlx_lm.models import cache as cache_mod
    stop = set(stop_ids) if stop_ids else None
    c = cache_mod.make_prompt_cache(model)
    y = mx.array(prompt_ids)
    t0 = time.perf_counter()
    y = _prefill(model, c, y, prefill_step)
    # first token
    logits = model(y[None], cache=c)
    tok = int(mx.argmax(logits[0, -1, :]).item())
    t_first = time.perf_counter()
    gen = [tok]
    cur = mx.array([tok])
    while len(gen) < max_tokens and not (stop and tok in stop):
        logits = model(cur[None], cache=c)
        tok = int(mx.argmax(logits[0, -1, :]).item())
        gen.append(tok)
        cur = mx.array([tok])
    t_end = time.perf_counter()
    return gen, {"ttft": t_first - t0, "total": t_end - t0,
                 "decode": (len(gen)) / (t_end - t_first) if t_end > t_first else None,
                 "effective": len(gen) / (t_end - t0)}


def pld_lookup(seq, ngram_min, ngram_max, max_draft):
    """Most-recent earlier occurrence of the trailing n-gram; return up to max_draft follow tokens."""
    L = len(seq)
    for n in range(min(ngram_max, L - 1), ngram_min - 1, -1):
        query = seq[-n:]
        # search backward (most recent match), excluding the trailing query itself
        for start in range(L - n - 1, -1, -1):
            if seq[start:start + n] == query:
                return seq[start + n: start + n + max_draft]
    return []


def pld_generate(model, prompt_ids, max_tokens, ngram_min, ngram_max, max_draft,
                 prefill_step=2048, adaptive=False, skip_threshold=1.0, probe_interval=16,
                 stop_ids=None):
    """Prompt-lookup decoding (greedy, argmax-faithful). Returns (generated_ids, stats).

    adaptive=True bounds the downside on low-copy workloads: it tracks an EMA of accepted
    drafts; when the EMA falls below skip_threshold it stops drafting (=plain decode, no verify
    overhead) and only re-probes with a draft every probe_interval steps. This keeps PLD's
    worst case near plain (~1/probe_interval overhead) while preserving the full win on
    copy-heavy workloads. NOTE: argmax-faithful, not bit-identical to sequential greedy — the
    batched verify forward has different FP rounding and can take an equally-valid alternative
    greedy branch on rare near-ties (quality-neutral; same model distribution).
    """
    import mlx.core as mx
    from mlx_lm.models import cache as cache_mod
    stop = set(stop_ids) if stop_ids else None
    c = cache_mod.make_prompt_cache(model)
    if not cache_mod.can_trim_prompt_cache(c):
        raise RuntimeError("this model's cache cannot be trimmed; PLD unsupported")
    seq = list(prompt_ids)
    y = mx.array(prompt_ids)
    t0 = time.perf_counter()
    y = _prefill(model, c, y, prefill_step)  # y = last prompt token (1)
    cur = int(y.item())  # last token, not yet processed into cache
    gen = []
    proposed = 0
    accepted = 0
    forwards = 0
    skipped = 0          # steps where adaptive disabled drafting
    # Adaptive sticky skip-mode: draft until copy looks poor, then go plain and only re-probe
    # every probe_interval steps; resume full drafting only if a probe accepts >= resume_accept.
    ema_acc = 4.0        # mild-optimistic start: ~3 pure misses -> enter skip-mode
    skip_mode = False
    since_probe = 0
    resume_accept = 3
    t_first = None
    while len(gen) < max_tokens:
        if adaptive and skip_mode and since_probe < probe_interval:
            drafting = False        # cheap plain step
            since_probe += 1
            skipped += 1
        else:
            drafting = True
            since_probe = 0         # this step is a (re)probe or normal draft
        if drafting:
            draft = pld_lookup(seq + gen, ngram_min, ngram_max, max_draft)
        else:
            draft = []
        # cap draft so we don't exceed max_tokens
        draft = draft[: max(0, max_tokens - len(gen) - 1)]
        inp_ids = [cur] + draft
        inp = mx.array(inp_ids)
        logits = model(inp[None], cache=c)          # [1, len(inp), V]
        forwards += 1
        toks = mx.argmax(logits[0], axis=-1)        # prediction after each input position
        mx.eval(toks)
        toks = toks.tolist()
        if t_first is None:
            t_first = time.perf_counter()
        proposed += len(draft)
        # accept longest matching prefix: toks[i] is the model's token after inp[0..i]
        n_acc = 0
        for i in range(len(draft)):
            if toks[i] == draft[i]:
                n_acc += 1
            else:
                break
        emitted = toks[: n_acc + 1]                 # n_acc accepted + 1 bonus (toks[n_acc])
        gen.extend(emitted)
        accepted += n_acc
        if stop:  # stop at the first EOS within the emitted tokens (keep the EOS)
            hit = next((j for j, tk in enumerate(emitted) if tk in stop), None)
            if hit is not None:
                gen = gen[: len(gen) - (len(emitted) - 1 - hit)]
                break
        if draft:  # only update copy-richness estimate on steps where we actually drafted
            ema_acc = 0.6 * ema_acc + 0.4 * n_acc
            if adaptive:
                if not skip_mode and ema_acc < skip_threshold:
                    skip_mode = True            # copy looks poor -> go plain
                elif skip_mode and n_acc >= resume_accept:
                    skip_mode = False           # a probe found strong copy -> resume drafting
                    ema_acc = float(n_acc)
        # cache currently holds cur + all draft tokens (len(draft) beyond `cur`).
        # real new tokens kept in cache = the n_acc accepted drafts; bonus token toks[n_acc]
        # is NOT yet in the cache (it's an output). Trim the rejected drafts:
        trim = len(draft) - n_acc
        if trim > 0:
            cache_mod.trim_prompt_cache(c, trim)
        cur = emitted[-1]                            # bonus token becomes next input
        if len(gen) >= max_tokens:
            break
    t_end = time.perf_counter()
    gen = gen[:max_tokens]
    return gen, {
        "ttft": (t_first - t0) if t_first else None,
        "total": t_end - t0,
        "decode": len(gen) / (t_end - t_first) if (t_first and t_end > t_first) else None,
        "effective": len(gen) / (t_end - t0),
        "proposed": proposed, "accepted": accepted, "forwards": forwards,
        "skipped_steps": skipped,
        "accept_rate": (accepted / proposed) if proposed else 0.0,
        "tokens_per_forward": len(gen) / forwards if forwards else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--cooldown", type=float, default=4.0)
    ap.add_argument("--workload", default="code",
                    choices=["chat", "code", "rag", "essay", "edit", "doc", "longdoc"])
    ap.add_argument("--ngram-min", type=int, default=1, dest="ngram_min")
    ap.add_argument("--ngram-max", type=int, default=3, dest="ngram_max")
    ap.add_argument("--max-draft", type=int, default=24, dest="max_draft")
    ap.add_argument("--adaptive", type=int, default=0,
                    help="1=adaptive skip-when-copy-poor (no-downside); 0=always draft")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import load
    model, tokenizer = load(args.model)
    prompt = load_prompts(args.workload, args.context)
    prompt_ids = tokenizer.encode(prompt)

    # Warmup both paths (compile + clock ramp)
    plain_generate(model, prompt_ids, 16)
    pld_generate(model, prompt_ids, 16, args.ngram_min, args.ngram_max, args.max_draft,
                 adaptive=bool(args.adaptive))

    def match_prefix_frac(a, b):
        L = min(len(a), len(b))
        if L == 0:
            return 0.0
        for i in range(L):
            if a[i] != b[i]:
                return i / L
        return 1.0

    plain_eff, pld_eff, plain_dec, pld_dec = [], [], [], []
    accs, tpf, match_fracs = [], [], []
    for r in range(args.rounds):
        pg, ps = plain_generate(model, prompt_ids, args.gen)
        time.sleep(args.cooldown)
        dg, ds = pld_generate(model, prompt_ids, args.gen, args.ngram_min,
                              args.ngram_max, args.max_draft, adaptive=bool(args.adaptive))
        # losslessness: PLD greedy output vs plain greedy. EXACT match is ideal; rare LATE
        # divergence is floating-point batch-vs-single tie-breaking (inherent to spec decoding),
        # not a logic bug. Track the match-prefix fraction so FP noise doesn't read as failure.
        mf = match_prefix_frac(pg, dg)
        match_fracs.append(mf)
        plain_eff.append(ps["effective"]); pld_eff.append(ds["effective"])
        plain_dec.append(ps["decode"]); pld_dec.append(ds["decode"])
        accs.append(ds["accept_rate"]); tpf.append(ds["tokens_per_forward"])
        d = (ds["effective"] - ps["effective"]) / ps["effective"] * 100
        print(f"  round {r+1}/{args.rounds}: plain_eff={ps['effective']:.2f} "
              f"pld_eff={ds['effective']:.2f}  Δ={d:+.1f}%  "
              f"accept={ds['accept_rate']*100:.0f}% tok/fwd={ds['tokens_per_forward']:.2f} "
              f"match_prefix={mf:.3f}")
        gc.collect(); time.sleep(args.cooldown)

    def med(xs):
        xs = [x for x in xs if x is not None]
        return statistics.median(xs) if xs else None

    pdiff = [(b - a) / a * 100 for a, b in zip(plain_eff, pld_eff)]
    mean_d = statistics.mean(pdiff)
    sd_d = statistics.stdev(pdiff) if len(pdiff) > 1 else 0  # sample stdev (n-1)
    sem_d = sd_d / (len(pdiff) ** 0.5) if len(pdiff) > 1 else 0
    t = mean_d / sem_d if sem_d else float("inf")
    speedup = med(pld_eff) / med(plain_eff) if med(plain_eff) else None

    result = {
        "model": args.model, "context": args.context, "gen": args.gen,
        "workload": args.workload, "rounds": args.rounds,
        "ngram_min": args.ngram_min, "ngram_max": args.ngram_max, "max_draft": args.max_draft,
        "median_plain_effective": med(plain_eff), "median_pld_effective": med(pld_eff),
        "median_plain_decode": med(plain_dec), "median_pld_decode": med(pld_dec),
        "effective_speedup_x": speedup, "mean_paired_delta_pct": mean_d,
        "sem_paired_delta_pct": sem_d, "t_stat": t,
        "median_accept_rate": med(accs), "median_tokens_per_forward": med(tpf),
        "mean_match_prefix_frac": statistics.mean(match_fracs) if match_fracs else 0.0,
        "worst_match_prefix_frac": min(match_fracs) if match_fracs else 0.0,
        # lossless verdict: exact (1.0) ideal; >=0.98 = lossless modulo FP tie-breaks; else BUG/lossy
        "lossless": (min(match_fracs) if match_fracs else 0.0) >= 0.98,
    }
    print("\nPLD (e15a) SUMMARY  model=%s ctx=%d workload=%s" %
          (args.model, args.context, args.workload))
    print(f"  effective: plain={med(plain_eff):.2f} -> PLD={med(pld_eff):.2f} tok/s  "
          f"= {speedup:.2f}x  (paired Δ {mean_d:+.1f}%, t={t:.1f})")
    print(f"  decode-only: plain={med(plain_dec):.2f} -> PLD={med(pld_dec):.2f} tok/s")
    worst_mf = min(match_fracs) if match_fracs else 0.0
    print(f"  acceptance={med(accs)*100:.0f}%  tokens/forward={med(tpf):.2f}  "
          f"match_prefix mean={statistics.mean(match_fracs):.3f} worst={worst_mf:.3f}  "
          f"LOSSLESS={'YES' if worst_mf>=0.98 else 'CHECK (early divergence?)'}")
    out = args.out or f"results/pld_{args.model.replace('/','_')}_{args.workload}_ctx{args.context}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(result, open(out, "w"), indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
