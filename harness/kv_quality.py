#!/usr/bin/env python3
"""End-to-end quality gate for KV-cache quantization (and other generation-path changes).

WHY a separate gate: harness/quality.py compares candidate vs reference *weights* via a
single forward pass — it never builds a KV cache, so it CANNOT see the effect of --kv-bits.
KV-quant quality must be judged from actual decoding with the quantized cache.

Method (deterministic, public-API only): greedy-decode (temp 0) the SAME prompts twice from
the SAME model — config A (e.g. full-precision KV) and config B (e.g. q8 KV) — and compare
the produced token sequences. A near-lossless change keeps the greedy paths identical for a
long prefix; a damaging one diverges early.

Metrics per prompt:
  - first_divergence: index of the first differing token (L = identical the whole way).
  - match_prefix_frac: first_divergence / L  (the honest "how far until they differ").
Aggregate:
  - mean match_prefix_frac across prompts, and the worst case.
Decision (suggested): q8 should give mean match_prefix_frac ~1.0 (near-lossless). For q4,
keep only if it stays high; if it diverges early it is a fast/lossy profile, not lossless.

Usage:
  python harness/kv_quality.py --model <path> --gen 128 \
     --a-kv-bits 0 --b-kv-bits 8 --b-kv-group-size 64
  (--a-kv-bits 0 / omitted = full-precision KV cache)
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality import load_prompts  # reuse the same prompt set


def greedy_tokens(model, tokenizer, prompt, gen, kv_bits, kv_group_size):
    """Greedy-decode `gen` tokens, return the list of generated token ids."""
    from mlx_lm import stream_generate
    # Force greedy. Try the modern sampler API, fall back to temp kwarg, then default.
    kwargs = dict(max_tokens=gen)
    if kv_bits:
        kwargs["kv_bits"] = kv_bits
        if kv_group_size:
            kwargs["kv_group_size"] = kv_group_size
    sampler = None
    try:
        from mlx_lm.sample_utils import make_sampler
        sampler = make_sampler(temp=0.0)
    except Exception:
        pass
    ids = []
    def _run(extra):
        out = []
        for resp in stream_generate(model, tokenizer, prompt, **{**kwargs, **extra}):
            tok = getattr(resp, "token", None)
            if tok is None:
                # some versions expose .text only; fall back to encoding the piece
                tok = resp
            out.append(int(tok) if isinstance(tok, int) else tok)
        return out
    # Require greedy (temp 0). Do NOT silently fall back to default (possibly stochastic)
    # sampling — that would compare two random runs and void the lossless gate.
    for extra in ([{"sampler": sampler}] if sampler else []) + [{"temp": 0.0}]:
        try:
            return _run(extra)
        except TypeError:
            continue
    raise RuntimeError("kv_quality requires greedy decoding but neither a sampler nor temp=0 "
                       "kwarg was accepted by this mlx-lm; refusing to fall back to default sampling")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--max-prompts", type=int, default=4)
    ap.add_argument("--a-kv-bits", type=int, default=0, dest="a_kv_bits")
    ap.add_argument("--a-kv-group-size", type=int, default=None, dest="a_kv_group_size")
    ap.add_argument("--b-kv-bits", type=int, default=8, dest="b_kv_bits")
    ap.add_argument("--b-kv-group-size", type=int, default=64, dest="b_kv_group_size")
    ap.add_argument("--threshold", type=float, default=0.98,
                    help="min mean match_prefix_frac to PASS (lossless-ish)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import load
    model, tokenizer = load(args.model)
    prompts = load_prompts(args.max_prompts)

    per = []
    for p in prompts:
        a = greedy_tokens(model, tokenizer, p, args.gen,
                          args.a_kv_bits or None, args.a_kv_group_size)
        b = greedy_tokens(model, tokenizer, p, args.gen,
                          args.b_kv_bits or None, args.b_kv_group_size)
        L = min(len(a), len(b))
        if L == 0:
            continue
        div = L
        for i in range(L):
            if a[i] != b[i]:
                div = i
                break
        per.append({"len": L, "first_divergence": div, "match_prefix_frac": div / L})
        print(f"  prompt: L={L}  first_divergence={div}  match_prefix_frac={div/L:.3f}")

    if not per:
        print("ERROR: no tokens generated."); sys.exit(3)
    mean_frac = sum(x["match_prefix_frac"] for x in per) / len(per)
    worst = min(x["match_prefix_frac"] for x in per)
    passed = mean_frac >= args.threshold

    result = {
        "model": args.model, "gen": args.gen,
        "A": {"kv_bits": args.a_kv_bits, "kv_group_size": args.a_kv_group_size},
        "B": {"kv_bits": args.b_kv_bits, "kv_group_size": args.b_kv_group_size},
        "per_prompt": per, "mean_match_prefix_frac": mean_frac,
        "worst_match_prefix_frac": worst, "threshold": args.threshold, "passed": passed,
    }
    print(json.dumps(result, indent=2))
    print("\n" + ("PASS" if passed else "FAIL") +
          f": mean match_prefix_frac {mean_frac:.3f} (worst {worst:.3f}, "
          f"threshold {args.threshold})")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(result, open(args.out, "w"), indent=2)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
