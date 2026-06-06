#!/usr/bin/env python3
"""Quality gate: KL divergence of a candidate model's next-token distribution vs a bf16
reference, on a fixed prompt set. This is the mandatory gate for every kept optimization.

Lossless track: mean KL ~ 0 (e.g. < 1e-3) and top-1 agreement ~ 100%.
Fast track:     mean KL < 0.01 (1%).

Usage:
  python harness/quality.py --candidate <quant path> --reference <bf16 path>
  python harness/quality.py --candidate <path> --reference <path> --max-prompts 8 --positions 64
"""
import argparse
import json
import math
import os
import sys


def load_prompts(max_prompts):
    path = os.path.join(os.path.dirname(__file__), "workloads", "prompts.jsonl")
    prompts = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    prompts.append(json.loads(line)["prompt"])
    if not prompts:
        prompts = [
            "Explain how virtual memory paging works.",
            "Write a Python function that reverses a linked list.",
            "Summarize the causes of the 2008 financial crisis in three sentences.",
        ]
    return prompts[:max_prompts]


def logits_for(model, tokenizer, text, positions):
    import mlx.core as mx
    ids = tokenizer.encode(text)
    if len(ids) < 2:
        return None, None
    ids = ids[: positions + 1]
    x = mx.array([ids])
    try:
        out = model(x)
    except TypeError:
        out = model(x, cache=None)
    logits = out[0] if isinstance(out, tuple) else out  # [1, T, V]
    logits = logits[0]  # [T, V]
    mx.eval(logits)
    return logits, ids


def kl_topk_agreement(ref_logits, cand_logits):
    """Mean KL(ref || cand) over positions, plus top-1 agreement rate. CPU-side via lists."""
    import mlx.core as mx
    # log-softmax both
    ref_lse = ref_logits - mx.logsumexp(ref_logits, axis=-1, keepdims=True)
    cand_lse = cand_logits - mx.logsumexp(cand_logits, axis=-1, keepdims=True)
    ref_p = mx.exp(ref_lse)
    kl = mx.sum(ref_p * (ref_lse - cand_lse), axis=-1)  # [T]
    mx.eval(kl)
    kl_vals = [float(v) for v in kl.tolist()]
    ref_top = mx.argmax(ref_logits, axis=-1)
    cand_top = mx.argmax(cand_logits, axis=-1)
    agree = mx.mean((ref_top == cand_top).astype(mx.float32))
    mx.eval(agree)
    return kl_vals, float(agree)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--max-prompts", type=int, default=8)
    ap.add_argument("--positions", type=int, default=64)
    ap.add_argument("--track", choices=["lossless", "fast"], default="lossless")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import load

    prompts = load_prompts(args.max_prompts)
    ref_model, ref_tok = load(args.reference)
    cand_model, cand_tok = load(args.candidate)

    all_kl = []
    agreements = []
    for p in prompts:
        rl, rids = logits_for(ref_model, ref_tok, p, args.positions)
        cl, cids = logits_for(cand_model, cand_tok, p, args.positions)
        if rl is None or cl is None:
            continue
        T = min(rl.shape[0], cl.shape[0])
        kl_vals, agree = kl_topk_agreement(rl[:T], cl[:T])
        all_kl.extend(kl_vals)
        agreements.append(agree)

    if not all_kl:
        print("ERROR: no valid prompts/logits.")
        sys.exit(3)

    mean_kl = sum(all_kl) / len(all_kl)
    max_kl = max(all_kl)
    top1 = sum(agreements) / len(agreements)

    limit = 1e-3 if args.track == "lossless" else 1e-2
    passed = mean_kl < limit

    result = {
        "candidate": args.candidate,
        "reference": args.reference,
        "track": args.track,
        "mean_kl": mean_kl,
        "max_kl": max_kl,
        "top1_agreement": top1,
        "limit": limit,
        "passed": passed,
        "n_positions": len(all_kl),
    }
    print(json.dumps(result, indent=2))
    print("\n" + ("PASS" if passed else "FAIL") +
          f": mean KL {mean_kl:.2e} (limit {limit:.0e}, track={args.track}), "
          f"top-1 agreement {top1*100:.2f}%")

    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
