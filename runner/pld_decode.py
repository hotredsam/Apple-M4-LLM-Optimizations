#!/usr/bin/env python3
"""pld_decode — usable Prompt-Lookup Decoding for mlx-lm on Apple Silicon (the shareable win).

Drop-in faster greedy decoding for INPUT-GROUNDED tasks (code-editing, doc-editing, RAG with
quoting, summarize-extract) where the output copies spans of the input. Argmax-faithful
(quality-neutral) and needs NO draft model. On a base M4 Mac mini it gives ~1.3-2.4x effective
tok/s on such tasks (see state/SHAREABLE_FINDINGS.md); ~neutral on open-ended generation
(adaptive mode bounds that downside).

Usage:
  python runner/pld_decode.py --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
      --prompt-file my_prompt.txt --max-tokens 256
  echo "Reproduce this doc verbatim, fixing typos: ..." | python runner/pld_decode.py \
      --model mlx-community/Qwen3-8B-4bit --max-tokens 300

Notes: temperature 0 (greedy) only — PLD's losslessness guarantee is for greedy decoding.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from pld_bench import pld_generate, plain_generate  # the validated implementation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local MLX model path")
    ap.add_argument("--prompt", default=None, help="prompt text (else --prompt-file or stdin)")
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--ngram-max", type=int, default=3, dest="ngram_max")
    ap.add_argument("--ngram-min", type=int, default=1, dest="ngram_min")
    ap.add_argument("--max-draft", type=int, default=24, dest="max_draft")
    ap.add_argument("--adaptive", type=int, default=1, help="1=bound the open-ended downside")
    ap.add_argument("--compare-plain", action="store_true",
                    help="also run plain greedy and report the realized speedup")
    ap.add_argument("--apply-chat-template", type=int, default=1,
                    help="1=wrap prompt with the model's chat template (instruct models)")
    args = ap.parse_args()

    if args.prompt is not None:
        prompt = args.prompt
    elif args.prompt_file:
        prompt = open(args.prompt_file).read()
    else:
        prompt = sys.stdin.read()
    if not prompt.strip():
        print("ERROR: empty prompt", file=sys.stderr); sys.exit(2)

    from mlx_lm import load
    model, tokenizer = load(args.model)
    if args.apply_chat_template and getattr(tokenizer, "chat_template", None):
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True)
    else:
        ids = tokenizer.encode(prompt)

    eos = None
    for attr in ("eos_token_ids", "eos_token_id"):
        v = getattr(tokenizer, attr, None)
        if v is not None:
            eos = list(v) if hasattr(v, "__iter__") else [v]
            break

    # warmup (compile + clock ramp), discarded
    pld_generate(model, ids, 8, args.ngram_min, args.ngram_max, args.max_draft,
                 adaptive=bool(args.adaptive))

    t0 = time.perf_counter()
    gen, stats = pld_generate(model, ids, args.max_tokens, args.ngram_min, args.ngram_max,
                              args.max_draft, adaptive=bool(args.adaptive), stop_ids=eos)
    dt = time.perf_counter() - t0
    text = tokenizer.decode(gen)

    print("=" * 70)
    print(text)
    print("=" * 70)
    print(f"PLD: {len(gen)} tokens in {dt:.2f}s = {len(gen)/dt:.2f} effective tok/s "
          f"(decode {stats['decode']:.1f}); acceptance {stats['accept_rate']*100:.0f}%, "
          f"{stats['tokens_per_forward']:.2f} tokens/forward")
    if args.compare_plain:
        pg, ps = plain_generate(model, ids, args.max_tokens)
        sp = (len(gen)/dt) / ps["effective"] if ps["effective"] else 0
        print(f"plain greedy: {ps['effective']:.2f} effective tok/s  =>  PLD speedup {sp:.2f}x  "
              f"(bit-exact match: {'yes' if pg==gen else 'no (argmax-faithful FP branch)'})")


if __name__ == "__main__":
    main()
