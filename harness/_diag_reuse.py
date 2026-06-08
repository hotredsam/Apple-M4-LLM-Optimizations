#!/usr/bin/env python3
"""Diagnostic: isolate WHY compose_bench's B (reuse+plain) is not bit-exact vs A (full prefill)
at sys=1500. Tests, per prompt (gen=32, fast):
  A/B        : reuse bit-exactness vs full prefill (MUST be 1.000 — K,V are per-token)
  B/B2       : reuse stability across two consecutive B calls on the same c0 (MUST be 1.000)
  A/C        : speculative argmax-faithfulness
  A/B-after-C: does running C (which shares c0t) corrupt the system region of c0t?
If A/B==1.0 but A/B-after-C<1.0 => C corrupts c0t. If A/B<1.0 alone => reuse path broken at scale.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import cache as cm
from compose_bench import (req_A_full_plain, req_B_reuse_plain, req_C_reuse_spec,
                           match_prefix, _prefill_into)

target_path, draft_path = sys.argv[1], sys.argv[2]
target, tok = load(target_path)
draft, _ = load(draft_path)

sys_base = ("You are a meticulous senior engineering assistant. Follow these standing "
            "instructions on every turn: be precise, cite assumptions, prefer simple solutions, "
            "never invent APIs, and keep answers tight but complete. ")
filler = ("Background context the assistant must always consider: the project targets Apple "
          "Silicon, uses MLX for inference, values reproducibility, and logs every decision. ")
system = sys_base + filler * 200
sys_ids = tok.encode(system)[:1500]
sys_len = len(sys_ids)
QUESTIONS = [
    "Explain in a short paragraph the main tradeoff between latency and throughput when serving an LLM.",
    "Write a Python function that returns the nth Fibonacci number iteratively, with a docstring.",
    "Describe why speculative decoding does not change the output distribution.",
    "What is the difference between a process and a thread? Answer concisely.",
]
user_ids = [tok.encode("\n\nUser: " + q + "\nAssistant:") for q in QUESTIONS]

c0t = cm.make_prompt_cache(target); _prefill_into(target, c0t, sys_ids)
c0d = cm.make_prompt_cache(draft); _prefill_into(draft, c0d, sys_ids)
assert c0t[0].offset == sys_len and c0d[0].offset == sys_len, "system prefill offset wrong"
print(f"sys_len={sys_len}  gen=32  prompts={len(user_ids)}")

gen = 32
for i, uids in enumerate(user_ids):
    ga, _ = req_A_full_plain(target, cm.make_prompt_cache, sys_ids, uids, gen)
    gb, _ = req_B_reuse_plain(target, c0t, sys_len, uids, gen)
    gb2, _ = req_B_reuse_plain(target, c0t, sys_len, uids, gen)
    gc_, _, _ = req_C_reuse_spec(target, draft, c0t, c0d, sys_len, uids, gen, 8, 0.7)
    gb3, _ = req_B_reuse_plain(target, c0t, sys_len, uids, gen)   # B AFTER C
    print(f"prompt {i}: A/B={match_prefix(ga, gb):.3f}  B/B2={match_prefix(gb, gb2):.3f}  "
          f"A/C={match_prefix(ga, gc_):.3f}  A/B-after-C={match_prefix(ga, gb3):.3f}  "
          f"first_toks A={ga[:3]} B={gb[:3]}")
