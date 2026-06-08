#!/usr/bin/env python3
"""Test: does aligning the prefill STEP to divide sys_len restore bit-exactness of cache-reuse vs
naive full-prefill? Hypothesis: the divergence comes from the naive full-prefill's last system
chunk having a different SHAPE (it spills into user tokens) than the cache's system-only chunk, and
MLX's quantized matmul is shape-sensitive at the ULP level. If step | sys_len, the system region is
chunked identically in both paths => system KV bit-identical => bit-exact decode.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models import cache as cm

target, tok = load(sys.argv[1])
sys_base = ("You are a meticulous senior engineering assistant. Follow these standing "
            "instructions on every turn: be precise, cite assumptions, prefer simple solutions, "
            "never invent APIs, and keep answers tight but complete. ")
filler = ("Background context the assistant must always consider: the project targets Apple "
          "Silicon, uses MLX for inference, values reproducibility, and logs every decision. ")
sys_ids = tok.encode(sys_base + filler * 200)[:1500]
sys_len = len(sys_ids)
QUESTIONS = [
    "Explain in a short paragraph the main tradeoff between latency and throughput when serving an LLM.",
    "Write a Python function that returns the nth Fibonacci number iteratively, with a docstring.",
    "Describe why speculative decoding does not change the output distribution.",
    "What is the difference between a process and a thread? Answer concisely.",
]
user_ids = [tok.encode("\n\nUser: " + q + "\nAssistant:") for q in QUESTIONS]


def prefill(model, cache, ids, step):
    pos = 0
    while pos < len(ids):
        n = min(step, len(ids) - pos)
        model(mx.array(ids[pos:pos + n])[None], cache=cache)
        mx.eval([c.state for c in cache])
        pos += n


def decode(model, cache, cur, gen):
    out, y = [], cur
    for _ in range(gen):
        lg = model(mx.array([y])[None], cache=cache)
        y = int(mx.argmax(lg[0, -1, :]).item())
        out.append(y)
    return out


def mfp(a, b):
    L = min(len(a), len(b))
    for i in range(L):
        if a[i] != b[i]:
            return i / L
    return 1.0


print(f"sys_len={sys_len}  gen=48")
for step in [512, 500]:
    print(f"--- step={step}  (divides sys_len? {sys_len % step == 0}) ---")
    for i, uids in enumerate(user_ids):
        ca = cm.make_prompt_cache(target)
        full = sys_ids + uids
        prefill(target, ca, full[:-1], step)
        ga = decode(target, ca, full[-1], 48)
        c0 = cm.make_prompt_cache(target)
        prefill(target, c0, sys_ids, step)
        prefill(target, c0, uids[:-1], step)
        gb = decode(target, c0, uids[-1], 48)
        print(f"  prompt {i}: A/B match_prefix = {mfp(ga, gb):.3f}")
