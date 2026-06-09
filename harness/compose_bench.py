#!/usr/bin/env python3
"""e27 — COMPOSED stack: prompt-cache REUSE (e23, attacks PREFILL) x dynamic-draft SPECULATION
(e20/draft-SD, attacks DECODE), measured END-TO-END on ONE realistic workload.

Motivation: best_stack.json documents e23 (~2.5x prefill) and draft-SD/e20 (~1.3x decode) as
"STACKS with" each other, but the STACKED number was never measured. They attack orthogonal parts
of a request (prefill vs decode), so on the common agent workload — a long fixed SYSTEM prompt +
a short user turn that elicits a real generative answer — they should compound. This harness
measures it directly with three PAIRED, interleaved conditions so the contributions decompose:

  A = baseline      : fresh cache, full prefill [system+user], PLAIN greedy decode.   (what people run)
  B = reuse-only    : reuse a one-time [system] cache, prefill [user], PLAIN decode, trim back. (e23)
  C = reuse + spec  : reuse one-time [system] caches (target AND draft), prefill [user] into both,
                      DYNAMIC-DRAFT speculative decode, trim BOTH caches back.        (NEW composition)

Decomposition: B/A = prefill win; C/B = decode (speculation) win; C/A = composed headline.
Headline metric = per-request EFFECTIVE tok/s (completion tokens / per-request wall, prefill incl.).

Correctness: B is BIT-EXACT vs A (the shared system KV is identical whether cached or recomputed).
C is ARGMAX-FAITHFUL vs A (batched-verify FP can flip rare near-ties), checked via match_prefix.
The one-time system prefill is amortized (reported separately) — c0 is built ONCE and reused for
every request, trimmed back to exactly [system] after each (asserted on BOTH caches every request).

Discipline: paired interleaved A/B/C (cancels common-mode drift on this loaded box), warmup,
median + paired-delta t-stat, peak-mem watch.
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# low-level cache helpers
# ---------------------------------------------------------------------------
def _prefill_into(model, cache, ids, step=512):
    """Feed `ids` into an EXISTING cache (advancing it). No-op if ids is empty."""
    import mlx.core as mx
    pos = 0
    while pos < len(ids):
        n = min(step, len(ids) - pos)
        model(mx.array(ids[pos:pos + n])[None], cache=cache)
        mx.eval([c.state for c in cache])
        pos += n


def aligned_step(n, cap=512):
    """Prefill chunk size for the shared prefix, capped at `cap`. BIT-EXACTNESS requires only that
    (a) the prefix is prefilled as its OWN sequence of forwards so a chunk boundary lands exactly at
    n (the callers do this — they prefill the prefix separately from the user suffix), and (b) the
    SAME step is used for the prefix in both the reused cache and the baseline full-prefill, so the
    prefix region is chunked into identically-SHAPED forwards (MLX's quantized matmul is shape-
    sensitive at the ULP level; matched shapes => identical KV). The step need NOT divide n. (An
    earlier version required a divisor of n, which fell back to step=1 for prime n like 1499 —
    catastrophically slow and a baseline-crippling measurement artifact. min(n, cap) avoids that.)"""
    return min(n, cap)


def _plain_decode(model, cache, cur, gen):
    """Greedy-decode `gen` tokens. Cache MUST already hold committed[:-1]; `cur`=committed[-1].
    Returns the list of generated token ids. Leaves cache holding committed[:-1]+gen[:-1]
    (i.e. it advances by exactly `gen` tokens: feeds cur + gen-1 generated tokens)."""
    import mlx.core as mx
    gen_ids = []
    y = cur
    while len(gen_ids) < gen:
        lg = model(mx.array([y])[None], cache=cache)
        y = int(mx.argmax(lg[0, -1, :]).item())
        gen_ids.append(y)
    return gen_ids  # tokens FED into cache during this call = cur + gen_ids[:-1] = gen feeds total


def _spec_decode(target, draft, tc, dc, cur, gen, base_len, num_draft, conf_thresh):
    """Dynamic-draft speculative greedy decode on PRE-WARMED caches.

    On entry BOTH tc and dc hold committed[:-1] (committed = everything up to and incl. `cur` at
    index base_len-1... i.e. committed has length base_len, cur = committed[-1]); `base_len` is the
    absolute committed length at entry (= sys_len + len(user)). Returns (gen_ids, stats). On exit
    tc and dc each hold committed[:-1] for the FINAL committed (length base_len+len(gen_ids)).

    Invariant mirrors hybrid_bench: at each boundary both caches hold committed[:-1], cur=committed[-1].
    All offset math is RELATIVE; the only absolute lookups (catch-up feeds) reference the last 1-2
    generated tokens, which always live in `tail`. base = base_len - 1 is committed length-1 at entry.
    """
    import mlx.core as mx
    from mlx_lm.models import cache as cm
    tail = []            # generated tokens (committed beyond entry); committed[base_len+i] = tail[i]
    committed_len = base_len
    cur0 = cur           # entry token = committed[base_len-1]; tok_at uses it for the i<0 lookup
    stats = {"forwards": 0, "proposed": 0, "accepted": 0}

    def tok_at(abs_idx):
        # abs_idx is always >= base_len-1 here (we only ever look up the just-generated tail),
        # except abs_idx == base_len-1 which is the ENTRY token cur0 (NOT the mutated `cur`).
        i = abs_idx - base_len
        return tail[i] if i >= 0 else cur0

    while len(tail) < gen:
        # --- draft proposal (autoregressive on draft from cur), dynamic length ---
        # CAP the per-iteration draft length BEFORE feeding the draft cache, so dc's PHYSICAL advance
        # always equals the bookkeeping below. (Capping AFTER feeding desyncs dc from len(dtoks) =>
        # the e23-class trim-by-wrong-count bug; caught by the offset asserts in req_C, but fatal.)
        max_this = min(num_draft, gen - len(tail) - 1)   # leave room for the +1 verify bonus
        dtoks = []
        y = cur
        for _ in range(max(0, max_this)):
            lg = draft(mx.array([y])[None], cache=dc)
            row = lg[0, -1, :]
            y = int(mx.argmax(row).item())
            dtoks.append(y)
            if conf_thresh > 0.0:
                p = float(mx.max(mx.softmax(row)).item())
                if p < conf_thresh:
                    break
        # dc has now processed committed[:committed_len-1] + cur + dtoks[:-1]
        #   => dc_off = (committed_len-1) + 1 + (len(dtoks)-1) = committed_len + len(dtoks) - 1
        # len(dtoks) == tokens actually fed to dc this iteration (no post-hoc cap), so the offset
        # math below is exact in every regime (all-rejected / partial / all-accepted / room-bound).

        # --- verify: target processes [cur]+dtoks in ONE forward ---
        lg = target(mx.array([cur] + dtoks)[None], cache=tc)
        ttoks = mx.argmax(lg[0], axis=-1).tolist()   # len = 1 + len(dtoks)
        stats["forwards"] += 1
        stats["proposed"] += len(dtoks)
        # accept longest matching prefix, then +1 bonus (target's own token)
        nacc = 0
        for i in range(len(dtoks)):
            if ttoks[i] == dtoks[i]:
                nacc += 1
            else:
                break
        emitted = ttoks[:nacc + 1]
        stats["accepted"] += nacc

        # --- roll back target cache: it processed [cur]+dtoks (advanced len(dtoks)+1... actually it
        #     advanced by 1 (cur, but cur was already committed[-1]!) ---
        # NOTE: tc held committed[:-1] on entry; we fed [cur]+dtoks = len(dtoks)+1 tokens, so tc now
        # holds committed[:-1] + cur + dtoks = committed + dtoks (advanced len(dtoks)+1). We want it
        # to hold (committed+emitted)[:-1]. emitted has nacc+1 tokens. new committed[:-1] length =
        # committed_len + nacc. tc currently at committed_len + len(dtoks). trim = len(dtoks) - nacc.
        if len(dtoks) - nacc > 0:
            cm.trim_prompt_cache(tc, len(dtoks) - nacc)

        # commit
        prev_committed_len = committed_len
        tail.extend(emitted)
        committed_len += len(emitted)

        # --- restore dc invariant -> must hold committed[:-1] (length committed_len-1) ---
        dc_off = prev_committed_len + len(dtoks) - 1
        target_off = committed_len - 1
        if dc_off > target_off:
            cm.trim_prompt_cache(dc, dc_off - target_off)
        elif dc_off < target_off:
            miss = [tok_at(a) for a in range(dc_off, target_off)]
            if miss:
                draft(mx.array(miss)[None], cache=dc)
                mx.eval([c.state for c in dc])

        cur = emitted[-1]

    gen_ids = tail[:gen]
    stats["accept_rate"] = stats["accepted"] / stats["proposed"] if stats["proposed"] else 0.0
    stats["tokens_per_forward"] = len(gen_ids) / stats["forwards"] if stats["forwards"] else 0.0
    return gen_ids, stats


# ---------------------------------------------------------------------------
# the three request conditions
# ---------------------------------------------------------------------------
def req_A_full_plain(model, make_cache, sys_ids, user_ids, gen, sys_step=512):
    """Baseline: fresh cache, full prefill [system+user], plain decode. Prefills the system with a
    prefix-aligned step (boundary exactly at sys_len) and the user separately, so A's system KV is
    chunked identically to the reused-cache path => bit-exact comparison. A still re-prefills the
    whole system every request (the cost reuse avoids) — only the chunk boundaries are aligned."""
    import mlx.core as mx
    c = make_cache(model)
    t0 = time.perf_counter()
    _prefill_into(model, c, sys_ids, step=sys_step)   # system (aligned chunking)
    _prefill_into(model, c, user_ids[:-1])            # user
    gen_ids = _plain_decode(model, c, user_ids[-1], gen)
    mx.eval(mx.array(gen_ids))  # ensure all work flushed before stopping the clock
    return gen_ids, time.perf_counter() - t0


def req_B_reuse_plain(model, c0, sys_len, user_ids, gen):
    """e23: reuse [system] cache c0, prefill [user], plain decode, trim back to sys_len."""
    import mlx.core as mx
    from mlx_lm.models import cache as cm
    t0 = time.perf_counter()
    _prefill_into(model, c0, user_ids[:-1])         # c0 now holds system + user[:-1]
    gen_ids = _plain_decode(model, c0, user_ids[-1], gen)
    mx.eval(mx.array(gen_ids))
    wall = time.perf_counter() - t0
    # tokens added to c0 beyond system = (len(user)-1 prefill) + (cur + gen-1 decode feeds)
    #   = (len(user)-1) + 1 + (gen-1) = len(user) + gen - 1
    cm.trim_prompt_cache(c0, len(user_ids) + gen - 1)
    assert c0[0].offset == sys_len, f"B cache not reset: {c0[0].offset} != {sys_len}"
    return gen_ids, wall


def req_C_reuse_spec(target, draft, c0t, c0d, sys_len, user_ids, gen, num_draft, conf_thresh):
    """NEW: reuse [system] for target AND draft, prefill [user] into both, dynamic-draft spec
    decode, trim BOTH caches back to sys_len."""
    import mlx.core as mx
    from mlx_lm.models import cache as cm
    t0 = time.perf_counter()
    _prefill_into(target, c0t, user_ids[:-1])       # c0t holds system + user[:-1]
    _prefill_into(draft, c0d, user_ids[:-1])        # c0d holds system + user[:-1]
    base_len = sys_len + len(user_ids)              # committed length with cur=user[-1] at base_len-1
    gen_ids, stats = _spec_decode(target, draft, c0t, c0d, user_ids[-1], gen,
                                  base_len, num_draft, conf_thresh)
    mx.eval(mx.array(gen_ids))
    wall = time.perf_counter() - t0
    # both caches hold committed[:-1] = system + user + gen[:-1]; tokens beyond system =
    #   len(user) + len(gen_ids) - 1. Cross-check the BELIEVED count against the ACTUAL offset
    #   overshoot (catches any bookkeeping drift), then trim by the actual overshoot (robust restore).
    expected = len(user_ids) + len(gen_ids) - 1
    over_t, over_d = c0t[0].offset - sys_len, c0d[0].offset - sys_len
    assert over_t == expected, f"C target overshoot {over_t} != expected {expected}"
    assert over_d == expected, f"C draft overshoot {over_d} != expected {expected}"
    cm.trim_prompt_cache(c0t, over_t)
    cm.trim_prompt_cache(c0d, over_d)
    assert c0t[0].offset == sys_len and c0d[0].offset == sys_len, "C cache not reset to system"
    return gen_ids, wall, stats


def match_prefix(a, b):
    L = min(len(a), len(b))
    if L == 0:
        return 0.0
    for i in range(L):
        if a[i] != b[i]:
            return i / L
    return 1.0


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--sys-tokens", type=int, default=1500, dest="sys_tokens")
    ap.add_argument("--gen", type=int, default=160)
    ap.add_argument("--rounds", type=int, default=2, help="thermal replication per prompt")
    ap.add_argument("--prompts-limit", type=int, default=20, dest="prompts_limit")
    ap.add_argument("--cooldown", type=float, default=2.5)
    ap.add_argument("--num-draft", type=int, default=8, dest="num_draft")
    ap.add_argument("--conf-thresh", type=float, default=0.7, dest="conf_thresh")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models import cache as cm
    target, tok = load(args.target)
    draft, _ = load(args.draft)

    # long shared SYSTEM prompt (the thing worth caching)
    sys_base = ("You are a meticulous senior engineering assistant. Follow these standing "
                "instructions on every turn: be precise, cite assumptions, prefer simple solutions, "
                "never invent APIs, and keep answers tight but complete. ")
    filler = ("Background context the assistant must always consider: the project targets Apple "
              "Silicon, uses MLX for inference, values reproducibility, and logs every decision. ")
    system = sys_base + filler * 200
    sys_ids = tok.encode(system)[: args.sys_tokens]
    sys_len = len(sys_ids)
    sys_step = aligned_step(sys_len)   # prefix-aligned prefill => reuse is BIT-EXACT to full-prefill
    # DIVERSE user queries across registers (prose / code / SQL / regex / bash / CS / ML) so the
    # draft<->target accept rate is NOT inflated by same-family agreement on a single boilerplate
    # register (a measurement-artifact risk flagged in review). Each is treated as one sample.
    QUESTIONS = [
        "Explain in a short paragraph the main tradeoff between latency and throughput when serving an LLM.",
        "Write a Python function that returns the nth Fibonacci number iteratively, with a docstring.",
        "Describe why speculative decoding does not change the output distribution.",
        "What is the difference between a process and a thread? Answer concisely.",
        "Give three concrete tips for reducing memory use when running a model on a 16GB machine.",
        "Explain what a B-tree is and why databases use it.",
        "Write a short SQL query to find the second-highest salary in an employees table, and explain it.",
        "Summarize the CAP theorem in a few sentences.",
        "What are the tradeoffs between REST and gRPC for a microservice API?",
        "Explain, simply, how gradient descent finds a minimum.",
        "Write a regex that matches a valid IPv4 address and explain each part briefly.",
        "Describe the difference between TCP and UDP and when to use each.",
        "What is tail latency and why does it matter for user-facing services?",
        "Explain how a hash map achieves average O(1) lookup.",
        "Give a short explanation of what makes code 'idempotent' and why it helps.",
        "Write a bash one-liner to find the 10 largest files under a directory, and explain it.",
        "Explain the bias-variance tradeoff in one paragraph.",
        "What is the purpose of a Bloom filter, and what is its key limitation?",
        "Describe how copy-on-write works and where it is used.",
        "Explain why floating-point addition is not associative, with a tiny example.",
    ][: args.prompts_limit]
    user_ids = [tok.encode("\n\nUser: " + q + "\nAssistant:") for q in QUESTIONS]
    np = len(user_ids)
    print(f"  system prefix: {sys_len} tokens (aligned prefill step={sys_step}); {np} DIVERSE "
          f"queries x {args.rounds} rounds; gen={args.gen}; num_draft={args.num_draft} "
          f"conf_thresh={args.conf_thresh}")

    # one-time system prefill into the reusable caches (target + draft) — amortized cost
    if hasattr(mx, "reset_peak_memory"):
        try: mx.reset_peak_memory()
        except Exception: pass
    c0t = cm.make_prompt_cache(target)
    c0d = cm.make_prompt_cache(draft)
    t0 = time.perf_counter()
    _prefill_into(target, c0t, sys_ids, step=sys_step)
    _prefill_into(draft, c0d, sys_ids, step=sys_step)
    sys_prefill_s = time.perf_counter() - t0
    assert c0t[0].offset == sys_len and c0d[0].offset == sys_len

    # warmup all three paths (gen > num_draft so the cap path is exercised in warmup, not first round)
    wgen = max(16, args.num_draft + 4)
    req_A_full_plain(target, cm.make_prompt_cache, sys_ids, user_ids[0], wgen, sys_step)
    req_B_reuse_plain(target, c0t, sys_len, user_ids[0], wgen)
    req_C_reuse_spec(target, draft, c0t, c0d, sys_len, user_ids[0], wgen, args.num_draft, args.conf_thresh)

    # per-prompt accumulators (each prompt = one independent sample; rounds = thermal replication)
    A = [[] for _ in range(np)]; B = [[] for _ in range(np)]; C = [[] for _ in range(np)]
    mfp_b, mfp_c, accs, tpf = [], [], [], []

    def run_cond(cond, uids):
        if cond == "A":
            g, w = req_A_full_plain(target, cm.make_prompt_cache, sys_ids, uids, args.gen, sys_step)
            return g, w, None
        if cond == "B":
            g, w = req_B_reuse_plain(target, c0t, sys_len, uids, args.gen)
            return g, w, None
        g, w, st = req_C_reuse_spec(target, draft, c0t, c0d, sys_len, uids, args.gen,
                                    args.num_draft, args.conf_thresh)
        return g, w, st

    for r in range(args.rounds):
        for pi, uids in enumerate(user_ids):
            # permute A/B/C order per request so no condition always sits in the same thermal slot
            order = ["A", "B", "C"]
            rot = (r + pi) % 3
            order = order[rot:] + order[:rot]
            out = {}
            for cond in order:
                out[cond] = run_cond(cond, uids)
                time.sleep(args.cooldown)
            (ga, wa, _), (gb, wb, _), (gc_, wc, st) = out["A"], out["B"], out["C"]
            A[pi].append(args.gen / wa); B[pi].append(args.gen / wb); C[pi].append(args.gen / wc)
            mfp_b.append(match_prefix(ga, gb)); mfp_c.append(match_prefix(ga, gc_))
            accs.append(st["accept_rate"]); tpf.append(st["tokens_per_forward"])
            gc.collect()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        print(f"  round {r+1}/{args.rounds} done")

    # collapse rounds -> one mean per prompt (avoids pseudo-replication in the t-stat)
    meanA = [statistics.mean(x) for x in A]
    meanB = [statistics.mean(x) for x in B]
    meanC = [statistics.mean(x) for x in C]

    def med(x):
        return statistics.median(x) if x else None

    def paired_t(base, new):
        d = [(n - b) / b * 100 for b, n in zip(base, new)]
        m = statistics.mean(d)
        sd = statistics.stdev(d) if len(d) > 1 else 0
        sem = sd / (len(d) ** 0.5) if len(d) > 1 else 0
        return m, (m / sem if sem else float("inf"))

    BA_d, BA_t = paired_t(meanA, meanB)   # t over PROMPT-MEANS (n = #prompts), not round x prompt
    CB_d, CB_t = paired_t(meanB, meanC)
    CA_d, CA_t = paired_t(meanA, meanC)
    peak = (mx.get_peak_memory() / 1024**3) if hasattr(mx, "get_peak_memory") else None
    acc_sorted = sorted(accs)
    res = {
        "experiment": "e27_compose", "target": args.target, "draft": args.draft,
        "sys_tokens": sys_len, "gen": args.gen, "num_draft": args.num_draft,
        "conf_thresh": args.conf_thresh, "n_prompts": np, "rounds": args.rounds,
        "median_A_full_plain_eff": med(meanA),
        "median_B_reuse_plain_eff": med(meanB),
        "median_C_reuse_spec_eff": med(meanC),
        "B_over_A_prefill_win_x": (med(meanB) / med(meanA)) if med(meanA) else None,
        "C_over_B_decode_win_x": (med(meanC) / med(meanB)) if med(meanB) else None,
        "C_over_A_composed_x": (med(meanC) / med(meanA)) if med(meanA) else None,
        "BA_paired_delta_pct": BA_d, "BA_t": BA_t,
        "CB_paired_delta_pct": CB_d, "CB_t": CB_t,
        "CA_paired_delta_pct": CA_d, "CA_t": CA_t,
        "match_prefix_B_vs_A_mean": statistics.mean(mfp_b), "match_prefix_B_vs_A_worst": min(mfp_b),
        "match_prefix_C_vs_A_mean": statistics.mean(mfp_c), "match_prefix_C_vs_A_worst": min(mfp_c),
        "accept_rate_min": min(accs), "accept_rate_median": med(accs), "accept_rate_max": max(accs),
        "median_tokens_per_forward": med(tpf),
        "sys_prefill_s_once": sys_prefill_s, "peak_gb": peak,
    }
    print(f"\nE27 COMPOSE  target={args.target.split('/')[-1]} draft={args.draft.split('/')[-1]} "
          f"sys={sys_len}tok gen={args.gen}  ({np} prompts, t over prompt-means)")
    print(f"  A full-prefill+plain = {med(meanA):.2f} tok/s  (baseline)")
    print(f"  B reuse+plain (e23)  = {med(meanB):.2f} tok/s  = {res['B_over_A_prefill_win_x']:.2f}x A "
          f"(Δ{BA_d:+.1f}%, t={BA_t:.1f})  [PREFILL win]")
    print(f"  C reuse+spec (NEW)   = {med(meanC):.2f} tok/s  = {res['C_over_B_decode_win_x']:.2f}x B "
          f"(Δ{CB_d:+.1f}%, t={CB_t:.1f})  [DECODE win on top]")
    print(f"  ==> COMPOSED C/A     = {res['C_over_A_composed_x']:.2f}x  (Δ{CA_d:+.1f}%, t={CA_t:.1f})")
    print(f"  accept_rate: min={min(accs)*100:.0f}% med={med(accs)*100:.0f}% max={max(accs)*100:.0f}%  "
          f"tok/fwd={med(tpf):.2f}  peak={peak:.2f}GB")
    print(f"  match_prefix vs A: B mean={statistics.mean(mfp_b):.3f} worst={min(mfp_b):.3f} "
          f"(BIT-EXACT with aligned prefill)  C mean={statistics.mean(mfp_c):.3f} "
          f"worst={min(mfp_c):.3f} (argmax-faithful: speculation batched-verify FP)")
    print(f"  one-time system prefill: {sys_prefill_s:.2f}s (amortized over all reuse requests)")
    out = args.out or f"results/e27_compose_{args.target.replace('/','_')}_gen{args.gen}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
