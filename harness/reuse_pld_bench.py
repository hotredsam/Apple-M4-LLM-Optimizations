#!/usr/bin/env python3
"""e29 — COMPOSE cache-reuse (e23, PREFILL) x PLD (prompt-lookup decoding, DECODE) with ZERO extra
memory. This is the composition that SHOULD stack on the 16 GB M4, unlike reuse x draft-SD (e27),
which loses because the draft model + a SECOND KV cache compete for memory. PLD has NO draft model
and NO second cache — its n-gram lookup is free — so on the realistic RAG/document-QA workload (a
long DOCUMENT cached once + a short query whose answer QUOTES the document) cache-reuse cuts the
prefill and PLD cuts the decode, with no memory penalty.

Three PAIRED conditions per request (effective tok/s = completion / per-request wall):
  A = full prefill [doc+query] + plain decode            (naive baseline; aligned-prefill chunking)
  B = reuse [doc] cache + prefill query + plain decode    (e23; BIT-EXACT vs A)
  C = reuse [doc] cache + prefill query + PLD decode      (NEW: e23 x PLD; argmax-faithful)
Decompose C/A = (B/A prefill win) x (C/B decode win). C uses ONE cache (target only) — the doc KV
is reused, the n-gram lookup runs over the full token list (doc+query+gen) so the answer can copy
verbatim from the cached document. After each request the cache is trimmed back to the doc prefix
(asserted) so the doc is prefilled ONCE and reused for every query.
"""
import argparse
import gc
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compose_bench import (aligned_step, _prefill_into, _plain_decode, req_A_full_plain,
                           req_B_reuse_plain, match_prefix)
from pld_bench import pld_lookup


def req_C_reuse_pld(target, c0, doc_len, query_ids, doc_ids, gen, ngram_min, ngram_max, max_draft):
    """Reuse the [doc] cache c0 (offset==doc_len), prefill query, PLD-decode (copy from doc), trim
    back to doc_len. Single cache (no draft) => no off-by-N, no memory competition."""
    import mlx.core as mx
    from mlx_lm.models import cache as cm
    t0 = time.perf_counter()
    _prefill_into(target, c0, query_ids[:-1])     # c0 holds doc + query[:-1]
    committed = list(doc_ids) + list(query_ids)    # full token list for n-gram lookup
    cur = committed[-1]
    gen_start = len(committed)
    stats = {"forwards": 0, "proposed": 0, "accepted": 0}
    while (len(committed) - gen_start) < gen:
        dtoks = pld_lookup(committed, ngram_min, ngram_max, max_draft)
        room = gen - (len(committed) - gen_start) - 1   # leave room for the +1 verify bonus
        dtoks = dtoks[:max(0, room)]
        # verify [cur]+dtoks in ONE forward (single cache; advance = len(dtoks)+1, trim rejected)
        lg = target(mx.array([cur] + dtoks)[None], cache=c0)
        ttoks = mx.argmax(lg[0], axis=-1).tolist()
        stats["forwards"] += 1
        stats["proposed"] += len(dtoks)
        nacc = 0
        for i in range(len(dtoks)):
            if ttoks[i] == dtoks[i]:
                nacc += 1
            else:
                break
        emitted = ttoks[:nacc + 1]
        stats["accepted"] += nacc
        if len(dtoks) - nacc > 0:
            cm.trim_prompt_cache(c0, len(dtoks) - nacc)
        committed += emitted
        cur = emitted[-1]
    gen_ids = committed[gen_start:][:gen]
    mx.eval(mx.array(gen_ids))
    wall = time.perf_counter() - t0
    # cache holds doc + query + gen[:-1]; tokens beyond doc = len(query)+len(gen_ids)-1
    expected = len(query_ids) + len(gen_ids) - 1
    over = c0[0].offset - doc_len
    assert over == expected, f"C overshoot {over} != expected {expected}"
    cm.trim_prompt_cache(c0, over)
    assert c0[0].offset == doc_len, f"C cache not reset to doc: {c0[0].offset} != {doc_len}"
    stats["accept_rate"] = stats["accepted"] / stats["proposed"] if stats["proposed"] else 0.0
    stats["tokens_per_forward"] = len(gen_ids) / stats["forwards"] if stats["forwards"] else 0.0
    return gen_ids, wall, stats


def build_doc(tok, doc_tokens):
    """A long structured DOCUMENT with quotable, labeled content (so answers copy verbatim)."""
    sections = [
        "SECTION A — Deployment checklist: first verify the build hash matches the release tag, "
        "then drain the load balancer, then run the migration in dry-run mode, then promote the canary.",
        "SECTION B — Rollback policy: if error rate exceeds two percent for five minutes, automatically "
        "revert to the previous image, freeze deploys, and page the on-call engineer immediately.",
        "SECTION C — Data retention: raw logs are kept ninety days, aggregated metrics two years, and "
        "audit records seven years; personally identifiable information is purged within thirty days.",
        "SECTION D — Service levels: the API targets 99.9 percent monthly availability with a 200 "
        "millisecond p99 latency budget; batch jobs target completion within a four hour window.",
        "SECTION E — Security baseline: rotate credentials every ninety days, require hardware keys for "
        "production access, encrypt data at rest with AES-256, and review IAM grants quarterly.",
    ]
    base = "Reference document for the on-call engineering assistant. Read carefully and answer by quoting the relevant section. "
    text = base + " ".join(sections * 8)
    ids = tok.encode(text)
    while len(ids) < doc_tokens:          # ensure the text is long enough for the requested length
        text += " " + " ".join(sections * 8)   # (H24 caught a silent cap: [:doc_tokens] returned fewer)
        ids = tok.encode(text)
    return ids[:doc_tokens]


def build_code_doc(tok, doc_tokens):
    """A long cached CODE module of labeled helper functions, so code-completion answers REUSE its
    identifiers/signatures verbatim — a different copy profile than prose (code-RAG / cached-codebase)."""
    helpers = [
        "def validate_build_hash(tag, manifest):\n    \"\"\"True iff manifest['hash'] matches the release tag.\"\"\"\n    return manifest.get('hash') == release_hash_for(tag)\n",
        "def drain_load_balancer(lb, timeout_s=30):\n    \"\"\"Stop new traffic; wait for in-flight requests to finish.\"\"\"\n    lb.set_mode('drain')\n    return lb.wait_idle(timeout_s)\n",
        "def run_migration(db, dry_run=True):\n    \"\"\"Apply pending migrations; dry_run validates without writing.\"\"\"\n    return db.migrate(plan=db.pending(), dry_run=dry_run)\n",
        "def promote_canary(service, percent):\n    \"\"\"Shift `percent` of traffic to the canary build.\"\"\"\n    return service.route(canary=percent, stable=100 - percent)\n",
        "def error_rate(window_s=300):\n    \"\"\"Fraction of failed requests over the trailing window.\"\"\"\n    return metrics.count('errors', window_s) / max(1, metrics.count('all', window_s))\n",
        "def rollback(service, previous_image):\n    \"\"\"Revert to previous_image and freeze further deploys.\"\"\"\n    service.deploy(previous_image)\n    deploy_freeze.set()\n    return page_oncall('rollback')\n",
    ]
    base = "# on-call deployment helpers module. Reuse these functions; do not reinvent them.\n\n"
    text = base + "\n".join(helpers * 8)
    ids = tok.encode(text)
    while len(ids) < doc_tokens:          # ensure enough text for the requested length (H24 cap fix)
        text += "\n" + "\n".join(helpers * 8)
        ids = tok.encode(text)
    return ids[:doc_tokens]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--doc-tokens", type=int, default=1500, dest="doc_tokens")
    ap.add_argument("--doc-kind", default="prose", choices=["prose", "code"], dest="doc_kind")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--cooldown", type=float, default=2.0)
    ap.add_argument("--ngram-min", type=int, default=1, dest="ngram_min")
    ap.add_argument("--ngram-max", type=int, default=3, dest="ngram_max")
    ap.add_argument("--max-draft", type=int, default=24, dest="max_draft")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models import cache as cm
    target, tok = load(args.model)

    if args.doc_kind == "code":
        doc_ids = build_code_doc(tok, args.doc_tokens)
        # code-completion: answers REUSE the cached module's function names/signatures (copy, code-style)
        QUERIES = [
            "Write deploy(tag, manifest, db, service) that uses validate_build_hash, drain_load_balancer, run_migration, then promote_canary.",
            "Write a guard that calls error_rate and, if it exceeds 0.02, calls rollback.",
            "Write a function that validates the build hash then drains the load balancer.",
            "Compose run_migration as a dry run followed by promote_canary at 10 percent.",
            "Write check_and_rollback(service, previous_image) using error_rate and rollback.",
            "Write a canary step that calls promote_canary then checks error_rate.",
            "Write a helper that uses validate_build_hash and run_migration.",
            "Write deploy_safe that drains the load balancer, migrates dry-run, then promotes the canary.",
        ]
        q_prefix, q_suffix = "\n\nTask: ", "\n```python\n"
    else:
        doc_ids = build_doc(tok, args.doc_tokens)
        # short queries whose answers QUOTE/extract from the cached document (copy-heavy => PLD fires)
        QUERIES = [
            "Quote SECTION A — the deployment checklist — verbatim.",
            "Repeat the rollback policy from SECTION B exactly as written.",
            "What are the data retention periods in SECTION C? Quote them.",
            "State the service levels from SECTION D word for word.",
            "List the security baseline items in SECTION E exactly.",
            "Quote the deployment checklist steps in order.",
            "Repeat the rollback policy verbatim.",
            "Quote the data retention rule for audit records and PII.",
        ]
        q_prefix, q_suffix = "\n\nQuestion: ", "\nAnswer (quote the document): "
    doc_len = len(doc_ids)
    doc_step = aligned_step(doc_len)
    query_ids = [tok.encode(q_prefix + q + q_suffix) for q in QUERIES]
    nq = len(query_ids)
    print(f"  doc prefix: {doc_len} tokens (aligned step={doc_step}); {nq} copy-heavy queries x "
          f"{args.rounds} rounds; gen={args.gen}")

    if hasattr(mx, "reset_peak_memory"):
        try: mx.reset_peak_memory()
        except Exception: pass
    # one-time doc prefill into the reusable cache (aligned => B is bit-exact)
    c0 = cm.make_prompt_cache(target)
    t0 = time.perf_counter()
    _prefill_into(target, c0, doc_ids, step=doc_step)
    doc_prefill_s = time.perf_counter() - t0
    assert c0[0].offset == doc_len

    # warmup
    req_A_full_plain(target, cm.make_prompt_cache, doc_ids, query_ids[0], 16, doc_step)
    req_B_reuse_plain(target, c0, doc_len, query_ids[0], 16)
    req_C_reuse_pld(target, c0, doc_len, query_ids[0], doc_ids, 16,
                    args.ngram_min, args.ngram_max, args.max_draft)

    A = [[] for _ in range(nq)]; B = [[] for _ in range(nq)]; C = [[] for _ in range(nq)]
    mfp_b, mfp_c, accs, tpf = [], [], [], []

    def run_cond(cond, qids):
        if cond == "A":
            g, w = req_A_full_plain(target, cm.make_prompt_cache, doc_ids, qids, args.gen, doc_step)
            return g, w, None
        if cond == "B":
            g, w = req_B_reuse_plain(target, c0, doc_len, qids, args.gen)
            return g, w, None
        g, w, st = req_C_reuse_pld(target, c0, doc_len, qids, doc_ids, args.gen,
                                   args.ngram_min, args.ngram_max, args.max_draft)
        return g, w, st

    for r in range(args.rounds):
        for qi, qids in enumerate(query_ids):
            order = ["A", "B", "C"]
            rot = (r + qi) % 3
            order = order[rot:] + order[:rot]
            out = {}
            for cond in order:
                out[cond] = run_cond(cond, qids)
                time.sleep(args.cooldown)
            (ga, wa, _), (gb, wb, _), (gc_, wc, st) = out["A"], out["B"], out["C"]
            A[qi].append(args.gen / wa); B[qi].append(args.gen / wb); C[qi].append(args.gen / wc)
            mfp_b.append(match_prefix(ga, gb)); mfp_c.append(match_prefix(ga, gc_))
            accs.append(st["accept_rate"]); tpf.append(st["tokens_per_forward"])
            gc.collect()
            if hasattr(mx, "clear_cache"):
                mx.clear_cache()
        print(f"  round {r+1}/{args.rounds} done")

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

    BA_d, BA_t = paired_t(meanA, meanB)
    CB_d, CB_t = paired_t(meanB, meanC)
    CA_d, CA_t = paired_t(meanA, meanC)
    peak = (mx.get_peak_memory() / 1024**3) if hasattr(mx, "get_peak_memory") else None
    res = {
        "experiment": "e29_reuse_pld", "model": args.model, "doc_tokens": doc_len, "gen": args.gen,
        "n_queries": nq, "rounds": args.rounds,
        "median_A_full_plain_eff": med(meanA), "median_B_reuse_plain_eff": med(meanB),
        "median_C_reuse_pld_eff": med(meanC),
        "B_over_A_prefill_win_x": (med(meanB) / med(meanA)) if med(meanA) else None,
        "C_over_B_decode_win_x": (med(meanC) / med(meanB)) if med(meanB) else None,
        "C_over_A_composed_x": (med(meanC) / med(meanA)) if med(meanA) else None,
        "BA_paired_delta_pct": BA_d, "BA_t": BA_t, "CB_paired_delta_pct": CB_d, "CB_t": CB_t,
        "CA_paired_delta_pct": CA_d, "CA_t": CA_t,
        "match_prefix_B_vs_A_mean": statistics.mean(mfp_b), "match_prefix_B_vs_A_worst": min(mfp_b),
        "match_prefix_C_vs_A_mean": statistics.mean(mfp_c), "match_prefix_C_vs_A_worst": min(mfp_c),
        "accept_rate_min": min(accs), "accept_rate_median": med(accs), "accept_rate_max": max(accs),
        "median_tokens_per_forward": med(tpf), "doc_prefill_s_once": doc_prefill_s, "peak_gb": peak,
    }
    print(f"\nE29 REUSE x PLD  model={args.model.split('/')[-1]} doc={doc_len}tok gen={args.gen} "
          f"({nq} copy-heavy queries)")
    print(f"  A full-prefill+plain = {med(meanA):.2f} tok/s  (baseline)")
    print(f"  B reuse+plain (e23)  = {med(meanB):.2f} tok/s  = {res['B_over_A_prefill_win_x']:.2f}x A "
          f"(Δ{BA_d:+.1f}%, t={BA_t:.1f})  [PREFILL win]")
    print(f"  C reuse+PLD (NEW)    = {med(meanC):.2f} tok/s  = {res['C_over_B_decode_win_x']:.2f}x B "
          f"(Δ{CB_d:+.1f}%, t={CB_t:.1f})  [DECODE win on top, ZERO extra memory]")
    print(f"  ==> COMPOSED C/A     = {res['C_over_A_composed_x']:.2f}x  (Δ{CA_d:+.1f}%, t={CA_t:.1f})")
    print(f"  accept_rate: min={min(accs)*100:.0f}% med={med(accs)*100:.0f}% max={max(accs)*100:.0f}%  "
          f"tok/fwd={med(tpf):.2f}  peak={peak:.2f}GB")
    print(f"  match_prefix vs A: B mean={statistics.mean(mfp_b):.3f} worst={min(mfp_b):.3f} "
          f"(BIT-EXACT aligned)  C mean={statistics.mean(mfp_c):.3f} worst={min(mfp_c):.3f} "
          f"(argmax-faithful: PLD batched-verify FP)")
    print(f"  one-time doc prefill: {doc_prefill_s:.2f}s (amortized over all queries)")
    out = args.out or f"results/e29_reuse_pld_{args.model.replace('/','_')}_gen{args.gen}.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=2)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
