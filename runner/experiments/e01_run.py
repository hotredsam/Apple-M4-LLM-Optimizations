#!/usr/bin/env python3
"""e01 — symmetric KV-cache quantization (full-precision KV vs q8 KV), done HONESTLY.

Orchestrates the validated tools (no duplicated measurement logic):
  1) harness/ab_bench.py  — PAIRED interleaved A/B (A=full KV, B=q8 KV) at long context,
     so the small KV-quant effect is resolved under this machine's contention noise.
  2) harness/kv_quality.py — end-to-end greedy-agreement gate on the SAME model (the stock
     quality.py only compares weights and cannot see the KV path).
  3) decision rule -> runner/ledger.py log.

Keep iff: paired effective Δ is positive AND statistically clear (|t|>=2.5 AND win-rate>=0.75)
AND the KV-quality gate passes AND peak mem < 11 GB. Else revert (it's a flag, so "revert" =
just don't add --kv-bits to the best stack).

Usage:
  python runner/experiments/e01_run.py --model mlx-community/Qwen3-8B-4bit \
     --context 8192 --workload rag --pairs 10 --bits 8
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))


def resolve(repo):
    out = subprocess.check_output(
        [sys.executable, os.path.join(ROOT, "runner", "resolve_model.py"), repo], text=True
    ).strip()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id (resolved to local snapshot)")
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--workload", default="rag")
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--cooldown", type=float, default=5.0)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--group-size", type=int, default=64, dest="group_size")
    ap.add_argument("--quality-gen", type=int, default=128, dest="quality_gen")
    ap.add_argument("--quality-threshold", type=float, default=0.98, dest="quality_threshold")
    args = ap.parse_args()

    mp = resolve(args.model)
    safe = args.model.replace("/", "_")
    ab_out = f"results/e01_{safe}_q{args.bits}_ctx{args.context}_ab.json"
    q_out = f"results/e01_{safe}_q{args.bits}_quality.json"

    # 1) paired A/B bench: A = full KV (no flags), B = q{bits} KV
    ab_cmd = [
        sys.executable, "harness/ab_bench.py", "--model", mp,
        "--context", str(args.context), "--gen", str(args.gen),
        "--pairs", str(args.pairs), "--cooldown", str(args.cooldown),
        "--warmup", str(args.warmup), "--workload", args.workload,
        "--b-kv-bits", str(args.bits), "--b-kv-group-size", str(args.group_size),
        "--label", f"e01_q{args.bits}", "--out", ab_out,
    ]
    print("RUN:", " ".join(ab_cmd))
    subprocess.run(ab_cmd, check=True, cwd=ROOT)
    ab = json.load(open(os.path.join(ROOT, ab_out)))

    # 2) quality gate (KV path) on the SAME model
    q_cmd = [
        sys.executable, "harness/kv_quality.py", "--model", mp,
        "--gen", str(args.quality_gen), "--a-kv-bits", "0",
        "--b-kv-bits", str(args.bits), "--b-kv-group-size", str(args.group_size),
        "--threshold", str(args.quality_threshold), "--out", q_out,
    ]
    print("RUN:", " ".join(q_cmd))
    qres = subprocess.run(q_cmd, cwd=ROOT)
    quality = json.load(open(os.path.join(ROOT, q_out)))
    quality_pass = quality["passed"]

    # 3) decision
    mean_d = ab["mean_paired_delta_pct"]
    t = ab["t_stat"]
    win = ab["win_rate"]
    memB = ab["median_B_peak_mem_gb"] or 0
    base_eff = ab["median_A_effective_tps"]
    new_eff = ab["median_B_effective_tps"]
    new_dec = ab["median_B_decode_tps"]
    stat_clear = (abs(t) >= 2.5 and win >= 0.75)
    keep = (mean_d > 0) and stat_clear and quality_pass and (memB < 11.0)
    status = "kept" if keep else "reverted"

    notes = (f"paired Δ {mean_d:+.2f}% (t={t:.1f}, win {win*100:.0f}%, n={ab['pairs']}); "
             f"q{args.bits} KV; match_prefix {quality['mean_match_prefix_frac']:.3f} "
             f"(worst {quality['worst_match_prefix_frac']:.3f}); memB {memB:.2f}GB; "
             f"absSpread A {ab['A_effective_spread']*100:.0f}% B {ab['B_effective_spread']*100:.0f}%")
    repro = (f"python runner/experiments/e01_run.py --model {args.model} "
             f"--context {args.context} --workload {args.workload} --pairs {args.pairs} "
             f"--bits {args.bits}")

    log_cmd = [
        sys.executable, "runner/ledger.py", "log", "--id", "e01",
        "--title", f"symmetric KV q{args.bits} @ ctx{args.context}", "--status", status,
        "--model", args.model, "--context", str(args.context), "--workload", args.workload,
        "--baseline-eff", f"{base_eff:.3f}", "--new-eff", f"{new_eff:.3f}",
        "--decode-eff", f"{new_dec:.3f}", "--predicted", "0.10",
        "--limiter-before", "dequant?", "--limiter-after", "dequant?",
        "--spread", f"{ab['B_effective_spread']:.4f}", "--repro", repro, "--notes", notes,
    ]
    if quality_pass:
        log_cmd.append("--quality-pass")
    print("RUN:", " ".join(log_cmd))
    subprocess.run(log_cmd, check=True, cwd=ROOT)

    print("\n========== e01 RESULT ==========")
    print(f"  model: {args.model}  ctx {args.context}  workload {args.workload}")
    print(f"  effective: A(full KV)={base_eff:.2f} -> B(q{args.bits})={new_eff:.2f} tok/s  "
          f"paired Δ {mean_d:+.2f}% (t={t:.1f}, win {win*100:.0f}%)")
    print(f"  decode-only B: {new_dec:.2f} tok/s   peak mem B: {memB:.2f} GB")
    print(f"  quality gate: {'PASS' if quality_pass else 'FAIL'} "
          f"(mean match_prefix {quality['mean_match_prefix_frac']:.3f})")
    print(f"  DECISION: {status.upper()}  (stat_clear={stat_clear}, quality={quality_pass}, mem_ok={memB<11})")


if __name__ == "__main__":
    main()
