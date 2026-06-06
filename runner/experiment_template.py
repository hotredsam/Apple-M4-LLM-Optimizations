#!/usr/bin/env python3
"""TEMPLATE for one experiment. Copy to runner/experiments/eNN_<slug>.py and fill in.

The agent implements the actual change (a flag, a patched kernel, a layout, etc.), then this
script: (1) measures the CURRENT BEST STACK as the baseline, (2) measures the stack WITH the
change, (3) runs the quality gate, (4) applies the decision rule, (5) logs to the ledger.

Keep each experiment ONE variable. Make the change reversible (git branch or saved patch).
"""
import subprocess
import sys

EXP_ID = "eNN"
TITLE = "describe the change"
PREDICTED_PCT = 0.05            # your hypothesis, for surprise tracking
TRACK = "lossless"             # or "fast"
MODEL = "mlx-community/Qwen3-8B-4bit"
REFERENCE = "mlx-community/Qwen3-8B-bf16"   # for the KL gate (use best-that-fits for 8B)
CONTEXT = 2048
WORKLOAD = "essay"
RUNS = 5


def bench(extra_args):
    """Run bench.py and return the parsed JSON dict (median effective tok/s, etc.)."""
    import json, glob, os, time
    out = f"results/_tmp_{EXP_ID}_{int(time.time())}.json"
    cmd = ["python", "harness/bench.py", "--model", MODEL, "--context", str(CONTEXT),
           "--workload", WORKLOAD, "--runs", str(RUNS), "--out", out] + extra_args
    subprocess.run(cmd, check=True)
    with open(out) as f:
        return json.load(f)


def quality():
    cmd = ["python", "harness/quality.py", "--candidate", MODEL, "--reference", REFERENCE,
           "--track", TRACK, "--out", f"results/_q_{EXP_ID}.json"]
    r = subprocess.run(cmd)
    return r.returncode == 0  # 0 == passed


def log(status, baseline_eff, new_eff, kl, passed, limiter_before, limiter_after, repro, notes):
    cmd = ["python", "runner/ledger.py", "log", "--id", EXP_ID, "--title", TITLE,
           "--status", status, "--model", MODEL, "--context", str(CONTEXT),
           "--workload", WORKLOAD, "--predicted", str(PREDICTED_PCT),
           "--limiter-before", limiter_before, "--limiter-after", limiter_after,
           "--repro", repro, "--notes", notes]
    if baseline_eff is not None: cmd += ["--baseline-eff", str(baseline_eff)]
    if new_eff is not None: cmd += ["--new-eff", str(new_eff)]
    if kl is not None: cmd += ["--kl", str(kl)]
    if passed: cmd += ["--quality-pass"]
    subprocess.run(cmd, check=True)


def main():
    # 1) baseline = current best stack (the change is OFF here)
    base = bench(extra_args=[])           # <-- ensure the change is disabled for this run
    baseline_eff = base["median_effective_tps"]
    spread = base["effective_tps_spread"]
    if spread > 0.02:
        print("Baseline spread > 2% — fix harness noise before trusting this experiment.")
        sys.exit(1)

    # 2) with the change ON  (the agent wires the change behind this flag/env/patch)
    new = bench(extra_args=[])            # <-- enable the change here (e.g. --kv-bits 8)
    new_eff = new["median_effective_tps"]

    # 3) quality gate
    passed = quality()

    # 4) decision rule: keep iff effective improves by > spread AND quality passes AND mem ok
    improved = (new_eff - baseline_eff) / baseline_eff
    mem_ok = (new["median_peak_mem_gb"] or 0) < 11.0
    keep = improved > max(spread, 0.005) and passed and mem_ok
    status = "kept" if keep else "reverted"

    # 5) log (fill limiter_before/after from a Metal trace if you captured one)
    log(status, baseline_eff, new_eff, kl=None, passed=passed,
        limiter_before="unknown", limiter_after="unknown",
        repro="see runner/experiments/%s.py" % EXP_ID,
        notes="auto-logged by template; edit with limiter + KL details")

    print(f"{EXP_ID} {status}: {baseline_eff:.2f} -> {new_eff:.2f} tok/s ({improved*100:+.1f}%), "
          f"quality {'PASS' if passed else 'FAIL'}, mem_ok={mem_ok}")
    if not keep:
        print("Reverting the change now (undo your edit / git checkout).")


if __name__ == "__main__":
    main()
