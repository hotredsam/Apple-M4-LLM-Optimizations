#!/usr/bin/env bash
# Establish honest baselines for the 4 target models at 3 contexts.
# Plain mlx-lm defaults (NO KV quant, NO wiring) = the "current best stack" starting point.
# warmup=2 absorbs kernel-compile + clock ramp; 5 measured runs -> robust median.
# Writes per-config JSON to results/baselines/ and a CSV summary.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .venv/bin/activate

RUNS="${RUNS:-5}"
WARMUP="${WARMUP:-2}"
COOLDOWN="${COOLDOWN:-6}"
GEN="${GEN:-256}"
WORKLOAD="${WORKLOAD:-essay}"
CONTEXTS="${CONTEXTS:-256 2048 8192}"

MODELS=(
  "mlx-community/Llama-3.2-3B-Instruct-4bit"
  "mlx-community/Qwen3-4B-4bit"
  "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
  "mlx-community/Qwen3-8B-4bit"
)

SUMMARY="results/baselines/SUMMARY.csv"
echo "model,context,eff_tps,decode_tps,ttft_s,peak_mem_gb,eff_bw_GBs,spread_pct,model_gb" > "$SUMMARY"

for REPO in "${MODELS[@]}"; do
  MP=$(python runner/resolve_model.py "$REPO" 2>/dev/null)
  if [[ -z "$MP" ]]; then echo "!! cannot resolve $REPO, skipping"; continue; fi
  SAFE=$(echo "$REPO" | tr '/' '_')
  for C in $CONTEXTS; do
    OUT="results/baselines/${SAFE}_ctx${C}.json"
    echo ">>> baseline $REPO @ ctx $C -> $OUT"
    python harness/bench.py --model "$MP" --context "$C" --gen "$GEN" \
      --runs "$RUNS" --warmup "$WARMUP" --cooldown "$COOLDOWN" \
      --workload "$WORKLOAD" --label baseline --out "$OUT" 2>&1 | tail -6
    # append to CSV via python (parse the JSON we just wrote)
    python - "$OUT" "$REPO" "$C" "$SUMMARY" <<'PY'
import json, sys
out, repo, c, summ = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
try:
    d = json.load(open(out))
    row = [repo, c,
           f"{d.get('median_effective_tps') or 0:.2f}",
           f"{d.get('median_decode_tps') or 0:.2f}",
           f"{d.get('median_ttft_s') or 0:.3f}",
           f"{d.get('median_peak_mem_gb') or 0:.2f}",
           f"{d.get('effective_bandwidth_GBs') or 0:.1f}",
           f"{(d.get('effective_tps_spread') or 0)*100:.1f}",
           f"{d.get('model_gb') or 0:.2f}"]
    open(summ, "a").write(",".join(row) + "\n")
except Exception as e:
    open(summ, "a").write(f"{repo},{c},ERROR,{e}\n")
PY
  done
done

echo ""
echo "=== BASELINE SUMMARY ==="
column -t -s, "$SUMMARY"
echo "DONE_BASELINES"
