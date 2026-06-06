#!/usr/bin/env bash
# Capture CPU/GPU power + thermal during a benchmark (needs sudo). tok/s-per-watt context.
# Usage: sudo bash harness/power.sh 60   # sample for ~60s at 1s intervals
set -euo pipefail
SECS="${1:-30}"
N=$(( SECS ))
OUT="results/power_$(date +%s).txt"
mkdir -p results
echo "Sampling power for ${SECS}s -> ${OUT} (requires sudo)."
sudo powermetrics --samplers cpu_power,gpu_power,thermal -i 1000 -n "${N}" > "${OUT}" 2>/dev/null || {
  echo "powermetrics failed (need sudo / supported on this macOS?)."; exit 1; }
echo "GPU power lines:"; grep -i "GPU Power" "${OUT}" | tail -n 5 || true
echo "wrote ${OUT}"
