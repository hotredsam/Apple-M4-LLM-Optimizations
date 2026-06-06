#!/usr/bin/env bash
# Capture a Metal System Trace around a command, for limiter/occupancy/bandwidth analysis.
# Open the resulting .trace in Instruments to read the GPU counters and ~150 limiters.
# Usage: bash harness/profile_gpu.sh -- python harness/bench.py --model <path> --gen 128 --runs 1
set -euo pipefail
if [[ "${1:-}" != "--" ]]; then
  echo "Usage: bash harness/profile_gpu.sh -- <command to profile>"; exit 1
fi
shift
TRACE="results/traces/trace_$(date +%s).trace"
mkdir -p results/traces
echo "Recording Metal System Trace -> ${TRACE}"
echo "Command: $*"
# xctrace ships with Xcode. The template name must match an installed Instruments template.
xcrun xctrace record \
  --template "Metal System Trace" \
  --output "${TRACE}" \
  --launch -- "$@" || {
    echo "xctrace failed. Ensure full Xcode (not just CLT) is installed and the template exists:";
    echo "  xcrun xctrace list templates";
    exit 1; }
echo "wrote ${TRACE}"
echo "Open with: open '${TRACE}'   (read Occupancy, Memory Bandwidth, and the ALU/FP16/Shader-Launch limiters)"
echo "Reminder: normalize counters against GPU clock — high occupancy at half clock != saturation."
