#!/usr/bin/env bash
# One-time environment setup for the M4 inference lab. Creates a venv, installs MLX + tools,
# then verifies the machine is the intended base M4. Run from the repo root: bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
  echo "This project targets an Apple-Silicon Mac (base M4 Mac mini). Aborting."; exit 1
fi

PYTHON="${PYTHON:-python3}"
echo "Using $($PYTHON --version)"

if [[ ! -d ".venv" ]]; then
  echo "Creating venv at .venv"
  "$PYTHON" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip wheel
echo "Installing requirements (mlx, mlx-lm, numpy, pyyaml, huggingface_hub)..."
pip install -r requirements.txt

echo ""
echo "Verifying machine identity (must be a BASE M4)..."
python harness/sysinfo.py || {
  echo "sysinfo gate failed — record the mismatch in state/RESUME_STATE.md before proceeding.";
  exit 2; }

echo ""
echo "Setup complete. Next: 'make models' to download the target models, then 'make baseline'."
echo "Reminder: activate the venv in new shells with:  source .venv/bin/activate"
