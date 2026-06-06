#!/usr/bin/env bash
# Download the four target models (4-bit MLX) plus reference builds for the quality gate.
# Uses huggingface_hub. Run from repo root: bash scripts/download_models.sh
# Override the model cache with HF_HOME if you want them outside ~/.cache.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -d ".venv" ]]; then source .venv/bin/activate; fi

# 4-bit targets (the optimization subjects). Adjust repo names if mlx-community paths change.
TARGETS=(
  "mlx-community/Llama-3.2-3B-Instruct-4bit"
  "mlx-community/Qwen3-4B-4bit"
  "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"
  "mlx-community/Qwen3-8B-4bit"
)

# References for the KL quality gate. bf16 for the small models (they fit); for the 8B models
# bf16 (~16GB) will NOT fit alongside everything in 16GB — use the highest-precision build that
# fits (e.g. 8-bit) as the reference and NOTE that in your writeups. Edit as needed.
REFERENCES=(
  "mlx-community/Llama-3.2-3B-Instruct-bf16"
  "mlx-community/Qwen3-4B-bf16"
  # 8B references are optional / memory-constrained on 16GB; uncomment if you have headroom:
  # "mlx-community/Meta-Llama-3.1-8B-Instruct-8bit"
  # "mlx-community/Qwen3-8B-8bit"
)

dl() {
  local repo="$1"
  echo ">>> downloading $repo"
  python - "$repo" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo = sys.argv[1]
try:
    p = snapshot_download(repo_id=repo)
    print("   ->", p)
except Exception as e:
    print("   !! failed:", e)
    print("   (check the exact repo name on huggingface.co/mlx-community)")
PY
}

echo "=== target models (4-bit) ==="
for m in "${TARGETS[@]}"; do dl "$m"; done
echo "=== reference models (for quality gate) ==="
for m in "${REFERENCES[@]}"; do dl "$m"; done

echo ""
echo "Done. Models are in the HF cache (default ~/.cache/huggingface). Pass the repo id or"
echo "local path to harness/bench.py --model. Next: 'make baseline'."
