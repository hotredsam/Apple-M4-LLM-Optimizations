#!/usr/bin/env python3
"""Resolve an HF repo id to its local snapshot dir in the HF cache.

bench.py infers model_gb (and thus effective bandwidth) only when --model is a local
directory. mlx_lm.load() accepts either, so we always feed it the resolved local path.

Usage:
  python runner/resolve_model.py mlx-community/Qwen3-8B-4bit   # prints the snapshot dir
"""
import sys
from huggingface_hub import snapshot_download


def resolve(repo_id: str) -> str:
    # local_files_only avoids any network hit; the model must already be cached.
    return snapshot_download(repo_id=repo_id, local_files_only=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: resolve_model.py <hf-repo-id>", file=sys.stderr)
        sys.exit(2)
    print(resolve(sys.argv[1]))
