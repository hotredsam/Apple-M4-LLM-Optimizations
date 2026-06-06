#!/usr/bin/env bash
# Quick health check before a run: venv active, imports work, MLX sees the GPU, machine OK.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -d ".venv" ]]; then source .venv/bin/activate; fi

echo "== python =="; python --version
echo "== imports =="
python - <<'PY'
mods = ["mlx.core", "mlx_lm", "numpy", "yaml"]
ok = True
for m in mods:
    try:
        mod = __import__(m)
        v = getattr(mod, "__version__", "?")
        print(f"  ok  {m} {v}")
    except Exception as e:
        ok = False
        print(f"  FAIL {m}: {e}")
import sys
sys.exit(0 if ok else 1)
PY
imp=$?

echo "== MLX GPU smoke test =="
python - <<'PY'
try:
    import mlx.core as mx
    a = mx.random.normal((1024, 1024)); b = mx.random.normal((1024, 1024))
    c = (a @ b); mx.eval(c)
    print("  ok  matmul on default device:", mx.default_device())
    for fn in ("get_peak_memory",):
        try:
            print("  peak_mem bytes:", getattr(mx, fn)())
        except Exception:
            pass
except Exception as e:
    print("  FAIL MLX smoke test:", e)
PY

echo "== machine identity =="
python harness/sysinfo.py >/dev/null 2>&1 && echo "  ok  base M4 verified" || echo "  WARN sysinfo gate not passing (see python harness/sysinfo.py)"

echo "== claude CLI =="
if command -v "${CLAUDE_BIN:-claude}" >/dev/null 2>&1; then
  echo "  ok  found ${CLAUDE_BIN:-claude}"; "${CLAUDE_BIN:-claude}" --version 2>/dev/null || true
  echo "  (verify headless flags with: ${CLAUDE_BIN:-claude} --help  — then set CLAUDE_FLAGS for autoresume)"
else
  echo "  WARN '${CLAUDE_BIN:-claude}' not on PATH — needed for 'make run' (autoresume)."
fi

[[ $imp -eq 0 ]] && echo "ENV OK" || echo "ENV HAS PROBLEMS (see FAIL lines above)"
