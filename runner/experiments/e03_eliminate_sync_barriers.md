# e03 — Eliminate per-layer mx.eval()/synchronize barriers  (spec, agent to implement)

**Bound targeted:** dispatch. **Expected:** 5–20%. **Maturity:** reverse-engineered.

## Why
Decode launches many tiny Metal kernels with per-layer CPU↔GPU synchronization. Independent
projects report decode being substantially dispatch-bound (e.g., "2 raw kernel calls × 28
layers = 56 sync barriers per forward pass"). Removing forced per-layer `mx.eval()` /
`synchronize()` and letting MLX's lazy graph batch more work before materializing can recover
several percent without touching numerics.

## How (sketch)
1. Profile a decode step with `harness/profile_gpu.sh`; confirm Shader Launch limiter high or
   CPU sync dominates the timeline (if not, deprioritize — you're not dispatch-bound).
2. In the generation loop / model forward, find places that force evaluation each layer or
   each token. Defer `mx.eval` to once per token (or fuse the per-layer elementwise ops).
3. Consider fusing conv/act, qkv-split+norm, and the dequant+matvec boundary so fewer kernels
   launch per layer.
4. Re-measure effective tok/s vs the best stack; run the quality gate (numerics must be
   identical → KL ≈ 0); keep iff it beats spread and passes.

## Measure / decision
- effective tok/s delta on `essay` (decode-dominated) and `chat`.
- KL gate must be ~0 (this is a plumbing change, not a numeric one).
- Keep iff improvement > run-to-run spread and quality unchanged. Log to ledger as e03.

## Repro to record
- the exact diff / branch, the trace before/after (sync barrier count), and the commands.
