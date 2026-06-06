# 06 — Guardrails

Hard rules. Violating these wastes the budget or produces non-shareable (wrong) results.

## Correctness & quality
- The quality gate (`harness/quality.py`) is mandatory for every keeper. Lossless track:
  KL ≈ 0 vs the bf16 reference. Fast track: KL < 1%. No NaNs. Deterministic at temp 0.
- Never trade quality for speed silently. If a change is fast but degrades KL beyond the
  track's limit, it is a REVERT, or it is documented as a separate "fast/lossy" profile —
  never folded into the lossless number.

## Memory (16 GB is hard)
- Practical weight budget ≈ 10–11 GB after macOS + display. Plan model + draft + KV
  explicitly before running. OOM or heavy swap ⇒ automatic revert.
- 8B bf16 (~16 GB) will NOT coexist with a draft model + KV. DFlash and bf16-target tricks
  are 3B/4B-only on this machine unless you offload — document the constraint, don't fight it.
- KV-cache quant is an enabler of fitting context as much as a speed lever; treat the two
  benefits separately in writeups.

## Measurement honesty
- Headline EFFECTIVE tok/s. Always record decode-only alongside, never instead.
- Re-measure everything on THIS machine; ignore published "M4" numbers (usually Pro/Max).
- ≥3 runs, cooldowns, headless. Report spread. Pin tool/OS build numbers.
- Decide the bound (docs/04) before choosing a lever; don't apply bandwidth tricks to a
  compute-bound kernel or vice versa.

## Scope
- This machine only. Reject portability. A win that's M4-specific is the goal.
- batch=1 latency, not multi-user throughput.
- Do NOT chase the ANE for decode. Do NOT make decode CPU-bound via AMX/SME.
- Stay at 4-bit weights for dense 4–8B unless explicitly exploring protected 3-bit.

## Filesystem & safety
- Never edit files under read-only mounts. Never delete `results/ledger.sqlite`.
- Before destructive edits, save a patch or branch so any change is reversible.
- The autoresume wrapper runs the agent with `--dangerously-skip-permissions`; therefore the
  agent must be conservative with shell commands: no `rm -rf` outside the repo's
  `results/tmp/`, no network calls beyond model/tool downloads, no system config changes.
- Keep the venv and models inside the repo (or a configured cache) so state is self-contained.

## Reporting
- A keeper isn't a keeper until it's been re-measured in the full stack and written up with
  exact repro steps in `state/SHAREABLE_FINDINGS.md`.
- The aggregate speedup is the freshly-measured full stack, never a product of per-item
  deltas.
- Log negative results too — they're part of the shareable knowledge.
