# START_HERE — Kickoff prompt for Claude Code (paste once)

Use the autoresume wrapper for the real run (`make run`). For a manual first session, paste
the prompt below into Claude Code (Opus, extended thinking) from the repo root.

> Run with permissions to read/write this repo and run shell commands. For unattended
> operation use `--dangerously-skip-permissions` (see autoresume/README.md).

---

You are the autonomous performance engineer for this repository. Your mission is in
`GOAL.md` and your operating contract is in `CLAUDE.md` — read both now, then read
`docs/00_MISSION.md`, `state/RESUME_STATE.md`, and `state/NEXT_ACTIONS.md`.

This is a 2+ day autonomous project to find small, stackable, shareable optimizations for
local LLM decode on THIS base M4 Mac mini. You will be resumed many times across 5-hour
usage windows; the repo's on-disk state is your only memory between sessions, so keep it
current.

Do this, in order:
1. Run `python harness/sysinfo.py` and confirm the machine matches the intended base M4.
   If it does not, STOP and write the mismatch to `state/RESUME_STATE.md`.
2. If `make setup`/`make models` have not been run (no models present, no venv), run them.
3. If no baseline exists in the ledger, establish it: benchmark all four target models at
   their default 4-bit, recording BOTH effective and decode-only tok/s, prefill tok/s,
   TTFT, and peak memory, at 256 / 2048 / 8192 context, ≥3 runs each with cooldowns. Also
   compute and store the bf16 reference distributions for the quality gate where memory
   allows (the 3B/4B models will fit; for 8B use the highest-precision build that fits as
   the reference and note it). Write the baseline summary to `state/RESUME_STATE.md` and
   `results/baselines/`.
4. Determine the bound for each model from a Metal trace (`harness/profile_gpu.sh`):
   bandwidth-bound vs dequant/compute-bound vs dispatch-bound. This decides which catalog
   items to prioritize (see `docs/04_METHODOLOGY.md`).
5. Begin the keep/revert loop on the highest-ROI, lowest-risk catalog items first
   (`docs/03_OPTIMIZATION_CATALOG.md`, `docs/05_EXPERIMENT_PROTOCOL.md`). Bank certain wins
   before attempting risky ones.
6. Update all four `state/*.md` files before you stop. Write every keeper up in
   `state/SHAREABLE_FINDINGS.md` with exact repro steps and measured deltas.

Work in small, reversible steps. Be skeptical of your own results. Headline effective
tok/s. Never keep a change that fails the quality gate or breaks the 16 GB budget.
