# 07 — Auto-Resume Across 5-Hour Usage Windows

The run must survive Claude Code's rolling usage limits and keep going for 2+ days,
unattended. Two layers make this work: (1) **durable on-disk state** so a cold agent
continues seamlessly, and (2) a **wrapper loop** that re-launches the agent and sleeps
through usage-limit windows.

## Layer 1 — durable state (the important part)
The agent's conversation context does NOT persist between sessions. The repo does. So the
agent treats the filesystem as its memory:
- `state/RESUME_STATE.md` — exactly where it stopped, what's mid-flight, the current
  best-stack config, and the immediate next step. Rewritten at the end of every session.
- `state/NEXT_ACTIONS.md` — the prioritized queue.
- `runner/ledger.py` (SQLite) — every experiment, kept/reverted, with metrics.
- `state/DECISIONS_LOG.md` — why things were kept/reverted (append-only).
- `state/SHAREABLE_FINDINGS.md` — the cumulative deliverable.
A fresh agent reading `CLAUDE.md` → `RESUME_STATE.md` → `NEXT_ACTIONS.md` → `ledger status`
can continue with zero chat history. **This design is what makes resume robust; the wrapper
is just automation on top.**

## Layer 2 — the wrapper loop (`autoresume/run_agent.sh`)
Pseudocode:
```
load env; ensure setup/models/baseline done
loop:
  feed autoresume/session_prompt.md to: claude -p --dangerously-skip-permissions --max-turns N
  capture exit code + log
  if results/DONE present: break
  if log shows a usage/rate limit:
      parse the reset time if present, else default sleep 5h15m
      sleep until reset (+ small buffer); continue
  else:
      short sleep (e.g., 60s); continue
persist iteration + timestamps to autoresume/state.json throughout
```
Notes:
- Each cycle is a **fresh bounded session** that reads on-disk state — more robust to context
  limits than relying on `--continue`. (`--continue` is available if you prefer context
  continuity within a window; the wrapper defaults to fresh sessions.)
- The exact `claude` flags depend on the installed Claude Code version — run `claude --help`
  and adjust. `--dangerously-skip-permissions` (or the current equivalent) is required for
  unattended runs; the guardrails in docs/06 constrain what the agent may do with that power.
- `autoresume/com.user.m4lab.plist` is a launchd job (RunAtLoad + KeepAlive) so the wrapper
  survives logout/reboot/crash. Install per `autoresume/README.md`.
- Usage-limit detection is best-effort string matching; tune the patterns in `run_agent.sh`
  to whatever your Claude Code prints when limited. Worst case it just sleeps the default
  window and retries — safe, if slightly slower to resume.

## Sanity
- Keep `caffeinate` running (the wrapper does) so the Mac doesn't sleep mid-run.
- The wrapper logs to `autoresume/logs/`. `make status` shows progress without interrupting.
- If the agent ever can't determine where it is, it must STOP and write the confusion to
  `RESUME_STATE.md` rather than guess.
