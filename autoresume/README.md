# Auto-resume: keep the agent running for 2+ days across 5-hour windows

Two layers (see ../docs/07_AUTORESUME.md for the rationale):
1. **Durable on-disk state** (`../state/*.md` + the ledger) so any fresh agent continues
   seamlessly — this is the real mechanism.
2. **This wrapper** re-launches the agent and sleeps through usage-limit windows.

## Run it (simplest)
```bash
# from the repo root
make run
# which is just:  bash autoresume/run_agent.sh
```
Leave it running. It launches one bounded Claude Code session at a time, each of which reads
the repo state and does the next experiment, then sleeps ~5h whenever it hits the usage limit
and resumes automatically.

## Run it (survives logout/reboot/crash) — launchd
1. Open `com.user.m4lab.plist`, replace every `/ABSOLUTE/PATH/TO` and ensure `claude` is on
   the `PATH` in `EnvironmentVariables`.
2. Install:
   ```bash
   cp autoresume/com.user.m4lab.plist ~/Library/LaunchAgents/
   launchctl load  ~/Library/LaunchAgents/com.user.m4lab.plist
   launchctl start com.user.m4lab
   ```
3. Watch: `tail -f autoresume/logs/session_*.log` and `cat autoresume/state.json`.
4. Stop when done:
   ```bash
   launchctl stop   com.user.m4lab
   launchctl unload ~/Library/LaunchAgents/com.user.m4lab.plist
   ```

## Tuning
Environment overrides for `run_agent.sh`:
- `CLAUDE_BIN` — path to the Claude Code CLI (default `claude`).
- `CLAUDE_FLAGS` — headless flags; **verify against `claude --help`**. Default uses
  `--print --dangerously-skip-permissions --max-turns 200`. Older/newer versions may use
  different flag names; adjust here.
- `MAX_TURNS` — agentic turns per session (default 200).
- `DEFAULT_LIMIT_SLEEP` — fallback sleep when a usage limit is detected but no reset time is
  parseable (default 18900 s = 5h15m).
- `BETWEEN_SLEEP` — pause between normal sessions (default 60 s).
- `MAX_SESSIONS` — global safety cap (default 200).

## How "done" works
The agent creates `results/DONE` only when the project's definition of done is met and
findings are written + re-validated. The runner then stops. With launchd's KeepAlive, unload
the job after you see `DONE` to prevent relaunch.

## Safety
Because the agent runs with skip-permissions, the guardrails in ../docs/06_GUARDRAILS.md are
the safety boundary: no destructive commands outside `results/tmp/`, no network beyond
model/tool downloads, no system config changes, never delete the ledger. The agent is
instructed to work in small, reversible steps and to STOP and write to RESUME_STATE.md if it
is ever unsure where it is.
