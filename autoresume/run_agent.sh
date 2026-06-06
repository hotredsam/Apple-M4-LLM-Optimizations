#!/usr/bin/env bash
# Autonomous, auto-resuming runner for the M4 inference lab.
# - Runs the Claude Code agent in bounded, fresh sessions that read on-disk state.
# - Sleeps through Claude Code's rolling 5-hour usage windows, then resumes.
# - Survives logout/reboot/crash when installed via the launchd plist (see README.md).
#
# IMPORTANT: the exact `claude` CLI flags depend on your installed Claude Code version.
# Run `claude --help` and adjust CLAUDE_FLAGS below. `--dangerously-skip-permissions`
# (or its current equivalent) is required for unattended operation; docs/06_GUARDRAILS.md
# constrains what the agent may do with that power.
set -uo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

LOG_DIR="$REPO_DIR/autoresume/logs"
STATE_FILE="$REPO_DIR/autoresume/state.json"
SESSION_PROMPT="$REPO_DIR/autoresume/session_prompt.md"
DONE_FILE="$REPO_DIR/results/DONE"
mkdir -p "$LOG_DIR" "$REPO_DIR/results"

# --- config (override via env) ---
CLAUDE_BIN="${CLAUDE_BIN:-claude}"
MAX_TURNS="${MAX_TURNS:-200}"                 # agentic turns per session
DEFAULT_LIMIT_SLEEP="${DEFAULT_LIMIT_SLEEP:-18900}"  # 5h15m fallback when limited
BETWEEN_SLEEP="${BETWEEN_SLEEP:-60}"          # short pause between normal sessions
MAX_SESSIONS="${MAX_SESSIONS:-200}"           # hard safety cap over the whole run
# Flags passed to claude headless. Adjust to your version (`claude --help`).
CLAUDE_FLAGS="${CLAUDE_FLAGS:---print --dangerously-skip-permissions --max-turns ${MAX_TURNS}}"

# Keep the Mac awake for the whole run (no-op if already awake / not macOS).
if command -v caffeinate >/dev/null 2>&1; then
  caffeinate -dimsu -w $$ &
fi

write_state() {  # $1=status note
  local sessions="$1"; local note="$2"
  cat > "$STATE_FILE" <<JSON
{
  "updated": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "repo": "$REPO_DIR",
  "sessions_run": $sessions,
  "last_status": "$note"
}
JSON
}

detect_usage_limit() {  # $1=logfile ; returns 0 if a usage/rate limit was hit
  grep -Eiq "usage limit|rate limit|usage cap|you've reached|reached your|limit reached|too many requests|resets at|try again (later|in)|429" "$1"
}

parse_reset_seconds() {  # $1=logfile -> echo seconds to sleep (best-effort), else empty
  # Try to find an explicit "resets at HH:MM" or "in N hours/minutes"; otherwise empty.
  local line secs
  line="$(grep -Eio "resets? (at|in)[^.]*" "$1" | tail -n1 || true)"
  if [[ "$line" =~ ([0-9]+)[[:space:]]*hour ]]; then
    secs=$(( ${BASH_REMATCH[1]} * 3600 + 900 )); echo "$secs"; return
  fi
  if [[ "$line" =~ ([0-9]+)[[:space:]]*min ]]; then
    secs=$(( ${BASH_REMATCH[1]} * 60 + 120 )); echo "$secs"; return
  fi
  echo ""   # caller falls back to DEFAULT_LIMIT_SLEEP
}

echo "=== m4-inference-lab autoresume runner ==="
echo "repo: $REPO_DIR"
echo "claude flags: $CLAUDE_FLAGS"
echo "logs: $LOG_DIR"

sessions=0
while :; do
  if [[ -f "$DONE_FILE" ]]; then
    echo "DONE file present — project complete. Stopping."
    write_state "$sessions" "done"
    break
  fi
  if (( sessions >= MAX_SESSIONS )); then
    echo "Reached MAX_SESSIONS=$MAX_SESSIONS safety cap. Stopping."
    write_state "$sessions" "max_sessions_cap"
    break
  fi

  sessions=$((sessions+1))
  ts="$(date +%Y%m%d_%H%M%S)"
  log="$LOG_DIR/session_${ts}.log"
  echo "--- session #$sessions @ $ts -> $log ---"
  write_state "$sessions" "running"

  # Fresh bounded session; the agent reads on-disk state and does the next experiment.
  # (Use `--continue`/`-c` instead of --print if you prefer context continuity within a window.)
  "$CLAUDE_BIN" $CLAUDE_FLAGS "$(cat "$SESSION_PROMPT")" >"$log" 2>&1
  code=$?
  echo "session #$sessions exited with code $code"

  if [[ -f "$DONE_FILE" ]]; then
    echo "Agent signaled DONE."; write_state "$sessions" "done"; break
  fi

  if detect_usage_limit "$log"; then
    sleep_secs="$(parse_reset_seconds "$log")"
    [[ -z "$sleep_secs" ]] && sleep_secs="$DEFAULT_LIMIT_SLEEP"
    echo "Usage limit detected. Sleeping ${sleep_secs}s (~$(( sleep_secs/3600 ))h) until window resets."
    write_state "$sessions" "sleeping_usage_limit_${sleep_secs}s"
    sleep "$sleep_secs"
    continue
  fi

  # Non-limit exit: brief pause then continue (covers normal completion of a session,
  # transient errors, etc.). The agent's on-disk state carries progress forward.
  echo "Pausing ${BETWEEN_SLEEP}s before next session."
  write_state "$sessions" "between_sessions"
  sleep "$BETWEEN_SLEEP"
done

echo "=== runner stopped after $sessions sessions ==="
