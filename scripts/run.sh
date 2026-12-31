#!/usr/bin/env bash
# Run the bot forever, restarting after crashes, holding a Termux wake lock.
# Single instance is enforced with flock on data/bot.lock.
# TERM/INT (from `sv restart`/`sv down`/Termux:Boot) are forwarded to the Python
# process so aiogram can stop polling and close the DB cleanly.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR" || exit 1

PYTHON="${PYTHON:-$PROJECT_DIR/.venv/bin/python}"
if [ ! -x "$PYTHON" ]; then
  echo "Python venv not found at $PYTHON. Run scripts/install-termux.sh first." >&2
  exit 1
fi

mkdir -p data logs
LOCK_FILE="$PROJECT_DIR/data/bot.lock"
exec 9>"$LOCK_FILE"
if command -v flock >/dev/null 2>&1; then
  # If another instance holds the lock, wait (do not exit fast: sv would restart-loop).
  WAITED=0
  until flock -n 9; do
    if [ "$WAITED" -eq 0 ]; then
      echo "[$(date '+%Y-%m-%d %H:%M:%S')] another instance is running; waiting for lock..." >> "$PROJECT_DIR/logs/supervisor.log"
      WAITED=1
    fi
    sleep 15
  done
fi

# Hold the Termux wake lock so Android does not suspend the CPU while the bot runs.
# We intentionally never call termux-wake-unlock here: other boot scripts / services
# on the same device may rely on the same wake lock.
if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock >/dev/null 2>&1 || true
fi

SUP_LOG="$PROJECT_DIR/logs/supervisor.log"
CHILD_PID=""

note() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$SUP_LOG"
}

shutdown() {
  if [ -n "$CHILD_PID" ] && kill -0 "$CHILD_PID" 2>/dev/null; then
    kill -TERM "$CHILD_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
      kill -0 "$CHILD_PID" 2>/dev/null || break
      sleep 0.5
    done
    if kill -0 "$CHILD_PID" 2>/dev/null; then
      kill -KILL "$CHILD_PID" 2>/dev/null || true
    fi
    wait "$CHILD_PID" 2>/dev/null || true
  fi
  exit 0
}
trap shutdown TERM INT HUP

while true; do
  # Keep the supervisor log small (rotate by trimming).
  if [ -f "$SUP_LOG" ] && [ "$(wc -c < "$SUP_LOG" 2>/dev/null || echo 0)" -gt 1048576 ]; then
    tail -c 262144 "$SUP_LOG" > "$SUP_LOG.tmp" 2>/dev/null && mv "$SUP_LOG.tmp" "$SUP_LOG" || true
  fi
  note "starting bot ($("$PYTHON" --version 2>&1))..."
  "$PYTHON" -m app.main >> "$SUP_LOG" 2>&1 &
  CHILD_PID=$!
  wait "$CHILD_PID"
  code=$?
  CHILD_PID=""
  note "bot exited with code $code; restarting in 5s"
  sleep 5 &
  wait $!
done
