#!/usr/bin/env bash
# Run the bot forever, restarting after crashes, holding a Termux wake lock.
# Single instance is enforced with flock on data/bot.lock.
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

if command -v termux-wake-lock >/dev/null 2>&1; then
  termux-wake-lock || true
fi
cleanup() {
  if command -v termux-wake-unlock >/dev/null 2>&1; then
    termux-wake-unlock || true
  fi
}
trap cleanup EXIT

SUP_LOG="$PROJECT_DIR/logs/supervisor.log"
while true; do
  # Keep the supervisor log small (rotate by trimming).
  if [ -f "$SUP_LOG" ] && [ "$(wc -c < "$SUP_LOG" 2>/dev/null || echo 0)" -gt 1048576 ]; then
    tail -c 262144 "$SUP_LOG" > "$SUP_LOG.tmp" 2>/dev/null && mv "$SUP_LOG.tmp" "$SUP_LOG" || true
  fi
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] starting bot (python: $("$PYTHON" --version 2>&1))..." >> "$SUP_LOG"
  "$PYTHON" -m app.main >> "$SUP_LOG" 2>&1
  code=$?
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] bot exited with code $code; restarting in 5s" >> "$SUP_LOG"
  sleep 5
done
