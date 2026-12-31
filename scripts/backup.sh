#!/usr/bin/env bash
# Backup .env, config.yaml and a consistent SQLite snapshot of the bot database.
#
# Usage:
#   bash scripts/backup.sh                 # -> ~/telegram-ai-news-bot-backups/
#   bash scripts/backup.sh /path/to/dir    # custom destination
#   BACKUP_DIR=/path/to/dir bash scripts/backup.sh
#
# Environment overrides:
#   BACKUP_DIR   destination directory (or pass as the first argument)
#   DB_FILE      SQLite database path (default: <project>/data/bot.sqlite3)
#   ENV_FILE     .env path (default: <project>/.env)
#   CONFIG_FILE  config.yaml path (default: <project>/config.yaml)
#   PYTHON       Python interpreter with sqlite3 (default: .venv/bin/python, then python3/python)
#
# The archive contains secrets, so it is created with mode 600 and the
# destination directory with mode 700. Never commit backups to git.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DEST="${1:-${BACKUP_DIR:-$HOME/telegram-ai-news-bot-backups}}"
DB_FILE="${DB_FILE:-$PROJECT_DIR/data/bot.sqlite3}"
ENV_FILE="${ENV_FILE:-$PROJECT_DIR/.env}"
CONFIG_FILE="${CONFIG_FILE:-$PROJECT_DIR/config.yaml}"

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$PROJECT_DIR/.venv/bin/python" ]; then
  PY="$PROJECT_DIR/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY="$(command -v python)"
else
  echo "backup: no Python interpreter found; set PYTHON=/path/to/python" >&2
  exit 1
fi

mkdir -p "$DEST"
chmod 700 "$DEST" 2>/dev/null || true

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

if [ -f "$ENV_FILE" ]; then
  cp "$ENV_FILE" "$STAGE/.env"
else
  echo "backup: warning: $ENV_FILE not found" >&2
fi

if [ -f "$CONFIG_FILE" ]; then
  cp "$CONFIG_FILE" "$STAGE/config.yaml"
else
  echo "backup: warning: $CONFIG_FILE not found" >&2
fi

if [ -f "$DB_FILE" ]; then
  # Use the SQLite backup API so WAL content is included consistently even while the bot runs.
  "$PY" - "$DB_FILE" "$STAGE/bot.sqlite3" <<'PY'
import sqlite3
import sys

src = sqlite3.connect(sys.argv[1], timeout=10.0)
dst = sqlite3.connect(sys.argv[2])
try:
    src.backup(dst)
finally:
    dst.close()
    src.close()
PY
else
  echo "backup: warning: $DB_FILE not found" >&2
fi

FILES=()
for name in .env config.yaml bot.sqlite3; do
  if [ -f "$STAGE/$name" ]; then
    FILES+=("$name")
  fi
done
if [ "${#FILES[@]}" -eq 0 ]; then
  echo "backup: nothing to back up (no .env, config.yaml or database found)" >&2
  exit 1
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
ARCHIVE="$DEST/telegram-ai-news-bot-$STAMP.tar.gz"
tar -czf "$ARCHIVE" -C "$STAGE" "${FILES[@]}"
chmod 600 "$ARCHIVE" 2>/dev/null || true
echo "$ARCHIVE"
