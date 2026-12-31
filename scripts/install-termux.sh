#!/usr/bin/env bash
# One-shot Termux installer for telegram-ai-news-bot.
# Usage: bash scripts/install-termux.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

echo "==> telegram-ai-news-bot installer"
echo "    project: $PROJECT_DIR"

if [ -z "${PREFIX:-}" ] || [ ! -d "$PREFIX" ]; then
  echo "ERROR: This script must be run inside Termux (PREFIX is not set)." >&2
  exit 1
fi

echo "==> [1/6] Installing system packages (python, sqlite, git, termux-services, build tools)…"
pkg update -y >/dev/null 2>&1 || true
pkg install -y python git sqlite termux-services rust clang binutils libffi openssl >/dev/null

PY_VER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "    python version: $PY_VER"
python3 - <<'PY'
import sys
if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11+ is required")
PY

echo "==> [2/6] Creating virtual environment (.venv)…"
if [ ! -x ".venv/bin/python" ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1 || true

echo "==> [3/6] Installing Python dependencies…"
echo "    NOTE: on Termux/Android the first install may compile pydantic-core with Rust; it can take 10-20 minutes."
.venv/bin/python -m pip install -r requirements.txt

echo "==> [4/6] Preparing .env, data and logs…"
mkdir -p data logs
if [ ! -f ".env" ]; then
  cp .env.example .env
  chmod 600 .env
  echo "    .env created from .env.example (permissions 600)."
  echo "    ⚠️  Edit .env and fill in your tokens/keys, then run: .venv/bin/python -m app.doctor"
else
  chmod 600 .env || true
  echo "    .env already exists; left untouched."
fi
chmod +x scripts/run.sh scripts/install-termux.sh scripts/termux-boot.sh 2>/dev/null || true

echo "==> [5/6] Installing termux-services service and Termux:Boot script…"
SERVICE_DIR="$PREFIX/var/service/telegram-ai-news-bot"
mkdir -p "$SERVICE_DIR/log"
cat > "$SERVICE_DIR/run" <<EOF
#!/data/data/com.termux/files/usr/bin/sh
exec 2>&1
exec "$PROJECT_DIR/scripts/run.sh"
EOF
cat > "$SERVICE_DIR/log/run" <<EOF
#!/data/data/com.termux/files/usr/bin/sh
mkdir -p "$PROJECT_DIR/logs"
exec svlogd -tt "$PROJECT_DIR/logs/service"
EOF
chmod +x "$SERVICE_DIR/run" "$SERVICE_DIR/log/run"
mkdir -p "$PROJECT_DIR/logs/service"
rm -f "$SERVICE_DIR/down" 2>/dev/null || true
if [ -f "$PREFIX/etc/profile.d/start-services.sh" ]; then
  # Sets SVDIR/SVDIR and starts the termux-services daemon (runsvdir) if needed.
  # shellcheck disable=SC1090
  . "$PREFIX/etc/profile.d/start-services.sh" >/dev/null 2>&1 || true
fi
if [ -z "${SVDIR:-}" ]; then
  export SVDIR="$PREFIX/var/service"
fi
# Give runsvdir a moment to pick up the new service directory.
for _ in 1 2 3 4 5 6 7 8 9 10; do
  if sv status telegram-ai-news-bot >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
if command -v sv-enable >/dev/null 2>&1; then
  sv-enable telegram-ai-news-bot >/dev/null 2>&1 || true
fi
if command -v sv >/dev/null 2>&1; then
  sv up telegram-ai-news-bot >/dev/null 2>&1 || true
fi
sleep 1
if command -v sv >/dev/null 2>&1 && sv status telegram-ai-news-bot 2>/dev/null | grep -q '^run:'; then
  echo "    service is running under termux-services (check: sv status telegram-ai-news-bot)"
else
  echo "    runsvdir is not supervising the service yet; starting scripts/run.sh in the background for now."
  nohup "$PROJECT_DIR/scripts/run.sh" >> "$PROJECT_DIR/logs/supervisor.log" 2>&1 &
fi

BOOT_DIR="$HOME/.termux/boot"
mkdir -p "$BOOT_DIR"
BOOT_SCRIPT="$BOOT_DIR/telegram-ai-news-bot.sh"
sed -e "s|__PROJECT_DIR__|$PROJECT_DIR|g" -e "s|__PREFIX__|$PREFIX|g" "scripts/termux-boot.sh" > "$BOOT_SCRIPT"
chmod +x "$BOOT_SCRIPT"
echo "    boot script: $BOOT_SCRIPT"

echo "==> [6/6] Done."
echo
echo "Next steps:"
echo "  1) Make sure .env has TELEGRAM_BOT_TOKEN, ADMIN_USER_ID, CHANNEL_ID and model keys."
echo "  2) Test everything:  .venv/bin/python -m app.doctor"
echo "  3) Start the service: sv up telegram-ai-news-bot   (or: bash scripts/run.sh)"
echo "  4) Open Termux:Boot once and disable battery optimization for Termux and Termux:Boot."
