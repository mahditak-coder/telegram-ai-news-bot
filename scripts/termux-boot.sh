#!/data/data/com.termux/files/usr/bin/sh
# Termux:Boot script — installed to ~/.termux/boot/telegram-ai-news-bot.sh
# The project path and PREFIX placeholders below are filled in by scripts/install-termux.sh
PROJECT_DIR="__PROJECT_DIR__"
PREFIX="${PREFIX:-__PREFIX__}"
export PREFIX
PATH="$PREFIX/bin:$PATH"
export PATH

termux-wake-lock 2>/dev/null || true
mkdir -p "$PROJECT_DIR/logs" "$PROJECT_DIR/data"

# Start termux-services' runsvdir if needed (this only starts termux-services itself).
if [ -f "$PREFIX/etc/profile.d/start-services.sh" ]; then
  # shellcheck disable=SC1090
  . "$PREFIX/etc/profile.d/start-services.sh" >/dev/null 2>&1 || true
  sleep 2
fi

# Prefer the supervised service; fall back to the restart-loop runner.
if command -v sv >/dev/null 2>&1; then
  sv up telegram-ai-news-bot >/dev/null 2>&1 || true
fi
sleep 1
if ! sv status telegram-ai-news-bot 2>/dev/null | grep -q '^run:'; then
  # runsvdir is not supervising the service (yet): start the restart-loop runner directly.
  # flock in run.sh prevents a duplicate instance if the service starts later.
  nohup "$PROJECT_DIR/scripts/run.sh" >> "$PROJECT_DIR/logs/supervisor.log" 2>&1 &
fi
exit 0
