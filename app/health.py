"""Daily health message sent to the admin so a dead bot is noticed."""

from __future__ import annotations

import logging

from aiogram import Bot

from .config import Settings
from .repository import Repository
from .timeutil import format_age, format_local, now_ts

log = logging.getLogger(__name__)


def build_daily_health_text(settings: Settings, repo: Repository) -> str:
    now = now_ts()
    paused = repo.is_paused()
    last_collect_raw = repo.get_setting("last_collection_at")
    last_collect = int(last_collect_raw) if last_collect_raw else None
    health = {h["id"]: h for h in repo.source_health()}
    enabled = [s for s in settings.sources if s.enabled]
    healthy = 0
    broken: list[str] = []
    for s in enabled:
        h = health.get(s["id"]) if isinstance(s, dict) else health.get(s.id)
        if h and h.get("last_ok_at") and (not h.get("last_error_at") or h["last_ok_at"] >= h["last_error_at"]):
            healthy += 1
        else:
            name = s["name"] if isinstance(s, dict) else s.name
            broken.append(name)

    lines = [
        "🩺 گزارش سلامت روزانه ربات",
        f"زمان: {format_local(now, settings.timezone)}",
        f"وضعیت: {'⏸ متوقف (pause)' if paused else '▶️ فعال'}",
        f"صف کاری: {repo.queue_count()} خبر",
        f"آخرین جمع‌آوری: {format_local(last_collect, settings.timezone)} ({format_age(last_collect, now)})",
        f"منابع سالم: {healthy}/{len(enabled)}",
    ]
    if broken:
        lines.append("منابع مشکل‌دار: " + "، ".join(broken[:10]) + ("…" if len(broken) > 10 else ""))
    if enabled and healthy / len(enabled) < settings.feeds_ok_ratio_warn:
        lines.append("⚠️ نسبت منابع سالم پایین است؛ فیدها/اینترنت را با /doctor بررسی کنید.")
    if last_collect:
        stale_after = max(3600, int(settings.interval_minutes * 3 * 60))
        if now - last_collect > stale_after:
            lines.append("⚠️ آخرین جمع‌آوری قدیمی‌تر از حد انتظار است؛ لاگ‌ها را بررسی کنید.")
    else:
        lines.append("⚠️ هنوز جمع‌آوری‌ای انجام نشده است.")
    if paused:
        lines.append("یادآوری: ربات در حالت توقف است؛ برای ادامه /resume را بزنید.")
    published_today = repo.count_published_today(
        now - 86400, now + 1
    )
    lines.append(f"منتشرشده در ۲۴ ساعت گذشته: {published_today}")
    return "\n".join(lines)


async def send_daily_health(bot: Bot, settings: Settings, repo: Repository) -> bool:
    if not settings.admin_user_id:
        return False
    text = build_daily_health_text(settings, repo)
    try:
        await bot.send_message(settings.admin_user_id, text)
        log.info("daily health message sent")
        return True
    except Exception as exc:  # noqa: BLE001
        log.error("daily health message failed: %s", type(exc).__name__)
        return False
