"""Daily health message sent to the admin so a dead bot is noticed."""

from __future__ import annotations

import logging

import httpx
from aiogram import Bot

from .config import Settings
from .post import is_http_url
from .repository import Repository
from .timeutil import format_age, format_local, now_ts

log = logging.getLogger(__name__)


def build_daily_health_text(settings: Settings, repo: Repository) -> str:
    now = now_ts()
    paused = repo.is_paused()
    last_collect_raw = repo.get_setting("last_collection_at")
    last_collect = int(last_collect_raw) if last_collect_raw else None
    health = {h["id"]: h for h in repo.source_health()}
    enabled = [s for s in settings.sources if s.effectively_enabled()]
    healthy = 0
    broken: list[str] = []
    for s in enabled:
        h = health.get(s["id"]) if isinstance(s, dict) else health.get(s.id)
        if h and h.get("last_ok_at") and (not h.get("last_error_at") or h["last_ok_at"] >= h["last_error_at"]):
            healthy += 1
        else:
            name = s["name"] if isinstance(s, dict) else s.name
            broken.append(name)
    queue = repo.queue_breakdown()

    lines = [
        "🩺 گزارش سلامت روزانه ربات",
        f"زمان: {format_local(now, settings.timezone)}",
        f"وضعیت: {'⏸ متوقف (pause)' if paused else '▶️ فعال'}",
        f"صف پردازش: {queue['processing']} خبر · کهنه: {queue['stale']}",
        f"منتظر تأیید/ویرایش: {queue['review']} · در نوبت انتشار: {queue['publishing']}",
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


async def ping_healthcheck(settings: Settings, client: httpx.AsyncClient | None = None) -> bool:
    """Send one GET request to HEALTHCHECK_PING_URL when configured.

    Empty setting -> no network call at all. Errors are logged and never raised;
    the URL itself is never logged because it usually contains a secret token.
    """
    url = (settings.healthcheck_ping_url or "").strip()
    if not url:
        return False
    if not is_http_url(url):
        log.warning("healthcheck ping skipped: URL is not http/https")
        return False
    own_client = client is None
    if client is not None:
        http = client
    else:
        from .sources import build_safe_client

        http = build_safe_client(timeout=10.0, follow_redirects=True)
    try:
        response = await http.get(url, timeout=10.0)
        ok = 200 <= int(response.status_code) < 400
        log.info("healthcheck ping done status=%s", response.status_code)
        return ok
    except Exception as exc:  # noqa: BLE001
        log.warning("healthcheck ping failed: %s", type(exc).__name__)
        return False
    finally:
        if own_client:
            await http.aclose()
