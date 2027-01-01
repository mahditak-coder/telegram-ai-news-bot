"""Entry point: wires everything together and runs the bot forever (Termux-friendly)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.types import BotCommand
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from .auto_publish import AutoPublisher
from .bot import BotContext, build_router
from .config import Settings, load_settings
from .db import Database
from .health import ping_healthcheck, send_daily_health
from .llm import LLMClient
from .logging_setup import setup_logging
from .pipeline import Collector, Processor
from .publisher import Publisher, PublishResult
from .repository import Repository, Status
from .review import card_text, edit_card_safe, retry_keyboard, send_review_card
from .source_manager import SourceManager
from .sources import build_safe_client
from .timeutil import now_ts

log = logging.getLogger(__name__)


async def _finish_pending_approved(
    bot: Bot, repo: Repository, settings: Settings, publisher: Publisher
) -> None:
    """Complete approvals that were saved in DB but not published before a crash."""
    for item in repo.get_items_by_status(Status.APPROVED.value, limit=20):
        item_id = int(item["id"])
        version = int(item["version"])
        try:
            result = await publisher.publish_approved(item_id, version)
        except Exception as exc:  # noqa: BLE001
            log.error("startup publish error item=%s: %s", item_id, type(exc).__name__)
            continue
        fresh = repo.get_item(item_id)
        if not fresh:
            continue
        if result.status == "published":
            header = f"✅ منتشر شد در کانال (شناسهٔ پیام: {result.message_id})"
            kb = None
        elif result.status == "failed":
            header = f"❌ انتشار ناموفق بود\n{result.error}\n{result.detail}"
            plog = repo.get_publish_log(item_id)
            kb = retry_keyboard(item_id, version) if plog and plog.get("state") == "failed_confirmed" else None
        elif result.status == "unconfirmed":
            header = f"⚠️ وضعیت انتشار نامشخص است\n{result.error}\n{result.detail}"
            kb = None
        else:
            header = f"⚠️ انتشار انجام نشد ({result.detail})"
            kb = None
        if fresh.get("review_message_id") and fresh.get("review_chat_id"):
            await edit_card_safe(
                bot, int(fresh["review_chat_id"]), int(fresh["review_message_id"]),
                card_text(fresh, repo.item_sources(item_id), settings, header=header), kb,
            )
        if settings.admin_user_id:
            try:
                await bot.send_message(
                    settings.admin_user_id,
                    f"ℹ️ وضعیت انتشار خبر #{item_id} پس از راه‌اندازی مجدد: {header}",
                )
            except Exception:  # noqa: BLE001
                pass


async def run_bot(settings: Settings | None = None) -> None:
    settings = settings or load_settings()
    settings.validate()
    setup_logging(settings)
    log.info(
        "starting %s | timezone=%s | interval=%smin | no_daily_cap=true | "
        "auto_review=%s/%smin/max%s | "
        "hot_reload=source_catalog | restart_required=timezone,intervals,auto_publish,llm,images,paths",
        "telegram-ai-news-bot", settings.timezone, settings.interval_minutes,
        "on" if settings.auto_publish_enabled else "off",
        settings.auto_publish_interval_minutes, settings.auto_publish_max_per_cycle,
    )

    db = Database(settings.db_path)
    repo = Repository(db, secrets=settings.secrets())
    installed_at = repo.ensure_installed_at()
    repo.sync_sources(settings.sources)
    interrupted = repo.recover_interrupted_publishes()
    if interrupted:
        log.warning("recovered %d interrupted publish(es) as failed/unknown (not auto-resent)", interrupted)
    log.info("installed_at=%s (news older than this are ignored)", installed_at)

    def on_llm_request(provider_id: str, model: str) -> None:
        try:
            repo.bump_daily_counter("llm_requests", tz_name=settings.timezone)
        except Exception:  # noqa: BLE001 - stats must never break model calls
            log.debug("could not bump LLM request counter", exc_info=True)

    def on_llm_error(label: str, detail: str) -> None:
        try:
            from .redaction import sanitize_text

            repo.record_llm_error(label, sanitize_text(detail, settings.secrets()))
        except Exception:  # noqa: BLE001
            log.debug("could not record LLM error", exc_info=True)

    llm = LLMClient.from_settings(
        settings, on_request=on_llm_request, on_error=on_llm_error
    )
    # Shared production client: DNS-pinned transport closes rebinding windows while
    # source fetch/probe still validate each redirect hop through safe_stream().
    http = build_safe_client(
        timeout=httpx.Timeout(settings.request_timeout_seconds),
        headers={"User-Agent": settings.user_agent},
        follow_redirects=True,
    )
    bot = Bot(token=settings.bot_token, default=DefaultBotProperties(parse_mode=None))
    publisher = Publisher(repo, settings, bot=bot, client=http, llm=llm)
    auto_publisher = AutoPublisher(repo, settings, bot, llm, publisher)
    collector = Collector(repo, settings, http)
    source_manager = SourceManager.from_settings(settings, repo=repo)

    async def notify_review(item_id: int) -> bool:
        return (await send_review_card(bot, repo, ctx.settings, item_id)) is not None

    processor = Processor(repo, settings, llm, http, notify_review=notify_review)

    # ---------------- scheduled jobs ----------------
    tz = ZoneInfo(settings.timezone)
    scheduler = AsyncIOScheduler(timezone=tz)

    def reload_catalog_if_changed() -> None:
        """Pick up source edits made by CLI/OpenCode or a manual config edit."""
        try:
            if source_manager.refresh_if_changed():
                live = source_manager.settings
                ctx.settings = live
                collector.settings = live
                processor.settings = live
                publisher.settings = live
                auto_publisher.settings = live
                active = sum(1 for s in live.sources if s.effectively_enabled())
                log.info(
                    "source catalog reloaded from config.yaml: total=%d active=%d",
                    len(live.sources), active,
                )
        except Exception:  # noqa: BLE001 - never let a config reload crash a job
            log.warning("source catalog reload failed", exc_info=True)

    async def job_collect() -> None:
        if repo.is_paused():
            log.info("collector skipped: paused")
            return
        reload_catalog_if_changed()
        try:
            await collector.collect()
        except Exception:  # noqa: BLE001
            log.exception("collector job crashed (will retry next cycle)")

    async def job_process() -> None:
        if repo.is_paused():
            log.info("processor skipped: paused")
            return
        reload_catalog_if_changed()
        try:
            await processor.process_cycle()
        except Exception:  # noqa: BLE001
            log.exception("processor job crashed (will retry next cycle)")

    async def job_auto_publish() -> None:
        if repo.is_paused():
            log.info("auto review skipped: paused")
            return
        reload_catalog_if_changed()
        try:
            report = await auto_publisher.run_cycle()
        except Exception:  # noqa: BLE001
            log.exception("auto review job crashed (will retry next cycle)")
            return
        if report.checked:
            log.info(
                "auto review cycle checked=%d published=%d edited=%d duplicates=%d "
                "held=%d errors=%d publish_failed=%d",
                report.checked, report.published, report.edited, report.duplicates,
                report.held, report.errors, report.publish_failed,
            )

    async def job_health() -> None:
        reload_catalog_if_changed()
        try:
            await send_daily_health(bot, ctx.settings, repo)
        except Exception:  # noqa: BLE001
            log.exception("health job crashed")

    async def job_cleanup() -> None:
        try:
            current = ctx.settings
            removed = repo.cleanup_old_items(now_ts(), current.maintenance_retention_days)
            if removed:
                log.info("maintenance cleanup removed=%d items", removed)
                repo.log_event("cleanup", f"removed={removed} retention_days={current.maintenance_retention_days}")
        except Exception:  # noqa: BLE001
            log.exception("maintenance cleanup job crashed")

    async def job_ping() -> None:
        if not ctx.settings.healthcheck_ping_url:
            return
        try:
            await ping_healthcheck(ctx.settings, http)
        except Exception:  # noqa: BLE001
            log.exception("healthcheck ping job crashed")

    base_now = datetime.now(tz=tz)
    scheduler.add_job(
        job_collect, IntervalTrigger(minutes=settings.interval_minutes, timezone=tz),
        id="collect", max_instances=1, coalesce=True, misfire_grace_time=120,
        next_run_time=base_now + timedelta(seconds=5),
    )
    scheduler.add_job(
        job_process, IntervalTrigger(minutes=settings.process_interval_minutes, timezone=tz),
        id="process", max_instances=1, coalesce=True, misfire_grace_time=120,
        next_run_time=base_now + timedelta(seconds=25),
    )
    scheduler.add_job(
        job_auto_publish,
        IntervalTrigger(minutes=settings.auto_publish_interval_minutes, timezone=tz),
        id="auto_publish", max_instances=1, coalesce=True, misfire_grace_time=300,
        next_run_time=base_now + timedelta(seconds=90),
    )
    hh, mm = (int(x) for x in settings.daily_report_time.split(":"))
    scheduler.add_job(
        job_health, CronTrigger(hour=hh, minute=mm, timezone=tz),
        id="daily_health", max_instances=1, coalesce=True, misfire_grace_time=3600,
    )
    scheduler.add_job(
        job_cleanup, IntervalTrigger(hours=settings.maintenance_interval_hours, timezone=tz),
        id="maintenance_cleanup", max_instances=1, coalesce=True, misfire_grace_time=3600,
        next_run_time=base_now + timedelta(seconds=45),
    )
    if settings.healthcheck_ping_url:
        scheduler.add_job(
            job_ping, CronTrigger(hour=hh, minute=mm, second=30, timezone=tz),
            id="healthcheck_ping", max_instances=1, coalesce=True, misfire_grace_time=3600,
        )

    # ---------------- dispatcher ----------------
    dp = Dispatcher()
    ctx = BotContext(
        settings=settings, repo=repo, llm=llm, publisher=publisher,
        collector=collector, processor=processor, http=http,
        source_manager=source_manager, auto_publisher=auto_publisher,
    )
    dp.include_router(build_router(ctx, bot))

    # ---------------- startup sequence ----------------
    try:
        me = await bot.get_me()
        log.info("bot connected as @%s (id=%s)", me.username, me.id)
    except Exception:  # noqa: BLE001
        log.exception("bot getMe failed at startup; check TELEGRAM_BOT_TOKEN")
    try:
        await bot.set_my_commands([
            BotCommand(command="start", description="داشبورد مدیریت"),
            BotCommand(command="menu", description="منوی مدیریت"),
            BotCommand(command="status", description="وضعیت و آمار"),
            BotCommand(command="test", description="آزمایش خبر"),
            BotCommand(command="doctor", description="سلامت سیستم"),
            BotCommand(command="diag", description="گزارش تشخیصی"),
            BotCommand(command="pause", description="توقف کار خودکار"),
            BotCommand(command="resume", description="ادامهٔ کار خودکار"),
            BotCommand(command="help", description="راهنما"),
        ])
    except Exception as exc:  # noqa: BLE001 - menu is optional
        log.warning("could not set bot commands menu: %s", type(exc).__name__)

    await _finish_pending_approved(bot, repo, settings, publisher)

    scheduler.start()
    log.info(
        "scheduler started: collect every %d min, process every %d min, "
        "auto review every %d min (max %d/cycle, enabled=%s), daily health at %s (%s)",
        settings.interval_minutes, settings.process_interval_minutes,
        settings.auto_publish_interval_minutes, settings.auto_publish_max_per_cycle,
        settings.auto_publish_enabled, settings.daily_report_time, settings.timezone,
    )

    if settings.admin_user_id:
        try:
            await bot.send_message(
                settings.admin_user_id,
                "✅ ربات فعال شد.\nبرای باز کردن داشبورد /start را بزنید.",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("could not send startup message to admin: %s", type(exc).__name__)

    try:
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        log.info("shutting down…")
        try:
            scheduler.shutdown(wait=False)
        except Exception:  # noqa: BLE001
            pass
        await http.aclose()
        try:
            await bot.session.close()
        except Exception:  # noqa: BLE001
            pass
        db.close()
        log.info("shutdown complete")


def main() -> None:
    try:
        asyncio.run(run_bot())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
