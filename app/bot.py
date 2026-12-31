"""Admin bot: commands, review cards, editing, rewrite-again, approve/reject/publish."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

import httpx
from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message

from .config import Settings
from .dedup import normalize_title, normalize_url
from .doctor import format_report, run_doctor, split_message
from .llm import AllModelsFailed, LLMClient
from .pipeline import Collector, Processor
from .post import esc, fa_digits
from .publisher import PublishResult, Publisher
from .repository import ItemDraft, Repository, STATUS_LABELS_FA, Status, seen_keys
from .review import (
    card_text,
    edit_card_safe,
    parse_callback,
    retry_keyboard,
    review_keyboard,
    send_review_card,
)
from .rewrite import rewrite_news
from .timeutil import format_age, format_local, now_ts, start_of_day_ts

log = logging.getLogger(__name__)

HELP_TEXT = """🤖 <b>ربات اخبار هوش مصنوعی و فناوری</b>

اخبار مهم دنیا و ایران را جمع می‌کند، به فارسی ساده بازنویسی می‌کند و فقط بعد از تأیید شما در کانال می‌گذارد.

<b>دستورات:</b>
/status — وضعیت، صف، امروز، سلامت منابع و مدل
/test — آزمایش کامل با تازه‌ترین خبر و ارسال کارت واقعی
/diag — آمار وضعیت‌ها، دلایل رد و آخرین خطاها
/doctor — آزمایش اتصال ربات، کانال، مدل‌ها و فیدها
/pause — توقف جمع‌آوری و پردازش
/resume — ادامهٔ جمع‌آوری و پردازش
/cancel_edit — لغو ویرایش در حال انجام
/start — همین راهنما"""

REJECT_REASON_LABELS_FA: dict[str, str] = {
    "low_score": "امتیاز پایین",
    "rejected_by_admin": "رد توسط ناظر",
    "cancelled_by_admin": "لغو توسط ناظر",
    "duplicate": "تکراری",
    "duplicate_same_source": "تکراری هم‌منبع",
    "duplicate_merged": "ادغام با خبر دیگر",
    "unknown": "نامشخص",
}


@dataclass
class BotContext:
    settings: Settings
    repo: Repository
    llm: LLMClient
    publisher: Publisher
    collector: Collector | None = None
    processor: Processor | None = None
    http: httpx.AsyncClient | None = None


def _cb_ids(cb: CallbackQuery) -> tuple[int, int | None]:
    if cb.message is not None:
        return int(cb.message.chat.id), int(cb.message.message_id)
    return int(cb.from_user.id), None


async def build_status_text(settings: Settings, repo: Repository) -> str:
    now = now_ts()
    tz = settings.timezone
    paused = repo.is_paused()
    counts = repo.counts_by_status()
    queue = repo.queue_count()
    day_start = start_of_day_ts(now, tz)
    day_end = day_start + 86400
    published_today = repo.count_published_today(day_start, day_end)
    in_review_today = repo.count_today_in_review_or_published(day_start, day_end)
    llm_today = repo.get_daily_counter("llm_requests", now=now, tz_name=tz)
    last_collect_raw = repo.get_setting("last_collection_at")
    last_collect_ts = int(last_collect_raw) if last_collect_raw else None
    last_process_raw = repo.get_setting("last_processing_at")
    last_process_ts = int(last_process_raw) if last_process_raw else None
    stats_raw = repo.get_setting("last_collection_stats")
    stats_txt = ""
    if stats_raw:
        try:
            st = json.loads(stats_raw)
            stats_txt = (
                f" (سالم {st.get('sources_ok', 0)}، ناموفق {st.get('sources_failed', 0)}، "
                f"تازه {st.get('new_items', 0)}، تکراری ادغام‌شده {st.get('duplicates_merged', 0)})"
            )
        except Exception:  # noqa: BLE001
            stats_txt = ""

    health = {h["id"]: h for h in repo.source_health()}
    enabled = [s for s in settings.sources if s.enabled]
    healthy = 0
    failing: list[str] = []
    for s in enabled:
        h = health.get(s.id)
        if h and h.get("last_ok_at") and (not h.get("last_error_at") or h["last_ok_at"] >= h["last_error_at"]):
            healthy += 1
        else:
            err = (h or {}).get("last_error") or "هنوز بررسی نشده"
            failing.append(f"• {esc(s.name)}: {esc(str(err)[:80])}")

    queue_parts = []
    for st in (
        Status.FRESH, Status.SCORED, Status.PENDING_REVIEW, Status.EDITING,
        Status.APPROVED, Status.PUBLISHING, Status.STALE,
    ):
        n = counts.get(st.value, 0)
        if n:
            queue_parts.append(f"{st.value}={n}")
    chain = " → ".join(f"{p.id}/{'|'.join(p.models)}" for p in settings.chain) or "—"
    unhealthy = repo.count_for_status([Status.FAILED.value])

    lines = [
        "📊 <b>وضعیت سیستم</b>",
        "",
        "<b>وضعیت</b>",
        f"• وضعیت: {'⏸ متوقف (pause)' if paused else '▶️ فعال'}",
        f"• آخرین جمع‌آوری: {esc(format_local(last_collect_ts, tz))} ({esc(format_age(last_collect_ts, now))}){esc(stats_txt)}",
        f"• آخرین پردازش: {esc(format_local(last_process_ts, tz))} ({esc(format_age(last_process_ts, now))})",
        "",
        "<b>صف</b>",
        f"• صف کاری: {queue} خبر" + (f" ({'، '.join(queue_parts)})" if queue_parts else ""),
        f"• خبرهای ناموفق: {unhealthy}",
        "",
        "<b>امروز</b>",
        f"• منتشرشده: {published_today}",
        f"• در بازبینی/سقف روزانه: {in_review_today}/{settings.daily_cap} (فوری‌ها خارج از سقف)",
        f"• درخواست مدل: {llm_today}",
        "",
        "<b>سلامت منابع</b>",
        f"• سالم: {healthy}/{len(enabled)}",
    ]
    if failing:
        lines.append("• مشکل‌دار:")
        lines.extend(failing[:8])
        if len(failing) > 8:
            lines.append(f"• … و {len(failing) - 8} منبع دیگر")
    lines.extend([
        "",
        "<b>مدل</b>",
        f"• زنجیرهٔ فعال: {esc(chain)}",
    ])
    if settings.skipped_providers:
        skipped = "، ".join(f"{pid}: {why}" for pid, why in settings.skipped_providers)
        lines.append(f"• غیرفعال: {esc(skipped)}")
    return "\n".join(lines)


def build_diag_text(settings: Settings, repo: Repository) -> str:
    now = now_ts()
    counts = repo.counts_by_status()
    total = sum(counts.values())
    lines = ["🩺 <b>گزارش تشخیصی</b>", f"مجموع خبرها: {total}"]

    if counts:
        lines.append("")
        lines.append("<b>وضعیت‌ها</b>")
        for st in Status:
            n = counts.get(st.value, 0)
            if n:
                label = STATUS_LABELS_FA.get(st.value, st.value)
                lines.append(f"• {esc(label)} ({st.value}): {n}")
    else:
        lines.append("وضعیتی ثبت نشده است.")

    reasons = repo.rejected_reason_counts()
    lines.append("")
    lines.append(f"<b>دلایل رد</b> ({sum(reasons.values())})")
    if reasons:
        for reason, n in reasons.items():
            label = REJECT_REASON_LABELS_FA.get(reason, reason)
            lines.append(f"• {esc(label)} ({esc(reason)}): {n}")
    else:
        lines.append("• ندارد")

    last_err = repo.get_setting("last_llm_error")
    last_err_raw = repo.get_setting("last_llm_error_at")
    lines.append("")
    if last_err:
        ts = int(last_err_raw) if last_err_raw and last_err_raw.isdigit() else None
        when = format_local(ts, settings.timezone) if ts else "—"
        lines.append(f"<b>آخرین خطای مدل</b>: {esc(when)} — {esc(last_err[:220])}")
    else:
        lines.append("<b>آخرین خطای مدل</b>: ندارد")

    last_collect_raw = repo.get_setting("last_collection_at")
    last_process_raw = repo.get_setting("last_processing_at")
    last_collect = int(last_collect_raw) if last_collect_raw and last_collect_raw.isdigit() else None
    last_process = int(last_process_raw) if last_process_raw and last_process_raw.isdigit() else None
    lines.extend([
        f"<b>آخرین جمع‌آوری</b>: {esc(format_local(last_collect, settings.timezone))} ({esc(format_age(last_collect, now))})",
        f"<b>آخرین پردازش</b>: {esc(format_local(last_process, settings.timezone))} ({esc(format_age(last_process, now))})",
        f"<b>درخواست‌های مدل امروز</b>: {repo.get_daily_counter('llm_requests', now=now, tz_name=settings.timezone)}",
    ])
    return "\n".join(lines)


async def run_test_pipeline(ctx: BotContext, bot: Bot) -> str:
    """Fetch the newest feed entry, force it through the pipeline and send a real card."""
    settings, repo = ctx.settings, ctx.repo
    needs_http = ctx.collector is None or ctx.processor is None or ctx.processor.notify_review is None
    http_client = ctx.http
    own_http = False
    if needs_http and http_client is None:
        http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(settings.request_timeout_seconds),
            headers={"User-Agent": settings.user_agent},
            follow_redirects=True,
        )
        own_http = True

    async def notify_review(item_id: int) -> bool:
        return (await send_review_card(bot, repo, settings, item_id)) is not None

    try:
        collector = ctx.collector or Collector(repo, settings, http_client)  # type: ignore[arg-type]
        processor = ctx.processor
        if processor is None or processor.notify_review is None:
            proc_client = getattr(processor, "client", None) or http_client
            processor = Processor(repo, settings, ctx.llm, proc_client, notify_review=notify_review)  # type: ignore[arg-type]

        candidates = await collector.fetch_latest_for_test(limit=30)
        if not candidates:
            return "❌ هیچ خبر تاریخ‌داری در فیدهای فعال پیدا نشد."
        now = now_ts()
        errors: list[str] = []
        attempts = 0
        for src, item, published_at in candidates:
            canonical_url = item.canonical_url or normalize_url(item.url)
            existing = repo.get_item_by_url(canonical_url)
            if existing:
                status = str(existing.get("status") or "")
                if status in (
                    Status.PUBLISHED.value, Status.APPROVED.value, Status.PUBLISHING.value,
                ):
                    # Never re-send a post that may already be in the channel; try an older entry.
                    errors.append(f"#{existing['id']}:{status}")
                    continue
                if status in (Status.REJECTED.value, Status.FAILED.value, Status.REWRITTEN.value):
                    repo.reset_for_test(int(existing["id"]), now)
                elif status == Status.PENDING_REVIEW.value and not existing.get("title_fa"):
                    repo.reset_for_test(int(existing["id"]), now)
                item_id = int(existing["id"])
            else:
                title_norm = item.title_norm or normalize_title(item.title)
                draft = ItemDraft(
                    source_id=src.id,
                    source_name=src.name,
                    source_weight=src.weight,
                    url=item.url,
                    canonical_url=canonical_url,
                    title=item.title,
                    title_norm=title_norm,
                    summary=item.summary,
                    language=item.language,
                    category=src.category,
                    image_url=item.image_url,
                    published_at=published_at,
                    fetched_at=now,
                    unverified=src.weight < settings.unverified_below,
                )
                new_id = repo.insert_item(draft, now=now)
                if new_id is None:
                    errors.append("insert_conflict")
                    continue
                item_id = new_id
                repo.record_seen(
                    seen_keys(canonical_url, title_norm),
                    item_id=item_id, reason="test_collected", expires_at=None, now=now,
                )

            attempts += 1
            ok, reason = await processor.process_test_item(item_id)
            if ok:
                repo.log_event("test", f"item={item_id} source={src.id} result={reason}", now)
                return (
                    f"🧪 کارت آزمایشی خبر #{item_id} ارسال شد. "
                    "با دکمهٔ «تأیید» فوراً در کانال منتشر می‌شود."
                )
            errors.append(f"#{item_id}:{reason}")
            if attempts >= 5:
                break
        return "❌ اجرای آزمایش ناموفق بود: " + "، ".join(errors[-4:])
    except Exception as exc:  # noqa: BLE001
        log.exception("test pipeline failed")
        return f"❌ اجرای آزمایش با خطا مواجه شد: {type(exc).__name__}"
    finally:
        if own_http and http_client is not None:
            await http_client.aclose()


def build_router(ctx: BotContext, bot: Bot) -> Router:
    settings = ctx.settings
    repo = ctx.repo
    admin_id = int(settings.admin_user_id or 0)
    router = Router(name="admin")

    # Only the numeric admin id is allowed; everybody else is silently ignored.
    router.message.filter(F.from_user.id == admin_id)
    router.callback_query.filter(F.from_user.id == admin_id)

    # ------------------------------------------------------------------
    # commands
    # ------------------------------------------------------------------
    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        await message.answer(HELP_TEXT, parse_mode="HTML")

    @router.message(Command("status"))
    async def cmd_status(message: Message) -> None:
        await message.answer(await build_status_text(settings, repo), parse_mode="HTML")

    @router.message(Command("diag"))
    async def cmd_diag(message: Message) -> None:
        await message.answer(build_diag_text(settings, repo), parse_mode="HTML")

    @router.message(Command("test"))
    async def cmd_test(message: Message) -> None:
        await message.answer("🧪 در حال اجرای آزمایش کامل خبر…", parse_mode="HTML")
        result = await run_test_pipeline(ctx, bot)
        try:
            await message.answer(esc(result), parse_mode="HTML")
        except Exception:  # noqa: BLE001
            await message.answer(esc(result)[:4000])

    @router.message(Command("pause"))
    async def cmd_pause(message: Message) -> None:
        repo.set_paused(True)
        repo.log_event("pause", "paused by admin")
        await message.answer(
            "⏸ جمع‌آوری و پردازش خودکار متوقف شد. برای ادامه /resume را بزنید.",
            parse_mode="HTML",
        )

    @router.message(Command("resume"))
    async def cmd_resume(message: Message) -> None:
        repo.set_paused(False)
        repo.log_event("resume", "resumed by admin")
        await message.answer("▶️ جمع‌آوری و پردازش خودکار از سر گرفته شد.", parse_mode="HTML")

    @router.message(Command("doctor"))
    async def cmd_doctor(message: Message) -> None:
        placeholder = await message.answer(
            "⏳ در حال آزمایش ربات، کانال، مدل‌ها، فیدها و پایگاه داده… (ممکن است تا یک دقیقه طول بکشد)",
            parse_mode="HTML",
        )
        try:
            results = await run_doctor(settings, repo=repo, bot=bot, llm=ctx.llm)
            report = format_report(results)
        except Exception as exc:  # noqa: BLE001
            log.exception("doctor failed")
            report = f"❌ اجرای doctor با خطا مواجه شد: {type(exc).__name__}: {str(exc)[:200]}"
        try:
            await placeholder.delete()
        except Exception:  # noqa: BLE001
            pass
        for chunk in split_message(report, 3800):
            await message.answer(esc(chunk), parse_mode="HTML")

    @router.message(Command("cancel_edit"))
    async def cmd_cancel_edit(message: Message) -> None:
        item = repo.get_editing_item(message.chat.id)
        if not item:
            await message.answer("خبری در حال ویرایش نیست.", parse_mode="HTML")
            return
        item_id = int(item["id"])
        repo.cancel_editing(item_id)
        fresh = repo.get_item(item_id)
        if fresh and fresh.get("review_message_id"):
            await edit_card_safe(
                bot, int(fresh["review_chat_id"]), int(fresh["review_message_id"]),
                card_text(fresh, repo.item_sources(item_id), settings),
                review_keyboard(item_id, int(fresh["version"])),
            )
        await message.answer(
            f"✏️ ویرایش خبر #{fa_digits(item_id)} لغو شد؛ متن قبلی دست‌نخورده ماند.",
            parse_mode="HTML",
        )

    # ------------------------------------------------------------------
    # shared card updates
    # ------------------------------------------------------------------
    async def _refresh_card(item_id: int, *, header: str = "", keyboard: InlineKeyboardMarkup | None = None,
                            chat_id: int | None = None, message_id: int | None = None) -> None:
        fresh = repo.get_item(item_id)
        if not fresh:
            return
        cid = chat_id if chat_id is not None else fresh.get("review_chat_id")
        mid = message_id if message_id is not None else fresh.get("review_message_id")
        if not cid or not mid:
            return
        text = card_text(fresh, repo.item_sources(item_id), settings, header=header)
        await edit_card_safe(bot, int(cid), int(mid), text, keyboard)

    async def _update_after_publish(item_id: int, version: int, chat_id: int, message_id: int | None,
                                    result: PublishResult) -> None:
        if result.status == "published":
            header = f"✅ منتشر شد در کانال (شناسهٔ پیام: {result.message_id})"
            kb: InlineKeyboardMarkup | None = None
        elif result.status == "failed":
            header = f"❌ انتشار ناموفق بود\n{result.error}\n{result.detail}"
            log_row = repo.get_publish_log(item_id)
            kb = retry_keyboard(item_id, version) if log_row and log_row.get("state") == "failed_confirmed" else None
        elif result.status == "unconfirmed":
            header = f"⚠️ وضعیت انتشار نامشخص است\n{result.error}\n{result.detail}"
            kb = None
        else:
            # The claim was refused. If another click/process won the race (in progress or already
            # sent), do not touch the card: the winning handler updates it with the final result.
            fresh = repo.get_item(item_id)
            plog = repo.get_publish_log(item_id)
            if (fresh and fresh["status"] in (Status.PUBLISHING.value, Status.PUBLISHED.value)) or (
                plog and plog.get("state") in ("claimed", "sent")
            ):
                return
            header = f"⚠️ انتشار انجام نشد ({result.detail})"
            kb = None
        await _refresh_card(item_id, header=header, keyboard=kb, chat_id=chat_id, message_id=message_id)

    # ------------------------------------------------------------------
    # callbacks
    # ------------------------------------------------------------------
    @router.callback_query(F.data.startswith("rv:"))
    async def on_callback(cb: CallbackQuery) -> None:
        parsed = parse_callback(cb.data)
        if not parsed:
            await cb.answer()
            return
        action, item_id, version = parsed
        chat_id, message_id = _cb_ids(cb)

        if action == "approve":
            await _handle_approve(cb, item_id, version, chat_id, message_id)
        elif action == "retry":
            await _handle_retry(cb, item_id, version, chat_id, message_id)
        elif action == "reject":
            await _handle_reject(cb, item_id, version, chat_id, message_id)
        elif action == "cancel":
            await _handle_cancel(cb, item_id, version, chat_id, message_id)
        elif action == "edit":
            await _handle_edit(cb, item_id, version, chat_id, message_id)
        elif action == "rewrite":
            await _handle_rewrite(cb, item_id, version, chat_id, message_id)

    async def _handle_approve(cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None) -> None:
        item = repo.get_item(item_id)
        if not item:
            await cb.answer("این خبر پیدا نشد.", show_alert=True)
            return
        if int(item["version"]) != version:
            await cb.answer("نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            return
        approved = repo.approve(item_id, version)
        if not approved:
            fresh = repo.get_item(item_id)
            status = fresh["status"] if fresh else "?"
            if fresh and status == Status.APPROVED.value and int(fresh["version"]) == version:
                # Approved earlier but publish did not finish (e.g. crash): continue safely.
                log.info("approve recovery item=%s version=%s status=approved", item_id, version)
            else:
                messages = {
                    Status.PUBLISHED.value: "این خبر قبلاً منتشر شده است.",
                    Status.PUBLISHING.value: "این خبر همین حالا در حال انتشار است.",
                    Status.EDITING.value: "این خبر در حال ویرایش است؛ ابتدا متن جدید را بفرستید یا ویرایش را لغو کنید.",
                    Status.REJECTED.value: "این خبر قبلاً رد/لغو شده است.",
                    Status.PENDING_REVIEW.value: "این کارت دیگر معتبر نیست؛ کارت جدید را ببینید.",
                }
                await cb.answer(messages.get(str(status), f"این کارت دیگر معتبر نیست (وضعیت: {status})."), show_alert=True)
                return
        await cb.answer("⏳ در حال انتشار در کانال…")
        result = await ctx.publisher.publish_approved(item_id, version)
        await _update_after_publish(item_id, version, chat_id, message_id, result)

    async def _handle_retry(cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None) -> None:
        item = repo.get_item(item_id)
        if not item:
            await cb.answer("این خبر پیدا نشد.", show_alert=True)
            return
        if int(item["version"]) != version:
            await cb.answer("نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            return
        plog = repo.get_publish_log(item_id)
        if not plog or plog.get("state") != "failed_confirmed" or item["status"] != Status.FAILED.value:
            await cb.answer("این خبر قابل تلاش دوباره نیست (یا وضعیت انتشارش نامشخص است؛ کانال را دستی بررسی کنید).", show_alert=True)
            return
        await cb.answer("⏳ در حال تلاش دوباره برای انتشار…")
        result = await ctx.publisher.publish_approved(item_id, version)
        await _update_after_publish(item_id, version, chat_id, message_id, result)

    async def _handle_reject(cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None) -> None:
        ok = repo.reject_item(
            item_id, version, "rejected_by_admin",
            cooldown_until=repo.cooldown_until(days=settings.rejected_cooldown_days),
        )
        if not ok:
            fresh = repo.get_item(item_id)
            if fresh and fresh["status"] == Status.PUBLISHED.value:
                await cb.answer("این خبر قبلاً منتشر شده و قابل رد نیست.", show_alert=True)
            elif fresh and int(fresh["version"]) != version:
                await cb.answer("نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            else:
                await cb.answer("این کارت دیگر معتبر نیست.", show_alert=True)
            return
        await cb.answer("❌ رد شد")
        await _refresh_card(
            item_id,
            header=f"🚫 این خبر رد شد و تا {int(settings.rejected_cooldown_days)} روز دوباره پیشنهاد نمی‌شود.",
            keyboard=None, chat_id=chat_id, message_id=message_id,
        )

    async def _handle_cancel(cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None) -> None:
        ok = repo.reject_item(
            item_id, version, "cancelled_by_admin",
            cooldown_until=repo.cooldown_until(days=settings.rejected_cooldown_days),
        )
        if not ok:
            fresh = repo.get_item(item_id)
            if fresh and fresh["status"] == Status.PUBLISHED.value:
                await cb.answer("این خبر قبلاً منتشر شده است.", show_alert=True)
            elif fresh and int(fresh["version"]) != version:
                await cb.answer("نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            else:
                await cb.answer("این کارت دیگر معتبر نیست.", show_alert=True)
            return
        await cb.answer("🚫 لغو شد")
        await _refresh_card(
            item_id, header="🚫 لغو شد. این خبر دیگر پردازش نمی‌شود.", keyboard=None,
            chat_id=chat_id, message_id=message_id,
        )

    async def _handle_edit(cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None) -> None:
        ok, reason, released = repo.start_editing(item_id, version, chat_id)
        if not ok:
            fresh = repo.get_item(item_id)
            if reason == "version_conflict":
                await cb.answer("نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            elif fresh and fresh["status"] == Status.EDITING.value:
                await cb.answer("این خبر همین حالا در حال ویرایش است؛ متن جدید را بفرستید یا /cancel_edit را بزنید.", show_alert=True)
            else:
                await cb.answer("این کارت دیگر معتبر نیست.", show_alert=True)
            return
        await cb.answer("✏️ حالت ویرایش فعال شد")
        # Restore cards of other items that were released from editing mode.
        for other_id in released:
            other = repo.get_item(other_id)
            if other and other["status"] == Status.PENDING_REVIEW.value and other.get("review_message_id"):
                await edit_card_safe(
                    bot, int(other["review_chat_id"]), int(other["review_message_id"]),
                    card_text(other, repo.item_sources(other_id), settings),
                    review_keyboard(other_id, int(other["version"])),
                )
        await _refresh_card(
            item_id,
            header="✏️ در حال ویرایش: متن جدید را در چت بفرستید. برای انصراف /cancel_edit را بزنید.",
            keyboard=None, chat_id=chat_id, message_id=message_id,
        )
        await bot.send_message(
            chat_id,
            f"✏️ متن جدید خبر #{fa_digits(item_id)} (نسخهٔ {fa_digits(version)}) را در یک پیام بفرستید.\n"
            "برای لغو ویرایش /cancel_edit را بزنید.",
            parse_mode="HTML",
        )

    async def _handle_rewrite(cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None) -> None:
        item = repo.get_item(item_id)
        if not item:
            await cb.answer("این خبر پیدا نشد.", show_alert=True)
            return
        if int(item["version"]) != version:
            await cb.answer("نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            return
        if item["status"] not in (Status.PENDING_REVIEW.value, Status.EDITING.value):
            await cb.answer("این خبر در وضعیت قابل بازنویسی نیست.", show_alert=True)
            return
        await cb.answer("⏳ در حال بازنویسی دوباره…")
        was_editing = item["status"] == Status.EDITING.value
        all_sources = [
            {"source_id": item.get("source_id"), "source_name": item.get("source_name"),
             "url": item.get("url"), "title": item.get("title")},
            *repo.item_sources(item_id),
        ]
        try:
            output, llm_result = await rewrite_news(
                ctx.llm, item, all_sources, settings.prompts_dir,
                previous=item, context=f"rewrite_again item={item_id}",
            )
        except AllModelsFailed as exc:
            log.warning("rewrite_again failed item=%s: %s", item_id, exc)
            repo.record_llm_error("rewrite", str(exc))
            await bot.send_message(
                chat_id,
                f"❌ بازنویسی دوبارهٔ خبر #{fa_digits(item_id)} ناموفق بود: {esc(str(exc)[:300])}\n"
                "کارت قبلی دست‌نخورده مانده است.",
                parse_mode="HTML",
            )
            return
        new_version = repo.save_rewrite(
            item_id, output.title, output.body,
            origin="rewrite_again", new_version=True, expected_version=version,
            expected_statuses=(Status.PENDING_REVIEW.value, Status.EDITING.value),
            target_status=Status.PENDING_REVIEW.value, now=now_ts(),
        )
        if new_version is None:
            await bot.send_message(
                chat_id,
                f"⚠️ نسخهٔ خبر #{fa_digits(item_id)} هم‌زمان تغییر کرد (مثلاً ویرایش شد). کارت جدید را بررسی کنید.",
                parse_mode="HTML",
            )
            fresh = repo.get_item(item_id)
            if fresh and fresh["status"] == Status.PENDING_REVIEW.value and fresh.get("review_message_id"):
                await edit_card_safe(
                    bot, int(fresh["review_chat_id"]), int(fresh["review_message_id"]),
                    card_text(fresh, repo.item_sources(item_id), settings),
                    review_keyboard(item_id, int(fresh["version"])),
                )
            return
        log.info("rewrite_again item=%s new_version=%s by=%s", item_id, new_version, llm_result.label)
        repo.log_event("rewrite_again", f"item={item_id} version={new_version} by={llm_result.label}")
        fresh = repo.get_item(item_id)
        if fresh:
            await edit_card_safe(
                bot, chat_id, message_id if message_id is not None else fresh.get("review_message_id"),
                card_text(fresh, repo.item_sources(item_id), settings),
                review_keyboard(item_id, new_version),
            )
        if was_editing:
            await bot.send_message(
                chat_id,
                f"🔄 نسخهٔ تازهٔ خبر #{fa_digits(item_id)} ساخته شد؛ ویرایش قبلی لغو شد.",
                parse_mode="HTML",
            )

    # ------------------------------------------------------------------
    # admin edit: next plain text message while an item is in editing mode
    # ------------------------------------------------------------------
    @router.message(F.text, ~F.text.startswith("/"))
    async def on_admin_text(message: Message) -> None:
        chat_id = int(message.chat.id)
        item = repo.get_editing_item(chat_id)
        if not item:
            return  # ordinary chat text when nothing is being edited
        item_id = int(item["id"])
        text = (message.text or "").strip()
        if len(text) < 10:
            await message.answer(
                "متن خیلی کوتاه است؛ لطفاً متن کامل خبر را بفرستید (حداقل ۱۰ نویسه).",
                parse_mode="HTML",
            )
            return
        if len(text) > 3800:
            await message.answer(
                f"متن خیلی بلند است ({len(text)} نویسه)؛ حداکثر ۳۸۰۰ نویسه مجاز است تا همراه عنوان و منبع در سقف ۴۰۹۶ تلگرام جا شود.",
                parse_mode="HTML",
            )
            return
        expected_version = int(item.get("editing_version") or item["version"])
        ok, new_version, reason = repo.apply_admin_edit(item_id, expected_version, text, now=now_ts())
        if not ok:
            if reason == "version_conflict":
                await message.answer(
                    "⚠️ متن این خبر هم‌زمان تغییر کرد (مثلاً بازنویسی دوباره انجام شد). "
                    "کارت جدید را ببینید و اگر لازم است دوباره «✏️ ویرایش» را بزنید.",
                    parse_mode="HTML",
                )
            else:
                await message.answer("این خبر دیگر در حال ویرایش نیست؛ کارت آن به‌روزرسانی شد.", parse_mode="HTML")
            fresh = repo.get_item(item_id)
            if fresh and fresh["status"] == Status.PENDING_REVIEW.value and fresh.get("review_message_id"):
                await edit_card_safe(
                    bot, int(fresh["review_chat_id"]), int(fresh["review_message_id"]),
                    card_text(fresh, repo.item_sources(item_id), settings),
                    review_keyboard(item_id, int(fresh["version"])),
                )
            return
        assert new_version is not None
        repo.log_event("admin_edit", f"item={item_id} version={new_version}")
        fresh = repo.get_item(item_id)
        if fresh:
            if fresh.get("review_message_id"):
                await edit_card_safe(
                    bot, int(fresh["review_chat_id"]), int(fresh["review_message_id"]),
                    card_text(fresh, repo.item_sources(item_id), settings),
                    review_keyboard(item_id, int(new_version)),
                )
            else:
                await send_review_card(bot, repo, settings, item_id)
        await message.answer(
            f"✅ متن خبر #{fa_digits(item_id)} ویرایش شد (نسخهٔ {fa_digits(new_version)}).\n"
            "برای انتشار، دکمهٔ «✅ تأیید» را در کارت بزنید.",
            parse_mode="HTML",
        )

    return router
