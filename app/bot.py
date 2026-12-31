"""Admin bot: commands, review cards, editing, rewrite-again, approve/reject/publish."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any

from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message

from .config import Settings
from .doctor import format_report, run_doctor, split_message
from .llm import AllModelsFailed, LLMClient
from .publisher import PublishResult, Publisher
from .repository import Repository, Status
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

HELP_TEXT = """🤖 ربات اخبار هوش مصنوعی و فناوری

این ربات اخبار مهم دنیا و ایران را جمع‌آوری می‌کند، به فارسی ساده بازنویسی می‌کند و برای تأیید شما می‌فرستد. فقط بعد از تأیید شما، خبر در کانال منتشر می‌شود.

دستورات:
/status — وضعیت سیستم، صف، آخرین جمع‌آوری و سلامت منابع
/pause — توقف جمع‌آوری و پردازش خودکار
/resume — ادامهٔ جمع‌آوری
/doctor — آزمایش اتصال ربات، کانال، مدل‌ها، فیدها و پایگاه داده
/cancel_edit — لغو ویرایش خبری که در حال ویرایش آن هستید
/start — همین راهنما

کارت هر خبر با دکمه‌های زیر می‌آید:
✅ تأیید — انتشار در کانال
❌ رد — رد خبر (تا ۷ روز دوباره پیشنهاد نمی‌شود)
✏️ ویرایش متن — سپس متن جدید را در چت بفرستید
🔄 بازنویسی دوباره — ساخت نسخهٔ تازه با همان حقایق
🚫 انصراف — لغو پردازش خبر"""


@dataclass
class BotContext:
    settings: Settings
    repo: Repository
    llm: LLMClient
    publisher: Publisher


def _cb_ids(cb: CallbackQuery) -> tuple[int, int | None]:
    if cb.message is not None:
        return int(cb.message.chat.id), int(cb.message.message_id)
    return int(cb.from_user.id), None


async def build_status_text(settings: Settings, repo: Repository) -> str:
    now = now_ts()
    paused = repo.is_paused()
    counts = repo.counts_by_status()
    queue = repo.queue_count()
    day_start = start_of_day_ts(now, settings.timezone)
    day_end = day_start + 86400
    published_today = repo.count_published_today(day_start, day_end)
    in_review_today = repo.count_today_in_review_or_published(day_start, day_end)
    last_collect = repo.get_setting("last_collection_at")
    last_collect_ts = int(last_collect) if last_collect else None
    stats_raw = repo.get_setting("last_collection_stats")
    stats_txt = ""
    if stats_raw:
        try:
            st = json.loads(stats_raw)
            stats_txt = (
                f" (منابع سالم {st.get('sources_ok', 0)}، ناموفق {st.get('sources_failed', 0)}، "
                f"خبر تازه {st.get('new_items', 0)}، تکراری ادغام‌شده {st.get('duplicates_merged', 0)})"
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
            failing.append(f"• {s.name}: {err[:80]}")

    queue_parts = []
    for st in (Status.FRESH, Status.SCORED, Status.PENDING_REVIEW, Status.EDITING, Status.APPROVED, Status.PUBLISHING, Status.STALE):
        n = counts.get(st.value, 0)
        if n:
            queue_parts.append(f"{st.value}={n}")
    chain = " → ".join(f"{p.id}/{'|'.join(p.models)}" for p in settings.chain) or "—"

    lines = [
        "📊 وضعیت سیستم",
        f"وضعیت: {'⏸ متوقف (pause)' if paused else '▶️ فعال'}",
        f"صف کاری: {queue} خبر" + (f" ({'، '.join(queue_parts)})" if queue_parts else ""),
        f"امروز: منتشرشده {published_today} | در بازبینی/سقف روزانه {in_review_today}/{settings.daily_cap} (فوری‌ها خارج از سقف)",
        f"آخرین جمع‌آوری: {format_local(last_collect_ts, settings.timezone)} ({format_age(last_collect_ts, now)}){stats_txt}",
        f"سلامت منابع: {healthy}/{len(enabled)} سالم",
        f"زنجیرهٔ مدل: {chain}",
    ]
    if failing:
        lines.append("منابع مشکل‌دار:")
        lines.extend(failing[:8])
        if len(failing) > 8:
            lines.append(f"… و {len(failing) - 8} منبع دیگر")
    unhealthy = repo.count_for_status([Status.FAILED.value])
    if unhealthy:
        lines.append(f"خبرهای ناموفق: {unhealthy}")
    return "\n".join(lines)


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
        await message.answer(HELP_TEXT)

    @router.message(Command("status"))
    async def cmd_status(message: Message) -> None:
        await message.answer(await build_status_text(settings, repo))

    @router.message(Command("pause"))
    async def cmd_pause(message: Message) -> None:
        repo.set_paused(True)
        repo.log_event("pause", "paused by admin")
        await message.answer("⏸ جمع‌آوری و پردازش خودکار متوقف شد. برای ادامه /resume را بزنید.")

    @router.message(Command("resume"))
    async def cmd_resume(message: Message) -> None:
        repo.set_paused(False)
        repo.log_event("resume", "resumed by admin")
        await message.answer("▶️ جمع‌آوری و پردازش خودکار از سر گرفته شد.")

    @router.message(Command("doctor"))
    async def cmd_doctor(message: Message) -> None:
        placeholder = await message.answer("⏳ در حال آزمایش ربات، کانال، مدل‌ها، فیدها و پایگاه داده… (ممکن است تا یک دقیقه طول بکشد)")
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
        for chunk in split_message(report, 4000):
            await message.answer(chunk)

    @router.message(Command("cancel_edit"))
    async def cmd_cancel_edit(message: Message) -> None:
        item = repo.get_editing_item(message.chat.id)
        if not item:
            await message.answer("خبری در حال ویرایش نیست.")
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
        await message.answer(f"✏️ ویرایش خبر #{item_id} لغو شد؛ متن قبلی دست‌نخورده ماند.")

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
            log = repo.get_publish_log(item_id)
            kb = retry_keyboard(item_id, version) if log and log.get("state") == "failed_confirmed" else None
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
            f"✏️ متن جدید خبر #{item_id} (نسخهٔ {version}) را در یک پیام بفرستید.\n"
            "برای لغو ویرایش /cancel_edit را بزنید.",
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
            await bot.send_message(
                chat_id,
                f"❌ بازنویسی دوبارهٔ خبر #{item_id} ناموفق بود: {str(exc)[:300]}\n"
                "کارت قبلی دست‌نخورده مانده است.",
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
                f"⚠️ نسخهٔ خبر #{item_id} هم‌زمان تغییر کرد (مثلاً ویرایش شد). کارت جدید را بررسی کنید.",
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
            await bot.send_message(chat_id, f"🔄 نسخهٔ تازهٔ خبر #{item_id} ساخته شد؛ ویرایش قبلی لغو شد.")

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
            await message.answer("متن خیلی کوتاه است؛ لطفاً متن کامل خبر را بفرستید (حداقل ۱۰ نویسه).")
            return
        if len(text) > 3800:
            await message.answer(f"متن خیلی بلند است ({len(text)} نویسه)؛ حداکثر ۳۸۰۰ نویسه مجاز است تا همراه عنوان و منبع در سقف ۴۰۹۶ تلگرام جا شود.")
            return
        expected_version = int(item.get("editing_version") or item["version"])
        ok, new_version, reason = repo.apply_admin_edit(item_id, expected_version, text, now=now_ts())
        if not ok:
            if reason == "version_conflict":
                await message.answer(
                    "⚠️ متن این خبر هم‌زمان تغییر کرد (مثلاً بازنویسی دوباره انجام شد). "
                    "کارت جدید را ببینید و اگر لازم است دوباره «ویرایش متن» را بزنید."
                )
            else:
                await message.answer("این خبر دیگر در حال ویرایش نیست؛ کارت آن به‌روزرسانی شد.")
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
            f"✅ متن خبر #{item_id} ویرایش شد (نسخهٔ {new_version}).\n"
            "برای انتشار، دکمهٔ «✅ تأیید» را در کارت بزنید."
        )

    return router
