"""Admin bot: commands, review cards, editing, rewrite-again, approve/reject/publish."""

from __future__ import annotations

import logging
import secrets
import time
from dataclasses import dataclass
from typing import Any

import httpx
from aiogram import Bot, F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import CallbackQuery, InlineKeyboardMarkup, Message

from .config import (
    SOURCE_CATEGORIES,
    SOURCE_TYPE_DEFAULT_PRIORITY,
    SOURCE_TYPES,
    Settings,
    is_unverified_source,
    source_method_supported,
)
from .dedup import normalize_title, normalize_url
from .doctor import format_report, run_doctor, split_message
from .llm import AllModelsFailed, LLMClient
from .pipeline import Collector, Processor
from .post import esc, fa_digits
from .publisher import PublishResult, Publisher
from .redaction import redact_url, sanitize_text
from .repository import ItemDraft, Repository, STATUS_LABELS_FA, Status, seen_keys
from .review import (
    card_text,
    edit_card_safe,
    editing_keyboard,
    parse_callback,
    retry_keyboard,
    review_keyboard,
    send_review_card,
)
from .rewrite import rewrite_news
from .sources import build_safe_client
from .source_manager import SourceManager, SourceValidationError, TRUST_CHOICES
from .timeutil import format_age, format_local, now_ts
from .ui import (
    build_dashboard_text,
    build_diag_summary,
    build_help_text,
    build_item_status_text,
    build_pending_text,
    build_source_detail_text,
    build_source_preview_text,
    build_sources_text,
    build_status_text,
    dashboard_diag_full_keyboard,
    dashboard_diag_keyboard,
    dashboard_editing_keyboard,
    dashboard_home_keyboard,
    dashboard_item_keyboard,
    dashboard_item_status_keyboard,
    dashboard_nav_keyboard,
    dashboard_pause_keyboard,
    dashboard_pending_keyboard,
    dashboard_result_keyboard,
    parse_ui_callback,
    source_delete_keyboard,
    source_detail_keyboard,
    source_preview_keyboard,
    source_prompt_keyboard,
    sources_list_keyboard,
)

log = logging.getLogger(__name__)

# In-memory add-by-URL previews expire and are capped so unattended bots do not
# retain stale proposal payloads forever.
SOURCE_PREVIEW_TTL_SECONDS = 3600
SOURCE_PREVIEW_MAX_ITEMS = 32

REJECT_REASON_LABELS_FA: dict[str, str] = {
    "low_score": "امتیاز پایین",
    "low_score_cleanup": "امتیاز پایین (پاک‌سازی کارت باز)",
    "rejected_by_admin": "رد توسط ناظر",
    "cancelled_by_admin": "لغو توسط ناظر",
    "duplicate": "تکراری",
    "duplicate_same_source": "تکراری هم‌منبع",
    "duplicate_merged": "ادغام با خبر دیگر",
    "auto_duplicate": "تکراری (ناظر خودکار)",
    "unknown": "نامشخص",
}

TEST_REASON_LABELS_FA: dict[str, str] = {
    "not_found": "خبر پیدا نشد",
    "already_published": "قبلاً منتشر شده است",
    "already_approved": "تأیید یا در حال انتشار است",
    "rejected": "رد شده است",
    "failed": "ناموفق است",
    "no_notifier": "ارسال‌کنندهٔ کارت تنظیم نشده است",
    "card_failed": "ارسال کارت به تلگرام ناموفق بود",
    "scoring_failed": "امتیازدهی مدل ناموفق بود",
    "rewrite_failed": "بازنویسی مدل ناموفق بود",
    "scoring_error": "خطای غیرمنتظره در امتیازدهی رخ داد",
    "rewrite_error": "خطای غیرمنتظره در بازنویسی رخ داد",
    "bad_status": "وضعیت خبر برای آزمایش مناسب نیست",
    "insert_conflict": "خبر تکراری بود",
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
    source_manager: SourceManager | None = None
    auto_publisher: Any | None = None


def _cb_ids(cb: CallbackQuery) -> tuple[int, int | None]:
    if cb.message is not None:
        return int(cb.message.chat.id), int(cb.message.message_id)
    return int(cb.from_user.id), None


async def _answer_cb(cb: CallbackQuery, text: str | None = None, *, show_alert: bool = False) -> None:
    """Answer a callback without letting Telegram/network errors abort the action."""
    try:
        await cb.answer(text, show_alert=show_alert)
    except Exception as exc:  # noqa: BLE001 - stale query/network must not block approve/publish
        log.debug("callback answer failed: %s", type(exc).__name__)


def _test_error_fa(error: str) -> str:
    if error.startswith("#") and ":" in error:
        item_part, _, reason = error.partition(":")
        label = TEST_REASON_LABELS_FA.get(reason) or TEST_REASON_LABELS_FA.get(
            reason.split(":", 1)[0]
        )
        if label is None:
            if reason.startswith("rewrite"):
                label = TEST_REASON_LABELS_FA["rewrite_failed"]
            elif reason.startswith("scoring"):
                label = TEST_REASON_LABELS_FA["scoring_failed"]
            else:
                label = reason[:80]
        return f"خبر {fa_digits(item_part.lstrip('#'))}: {label}"
    return TEST_REASON_LABELS_FA.get(error, error)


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
        safe_err = sanitize_text(last_err, settings.secrets())[:220]
        lines.append(f"<b>آخرین خطای مدل</b>: {esc(when)} — {esc(safe_err)}")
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
        http_client = build_safe_client(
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
                    unverified=is_unverified_source(
                        src.source_type, src.weight, settings.unverified_below
                    ),
                    source_type=src.source_type,
                    source_priority=src.editorial_priority,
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
        summary = "، ".join(_test_error_fa(e) for e in errors[-4:])
        return (
            f"❌ ساخت کارت آزمایشی ناموفق بود: {summary}\n"
            "راهنما: /status و /doctor را بررسی کنید."
        )
    except Exception as exc:  # noqa: BLE001
        log.exception("test pipeline failed")
        return (
            f"❌ اجرای آزمایش با خطا مواجه شد ({type(exc).__name__}).\n"
            "راهنما: اتصال شبکه و تنظیمات را با /doctor بررسی کنید."
        )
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
    running_commands: set[str] = set()
    rewriting_items: set[int] = set()

    dashboard_edit_views: dict[int, tuple[int, int]] = {}
    source_manager = ctx.source_manager or SourceManager.from_settings(settings, repo=repo)
    ctx.source_manager = source_manager
    source_prompts: dict[int, str] = {}
    source_previews: dict[str, dict[str, Any]] = {}

    def _apply_live_settings(new_settings: Settings) -> None:
        nonlocal settings
        settings = new_settings
        ctx.settings = new_settings
        for component in (ctx.collector, ctx.processor, ctx.publisher, ctx.auto_publisher):
            if component is not None:
                component.settings = new_settings  # type: ignore[attr-defined]

    def _refresh_external_sources() -> bool:
        try:
            if source_manager.refresh_if_changed():
                _apply_live_settings(source_manager.settings)
                return True
        except Exception as exc:  # noqa: BLE001 - YAML/IO/SQLite-locked must not break handlers
            log.warning(
                "external source refresh failed; keeping last known-good settings: %s",
                sanitize_text(f"{type(exc).__name__}: {str(exc)[:200]}", settings.secrets()),
            )
        return False

    def _prune_source_previews() -> None:
        now = time.time()
        expired = [
            key for key, pending in source_previews.items()
            if now - float(pending.get("created_at") or 0.0) > SOURCE_PREVIEW_TTL_SECONDS
        ]
        for key in expired:
            source_previews.pop(key, None)
        if len(source_previews) > SOURCE_PREVIEW_MAX_ITEMS:
            ordered = sorted(
                source_previews.items(),
                key=lambda pair: float(pair[1].get("created_at") or 0.0),
            )
            overflow = len(source_previews) - SOURCE_PREVIEW_MAX_ITEMS
            for key, _pending in ordered[:max(0, overflow)]:
                source_previews.pop(key, None)

    def _get_source_preview(token: str) -> dict[str, Any] | None:
        _prune_source_previews()
        return source_previews.get(token)

    def _source_row(source_id: str) -> dict[str, Any] | None:
        for row in source_manager.list_sources():
            if row["id"] == source_id:
                return row
        return None

    async def _show_sources(
        chat_id: int, message_id: int | None, filter_name: str = "all",
        page: int = 0, search: str = "",
    ) -> None:
        source_prompts.pop(chat_id, None)
        text, page, total_pages, items, filt = build_sources_text(
            source_manager, filter_name, page, search
        )
        await _edit_or_send(
            chat_id, message_id, text,
            sources_list_keyboard(page, total_pages, items, filt),
        )

    async def _show_source_detail(
        chat_id: int, message_id: int | None, source_id: str, *, header: str = ""
    ) -> None:
        row = _source_row(source_id)
        if row is None:
            await _show_sources(chat_id, message_id, "all", 0)
            return
        await _edit_or_send(
            chat_id, message_id,
            build_source_detail_text(
                row, header=header, timezone=settings.timezone, secrets=settings.secrets()
            ),
            source_detail_keyboard(row),
        )

    async def _show_source_preview(chat_id: int, message_id: int | None, token: str) -> None:
        pending = _get_source_preview(token)
        if not pending:
            await _show_sources(chat_id, message_id, "all", 0)
            return
        await _edit_or_send(
            chat_id, message_id,
            build_source_preview_text(
                pending, timezone=settings.timezone, secrets=settings.secrets()
            ),
            source_preview_keyboard(
                pending["proposal"], token,
                can_save=bool(pending.get("can_save")),
                can_enable=bool(pending.get("can_enable")),
            ),
        )

    async def _test_and_enable_source(source_id: str) -> tuple[bool, str]:
        source = source_manager.get(source_id)
        if source is None:
            return False, "منبع پیدا نشد."
        if not source.method_supported():
            return False, source.disabled_reason or "روش دریافت این منبع پیاده‌سازی نشده است."
        result = await source_manager.fetch_test(source)
        if not result.get("ok"):
            return False, str(result.get("error") or "تست دریافت ناموفق بود")
        try:
            source_manager.set_enabled(source_id, True, tested_ok=True)
        except SourceValidationError as exc:
            return False, str(exc)
        _apply_live_settings(source_manager.settings)
        return True, f"{int(result.get('items') or 0)} آیتم دریافت شد"

    # ------------------------------------------------------------------
    # UI view helpers (all dashboard navigation edits the same message)
    # ------------------------------------------------------------------
    async def _edit_or_send(
        chat_id: int, message_id: int | None, text: str, keyboard: InlineKeyboardMarkup | None
    ) -> None:
        if message_id is not None:
            if await edit_card_safe(bot, chat_id, int(message_id), text, keyboard):
                return
        try:
            await bot.send_message(
                chat_id, text, parse_mode="HTML", reply_markup=keyboard
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("send ui view failed: %s", type(exc).__name__)

    async def _show_home(chat_id: int, message_id: int | None) -> None:
        await _edit_or_send(
            chat_id, message_id,
            build_dashboard_text(settings, repo),
            dashboard_home_keyboard(repo),
        )

    async def _show_pending(chat_id: int, message_id: int | None, page: int = 0) -> None:
        text, page, total_pages, items = build_pending_text(settings, repo, page)
        await _edit_or_send(
            chat_id, message_id, text,
            dashboard_pending_keyboard(page, total_pages, items),
        )

    async def _show_item(
        chat_id: int, message_id: int | None, item_id: int, *, header: str = ""
    ) -> None:
        fresh = repo.get_item(item_id)
        if not fresh:
            await _show_pending(chat_id, message_id, 0)
            return
        status = str(fresh.get("status") or "")
        version = int(fresh.get("version") or 1)
        if status == Status.PENDING_REVIEW.value:
            dashboard_edit_views.pop(item_id, None)
            await _edit_or_send(
                chat_id, message_id,
                card_text(fresh, repo.item_sources(item_id), settings, header=header),
                dashboard_item_keyboard(item_id, version),
            )
        elif status == Status.EDITING.value:
            if message_id is not None:
                dashboard_edit_views[item_id] = (chat_id, int(message_id))
            edit_header = header or "✏️ در حال ویرایش — متن جدید را در چت بفرستید."
            await _edit_or_send(
                chat_id, message_id,
                card_text(fresh, repo.item_sources(item_id), settings, header=edit_header),
                dashboard_editing_keyboard(item_id),
            )
        else:
            dashboard_edit_views.pop(item_id, None)
            can_retry = False
            if status == Status.FAILED.value:
                plog = repo.get_publish_log(item_id)
                can_retry = bool(plog and plog.get("state") == "failed_confirmed")
            text = build_item_status_text(fresh, settings)
            if header:
                text = f"{esc(header)}\n\n{text}"
            await _edit_or_send(
                chat_id, message_id, text,
                dashboard_item_status_keyboard(item_id, version, can_retry=can_retry),
            )

    async def _sync_dashboard_edit_view(item_id: int, *, header: str = "") -> None:
        target = dashboard_edit_views.pop(item_id, None)
        if not target:
            return
        cid, mid = target
        fresh = repo.get_item(item_id)
        if fresh and fresh.get("status") in (Status.PENDING_REVIEW.value, Status.EDITING.value):
            await _show_item(cid, mid, item_id, header=header)
        else:
            await _show_pending(cid, mid, 0)

    def _clear_edit_view_for(chat_id: int, message_id: int | None) -> None:
        if message_id is None:
            return
        target = (chat_id, int(message_id))
        for iid, saved in list(dashboard_edit_views.items()):
            if saved == target:
                dashboard_edit_views.pop(iid, None)

    async def _refresh_stored_card(
        item_id: int, *, header: str = "", keyboard: InlineKeyboardMarkup | None = None
    ) -> None:
        fresh = repo.get_item(item_id)
        if not fresh or not fresh.get("review_chat_id") or not fresh.get("review_message_id"):
            return
        await edit_card_safe(
            bot, int(fresh["review_chat_id"]), int(fresh["review_message_id"]),
            card_text(fresh, repo.item_sources(item_id), settings, header=header),
            keyboard,
        )

    async def _deliver_doctor_report(chat_id: int, message_id: int | None, report: str) -> None:
        chunks = split_message(report, 3000) or ["—"]
        if len(chunks) == 1:
            await _edit_or_send(chat_id, message_id, esc(chunks[0]), dashboard_nav_keyboard())
            return
        await _edit_or_send(chat_id, message_id, esc(chunks[0]), None)
        for idx, chunk in enumerate(chunks[1:]):
            kb = dashboard_nav_keyboard() if idx == len(chunks) - 2 else None
            await _edit_or_send(chat_id, None, esc(chunk), kb)

    async def _run_doctor_report() -> str:
        try:
            results = await run_doctor(settings, repo=repo, bot=bot, llm=ctx.llm, client=ctx.http)
            return format_report(results)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "doctor failed: %s",
                sanitize_text(f"{type(exc).__name__}: {str(exc)[:200]}", settings.secrets()),
            )
            safe_message = sanitize_text(str(exc)[:200], settings.secrets())
            return f"❌ اجرای doctor با خطا مواجه شد: {type(exc).__name__}: {safe_message}"

    async def _send_dashboard(message: Message) -> None:
        source_prompts.pop(int(message.chat.id), None)
        _refresh_external_sources()
        await message.answer(
            build_dashboard_text(settings, repo),
            parse_mode="HTML",
            reply_markup=dashboard_home_keyboard(repo),
        )

    # ------------------------------------------------------------------
    # commands
    # ------------------------------------------------------------------
    async def send_help(message: Message) -> None:
        source_prompts.pop(int(message.chat.id), None)
        await message.answer(
            build_help_text(), parse_mode="HTML", reply_markup=dashboard_nav_keyboard()
        )

    @router.message(CommandStart())
    async def cmd_start(message: Message) -> None:
        await _send_dashboard(message)

    @router.message(Command("menu"))
    async def cmd_menu(message: Message) -> None:
        await _send_dashboard(message)

    @router.message(Command("help"))
    async def cmd_help(message: Message) -> None:
        await send_help(message)

    @router.message(Command("status"))
    async def cmd_status(message: Message) -> None:
        await _send_dashboard(message)

    @router.message(Command("diag"))
    async def cmd_diag(message: Message) -> None:
        await message.answer(
            build_diag_text(settings, repo), parse_mode="HTML",
            reply_markup=dashboard_diag_full_keyboard(),
        )

    @router.message(Command("test"))
    async def cmd_test(message: Message) -> None:
        if "test" in running_commands:
            await message.answer("⏳ آزمایش دیگری در حال اجراست؛ چند لحظه صبر کنید.", parse_mode="HTML")
            return
        running_commands.add("test")
        try:
            placeholder = await message.answer("🧪 در حال اجرای آزمایش کامل خبر…", parse_mode="HTML")
            result = await run_test_pipeline(ctx, bot)
            await _edit_or_send(
                int(message.chat.id), int(placeholder.message_id),
                esc(result), dashboard_result_keyboard(),
            )
        finally:
            running_commands.discard("test")

    @router.message(Command("pause"))
    async def cmd_pause(message: Message) -> None:
        if repo.is_paused():
            await message.answer(
                "⏸ ربات همین حالا متوقف است.",
                parse_mode="HTML",
                reply_markup=dashboard_pause_keyboard(repo),
            )
            return
        repo.set_paused(True)
        repo.log_event("pause", "paused by admin")
        await message.answer(
            "⏸ ربات متوقف شد.",
            parse_mode="HTML",
            reply_markup=dashboard_pause_keyboard(repo),
        )

    @router.message(Command("resume"))
    async def cmd_resume(message: Message) -> None:
        if not repo.is_paused():
            await message.answer(
                "▶️ ربات همین حالا فعال است.",
                parse_mode="HTML",
                reply_markup=dashboard_pause_keyboard(repo),
            )
            return
        repo.set_paused(False)
        repo.log_event("resume", "resumed by admin")
        await message.answer(
            "▶️ ربات فعال شد.",
            parse_mode="HTML",
            reply_markup=dashboard_pause_keyboard(repo),
        )

    @router.message(Command("doctor"))
    async def cmd_doctor(message: Message) -> None:
        if "doctor" in running_commands:
            await message.answer("⏳ آزمایش doctor دیگری در حال اجراست؛ چند لحظه صبر کنید.", parse_mode="HTML")
            return
        running_commands.add("doctor")
        try:
            placeholder = await message.answer(
                "⏳ در حال بررسی ربات، کانال، مدل‌ها، فیدها و پایگاه داده…",
                parse_mode="HTML",
            )
            report = await _run_doctor_report()
            await _deliver_doctor_report(
                int(message.chat.id), int(placeholder.message_id), report
            )
        finally:
            running_commands.discard("doctor")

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
        await _sync_dashboard_edit_view(item_id)
        await message.answer(
            f"✏️ ویرایش خبر #{fa_digits(item_id)} لغو شد؛ متن قبلی دست‌نخورده ماند.",
            parse_mode="HTML",
            reply_markup=dashboard_nav_keyboard(),
        )

    @router.message(Command("cancel"))
    async def cmd_cancel(message: Message) -> None:
        chat_id = int(message.chat.id)
        had_prompt = source_prompts.pop(chat_id, None) is not None
        await message.answer(
            "لغو شد." if had_prompt else "درخواست منبعی در انتظار ورودی نبود.",
            parse_mode="HTML",
            reply_markup=dashboard_nav_keyboard(),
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
    # publish outcome helpers
    # ------------------------------------------------------------------
    async def _finish_dashboard_publish(
        item_id: int, version: int, chat_id: int, message_id: int | None, result: PublishResult
    ) -> None:
        if result.status == "published":
            header = f"✅ منتشر شد در کانال (شناسهٔ پیام: {result.message_id})"
            stored_kb: InlineKeyboardMarkup | None = None
            dash_text = (
                f"✅ <b>منتشر شد در کانال</b>\n\n"
                f"خبر #{fa_digits(item_id)} با موفقیت منتشر شد.\n"
                f"شناسهٔ پیام کانال: {fa_digits(result.message_id)}"
            )
            dash_kb = dashboard_result_keyboard()
        elif result.status == "failed":
            header = f"❌ انتشار ناموفق بود\n{result.error}\n{result.detail}"
            log_row = repo.get_publish_log(item_id)
            can_retry = bool(log_row and log_row.get("state") == "failed_confirmed")
            stored_kb = retry_keyboard(item_id, version) if can_retry else None
            dash_text = f"❌ <b>انتشار ناموفق بود</b>\n\n{esc(result.error)}\n{esc(result.detail)}"
            dash_kb = dashboard_result_keyboard(item_id, version, can_retry=can_retry)
        elif result.status == "unconfirmed":
            header = f"⚠️ وضعیت انتشار نامشخص است\n{result.error}\n{result.detail}"
            stored_kb = None
            dash_text = (
                f"⚠️ <b>وضعیت انتشار نامشخص است</b>\n\n{esc(result.error)}\n{esc(result.detail)}\n\n"
                "کانال را دستی بررسی کنید؛ برای جلوگیری از انتشار تکراری تلاش خودکار انجام نمی‌شود."
            )
            dash_kb = dashboard_result_keyboard()
        else:
            # The claim was refused. Do not overwrite a winning handler's result.
            fresh = repo.get_item(item_id)
            plog = repo.get_publish_log(item_id)
            if (fresh and fresh["status"] in (Status.PUBLISHING.value, Status.PUBLISHED.value)) or (
                plog and plog.get("state") in ("claimed", "sent")
            ):
                await _show_item(chat_id, message_id, item_id)
                return
            header = f"⚠️ انتشار انجام نشد ({result.detail})"
            stored_kb = None
            dash_text = f"⚠️ <b>انتشار انجام نشد</b>\n\n{esc(result.detail)}"
            dash_kb = dashboard_result_keyboard()
        await _refresh_stored_card(item_id, header=header, keyboard=stored_kb)
        await _edit_or_send(chat_id, message_id, dash_text, dash_kb)

    async def _finish_publish(
        item_id: int, version: int, chat_id: int, message_id: int | None,
        result: PublishResult, surface: str,
    ) -> None:
        if surface == "dashboard":
            await _finish_dashboard_publish(item_id, version, chat_id, message_id, result)
        else:
            await _update_after_publish(item_id, version, chat_id, message_id, result)

    # ------------------------------------------------------------------
    # review-card / dashboard actions
    # ------------------------------------------------------------------
    async def _handle_approve(
        cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None,
        *, surface: str = "card",
    ) -> None:
        item = repo.get_item(item_id)
        if not item:
            await _answer_cb(cb, "این خبر پیدا نشد.", show_alert=True)
            if surface == "dashboard":
                await _show_pending(chat_id, message_id, 0)
            return
        if int(item["version"]) != version:
            await _answer_cb(cb, "نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            if surface == "dashboard":
                await _show_item(chat_id, message_id, item_id)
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
                await _answer_cb(cb, messages.get(str(status), f"این کارت دیگر معتبر نیست (وضعیت: {status})."), show_alert=True)
                if surface == "dashboard" and fresh:
                    await _show_item(chat_id, message_id, item_id)
                return
        await _answer_cb(cb, "⏳ در حال انتشار در کانال…")
        result = await ctx.publisher.publish_approved(item_id, version)
        await _finish_publish(item_id, version, chat_id, message_id, result, surface)

    async def _handle_retry(
        cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None,
        *, surface: str = "card",
    ) -> None:
        item = repo.get_item(item_id)
        if not item:
            await _answer_cb(cb, "این خبر پیدا نشد.", show_alert=True)
            if surface == "dashboard":
                await _show_pending(chat_id, message_id, 0)
            return
        if int(item["version"]) != version:
            await _answer_cb(cb, "نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            if surface == "dashboard":
                await _show_item(chat_id, message_id, item_id)
            return
        plog = repo.get_publish_log(item_id)
        if not plog or plog.get("state") != "failed_confirmed" or item["status"] != Status.FAILED.value:
            await _answer_cb(cb, "این خبر قابل تلاش دوباره نیست (یا وضعیت انتشارش نامشخص است؛ کانال را دستی بررسی کنید).", show_alert=True)
            if surface == "dashboard":
                await _show_item(chat_id, message_id, item_id)
            return
        await _answer_cb(cb, "⏳ در حال تلاش دوباره برای انتشار…")
        result = await ctx.publisher.publish_approved(item_id, version)
        await _finish_publish(item_id, version, chat_id, message_id, result, surface)

    async def _handle_reject(
        cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None,
        *, surface: str = "card",
    ) -> None:
        ok = repo.reject_item(
            item_id, version, "rejected_by_admin",
            cooldown_until=repo.cooldown_until(days=settings.rejected_cooldown_days),
        )
        if not ok:
            fresh = repo.get_item(item_id)
            if fresh and fresh["status"] == Status.PUBLISHED.value:
                await _answer_cb(cb, "این خبر قبلاً منتشر شده و قابل رد نیست.", show_alert=True)
            elif fresh and int(fresh["version"]) != version:
                await _answer_cb(cb, "نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            else:
                await _answer_cb(cb, "این کارت دیگر معتبر نیست.", show_alert=True)
            if surface == "dashboard":
                await _show_item(chat_id, message_id, item_id)
            return
        await _answer_cb(cb, "❌ رد شد")
        header = f"🚫 این خبر رد شد و تا {int(settings.rejected_cooldown_days)} روز دوباره پیشنهاد نمی‌شود."
        if surface == "dashboard":
            await _refresh_stored_card(item_id, header=header, keyboard=None)
            dashboard_edit_views.pop(item_id, None)
            await _show_pending(chat_id, message_id, 0)
        else:
            await _refresh_card(
                item_id, header=header, keyboard=None, chat_id=chat_id, message_id=message_id
            )

    async def _handle_cancel(
        cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None,
        *, surface: str = "card",
    ) -> None:
        ok = repo.reject_item(
            item_id, version, "cancelled_by_admin",
            cooldown_until=repo.cooldown_until(days=settings.rejected_cooldown_days),
        )
        if not ok:
            fresh = repo.get_item(item_id)
            if fresh and fresh["status"] == Status.PUBLISHED.value:
                await _answer_cb(cb, "این خبر قبلاً منتشر شده است.", show_alert=True)
            elif fresh and int(fresh["version"]) != version:
                await _answer_cb(cb, "نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            else:
                await _answer_cb(cb, "این کارت دیگر معتبر نیست.", show_alert=True)
            if surface == "dashboard":
                await _show_item(chat_id, message_id, item_id)
            return
        await _answer_cb(cb, "🚫 لغو شد")
        header = "🚫 لغو شد. این خبر دیگر پردازش نمی‌شود."
        if surface == "dashboard":
            await _refresh_stored_card(item_id, header=header, keyboard=None)
            dashboard_edit_views.pop(item_id, None)
            await _show_pending(chat_id, message_id, 0)
        else:
            await _refresh_card(
                item_id, header=header, keyboard=None, chat_id=chat_id, message_id=message_id
            )

    async def _handle_edit(
        cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None,
        *, surface: str = "card",
    ) -> None:
        ok, reason, released = repo.start_editing(item_id, version, chat_id)
        if not ok:
            fresh = repo.get_item(item_id)
            if reason == "version_conflict":
                await _answer_cb(cb, "نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            elif fresh and fresh["status"] == Status.EDITING.value:
                await _answer_cb(cb, "این خبر همین حالا در حال ویرایش است؛ متن جدید را بفرستید یا /cancel_edit را بزنید.", show_alert=True)
            else:
                await _answer_cb(cb, "این کارت دیگر معتبر نیست.", show_alert=True)
            if surface == "dashboard" and fresh:
                await _show_item(chat_id, message_id, item_id)
            return
        await _answer_cb(cb, "✏️ حالت ویرایش فعال شد")
        # Restore cards (and any open dashboard view) of items released from editing mode.
        for other_id in released:
            other = repo.get_item(other_id)
            if other and other["status"] == Status.PENDING_REVIEW.value and other.get("review_message_id"):
                await edit_card_safe(
                    bot, int(other["review_chat_id"]), int(other["review_message_id"]),
                    card_text(other, repo.item_sources(other_id), settings),
                    review_keyboard(other_id, int(other["version"])),
                )
            await _sync_dashboard_edit_view(other_id)
        if surface == "dashboard":
            await _refresh_stored_card(item_id, header="✏️ در حال ویرایش", keyboard=None)
            if message_id is not None:
                dashboard_edit_views[item_id] = (chat_id, int(message_id))
            await _show_item(chat_id, message_id, item_id)
        else:
            await _refresh_card(
                item_id,
                header="✏️ در حال ویرایش: متن جدید را در چت بفرستید. برای انصراف /cancel_edit را بزنید.",
                keyboard=editing_keyboard(item_id), chat_id=chat_id, message_id=message_id,
            )
            await bot.send_message(
                chat_id,
                f"✏️ متن جدید خبر #{fa_digits(item_id)} را در یک پیام بفرستید.\n"
                "برای لغو ویرایش /cancel_edit را بزنید.",
                parse_mode="HTML",
            )

    async def _handle_rewrite(
        cb: CallbackQuery, item_id: int, version: int, chat_id: int, message_id: int | None,
        *, surface: str = "card",
    ) -> None:
        item = repo.get_item(item_id)
        if not item:
            await _answer_cb(cb, "این خبر پیدا نشد.", show_alert=True)
            if surface == "dashboard":
                await _show_pending(chat_id, message_id, 0)
            return
        if int(item["version"]) != version:
            await _answer_cb(cb, "نسخهٔ این کارت قدیمی است؛ کارت جدید را ببینید.", show_alert=True)
            if surface == "dashboard":
                await _show_item(chat_id, message_id, item_id)
            return
        if item["status"] not in (Status.PENDING_REVIEW.value, Status.EDITING.value):
            await _answer_cb(cb, "این خبر در وضعیت قابل بازنویسی نیست.", show_alert=True)
            if surface == "dashboard":
                await _show_item(chat_id, message_id, item_id)
            return
        if item_id in rewriting_items:
            await _answer_cb(cb, "⏳ بازنویسی این خبر همین حالا در حال انجام است.", show_alert=True)
            return
        await _answer_cb(cb, "⏳ در حال بازنویسی دوباره…")
        was_editing = item["status"] == Status.EDITING.value
        all_sources = [
            {"source_id": item.get("source_id"), "source_name": item.get("source_name"),
             "url": item.get("url"), "title": item.get("title")},
            *repo.item_sources(item_id),
        ]
        rewriting_items.add(item_id)
        try:
            output, llm_result = await rewrite_news(
                ctx.llm, item, all_sources, settings.prompts_dir,
                previous=item, context=f"rewrite_again item={item_id}",
            )
        except AllModelsFailed as exc:
            safe_error = sanitize_text(str(exc), settings.secrets())[:300]
            log.warning("rewrite_again failed item=%s: %s", item_id, safe_error)
            repo.record_llm_error("rewrite", safe_error)
            error_text = f"❌ بازنویسی دوبارهٔ خبر #{fa_digits(item_id)} ناموفق بود: {esc(safe_error)}\nکارت قبلی دست‌نخورده مانده است."
            if surface == "dashboard":
                fresh = repo.get_item(item_id)
                header = f"❌ بازنویسی دوباره ناموفق بود: {safe_error}\nکارت قبلی دست‌نخورده مانده است."
                if fresh and fresh["status"] == Status.EDITING.value:
                    header += "\n✏️ متن جدید را در چت بفرستید."
                await _show_item(chat_id, message_id, item_id, header=header)
            else:
                await bot.send_message(chat_id, error_text, parse_mode="HTML")
            return
        finally:
            rewriting_items.discard(item_id)
        new_version = repo.save_rewrite(
            item_id, output.title, output.body,
            origin="rewrite_again", new_version=True, expected_version=version,
            expected_statuses=(Status.PENDING_REVIEW.value, Status.EDITING.value),
            target_status=Status.PENDING_REVIEW.value, now=now_ts(),
        )
        if new_version is None:
            fresh = repo.get_item(item_id)
            if surface == "dashboard":
                dashboard_edit_views.pop(item_id, None)
                if fresh and fresh["status"] == Status.PENDING_REVIEW.value:
                    await _refresh_stored_card(
                        item_id, keyboard=review_keyboard(item_id, int(fresh["version"]))
                    )
                await _show_item(
                    chat_id, message_id, item_id,
                    header="⚠️ نسخهٔ خبر هم‌زمان تغییر کرد؛ نسخهٔ جدید نمایش داده شد.",
                )
            else:
                await bot.send_message(
                    chat_id,
                    f"⚠️ نسخهٔ خبر #{fa_digits(item_id)} هم‌زمان تغییر کرد (مثلاً ویرایش شد). کارت جدید را بررسی کنید.",
                    parse_mode="HTML",
                )
                if fresh and fresh["status"] == Status.PENDING_REVIEW.value and fresh.get("review_message_id"):
                    await edit_card_safe(
                        bot, int(fresh["review_chat_id"]), int(fresh["review_message_id"]),
                        card_text(fresh, repo.item_sources(item_id), settings),
                        review_keyboard(item_id, int(fresh["version"])),
                    )
                await _sync_dashboard_edit_view(item_id)
            return
        log.info("rewrite_again item=%s new_version=%s by=%s", item_id, new_version, llm_result.label)
        repo.log_event("rewrite_again", f"item={item_id} version={new_version} by={llm_result.label}")
        fresh = repo.get_item(item_id)
        if surface == "dashboard":
            dashboard_edit_views.pop(item_id, None)
            if fresh:
                await _refresh_stored_card(
                    item_id, keyboard=review_keyboard(item_id, new_version)
                )
                await _show_item(chat_id, message_id, item_id)
        else:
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
            await _sync_dashboard_edit_view(item_id)

    async def _dispatch_action(
        cb: CallbackQuery, action: str, item_id: int, version: int,
        chat_id: int, message_id: int | None, surface: str,
    ) -> None:
        if action == "approve":
            await _handle_approve(cb, item_id, version, chat_id, message_id, surface=surface)
        elif action == "retry":
            await _handle_retry(cb, item_id, version, chat_id, message_id, surface=surface)
        elif action == "reject":
            await _handle_reject(cb, item_id, version, chat_id, message_id, surface=surface)
        elif action == "cancel":
            await _handle_cancel(cb, item_id, version, chat_id, message_id, surface=surface)
        elif action == "edit":
            await _handle_edit(cb, item_id, version, chat_id, message_id, surface=surface)
        elif action == "rewrite":
            await _handle_rewrite(cb, item_id, version, chat_id, message_id, surface=surface)

    async def _handle_review_callback(cb: CallbackQuery) -> None:
        parsed = parse_callback(cb.data)
        if not parsed:
            await _answer_cb(cb)
            return
        action, item_id, version = parsed
        chat_id, message_id = _cb_ids(cb)
        await _dispatch_action(cb, action, item_id, version, chat_id, message_id, "card")

    async def _handle_source_callback(
        cb: CallbackQuery, parsed: tuple[Any, ...], chat_id: int, message_id: int | None
    ) -> None:
        kind = parsed[0]
        if kind == "src_list":
            await _answer_cb(cb)
            await _show_sources(chat_id, message_id, str(parsed[1]), int(parsed[2]))
            return
        if kind == "src_view":
            await _answer_cb(cb)
            await _show_source_detail(chat_id, message_id, str(parsed[1]))
            return
        if kind == "src_search":
            source_prompts[chat_id] = "search"
            await _answer_cb(cb)
            await _edit_or_send(
                chat_id, message_id,
                "🔎 <b>جست‌وجوی منابع</b>\n\nعبارت جست‌وجو را بفرستید (بخشی از نام، شناسه، URL، دسته، نوع یا موضوع).\nبرای لغو /cancel را بزنید.",
                source_prompt_keyboard(),
            )
            return
        if kind == "src_add":
            source_prompts[chat_id] = "url"
            await _answer_cb(cb)
            await _edit_or_send(
                chat_id, message_id,
                "➕ <b>افزودن منبع با URL</b>\n\n"
                "آدرس فید RSS/Atom، صفحهٔ Releases گیت‌هاب، JSON API یا صفحهٔ Changelog را بفرستید.\n\n"
                "مراحل: بررسی امنیتی (SSRF) ← تشخیص نوع ← تست دریافت ← پیش‌نمایش مشخصات ← تأیید شما.\n"
                "منبع هرگز خودکار فعال نمی‌شود.\nبرای لغو /cancel را بزنید.",
                source_prompt_keyboard(),
            )
            return
        if kind == "src_test":
            source_id = str(parsed[1])
            source = source_manager.get(source_id)
            if source is None:
                await _answer_cb(cb, "منبع پیدا نشد.", show_alert=True)
                await _show_sources(chat_id, message_id, "all", 0)
                return
            result = await source_manager.fetch_test(source)
            if result.get("ok"):
                header = (
                    f"🧪 تست دریافت موفق: {fa_digits(result.get('items', 0))} آیتم قابل‌استفاده "
                    f"از {fa_digits(result.get('entries', 0))} ورودی"
                )
                await _answer_cb(cb, "✅ تست دریافت موفق بود")
            else:
                safe_error = sanitize_text(
                    str(result.get('error') or ''), settings.secrets()
                )[:220]
                header = f"🧪 تست دریافت ناموفق: {safe_error}"
                await _answer_cb(cb, "❌ تست دریافت ناموفق بود", show_alert=True)
            await _show_source_detail(chat_id, message_id, source_id, header=header)
            return
        if kind == "src_enable":
            source_id = str(parsed[1])
            ok, detail = await _test_and_enable_source(source_id)
            if ok:
                await _answer_cb(cb, "✅ منبع تست و فعال شد")
                await _show_source_detail(
                    chat_id, message_id, source_id,
                    header=f"✅ تست دریافت موفق ({fa_digits(detail)}) و منبع فعال شد.",
                )
            else:
                await _answer_cb(cb, f"برای فعال‌سازی تست موفق لازم است: {detail}"[:190], show_alert=True)
                await _show_source_detail(
                    chat_id, message_id, source_id,
                    header=f"⚠️ تست دریافت ناموفق بود؛ منبع غیرفعال ماند: {detail[:200]}",
                )
            return
        if kind == "src_disable":
            source_id = str(parsed[1])
            try:
                source_manager.set_enabled(source_id, False)
            except SourceValidationError as exc:
                await _answer_cb(cb, str(exc), show_alert=True)
                return
            _apply_live_settings(source_manager.settings)
            await _answer_cb(cb, "⏸ منبع غیرفعال شد")
            await _show_source_detail(
                chat_id, message_id, source_id, header="⏸ منبع غیرفعال شد."
            )
            return
        if kind == "src_del":
            source_id = str(parsed[1])
            row = _source_row(source_id)
            if row is None:
                await _answer_cb(cb, "منبع پیدا نشد.", show_alert=True)
                await _show_sources(chat_id, message_id, "all", 0)
                return
            await _answer_cb(cb)
            await _edit_or_send(
                chat_id, message_id,
                f"🗑 <b>حذف منبع «{esc(row['name'])}»؟</b>\n\n"
                "منبع از config.yaml حذف می‌شود و دیگر دریافت نمی‌شود. "
                "اخبار و تاریخچهٔ سلامت قبلی در پایگاه داده حفظ می‌شوند.",
                source_delete_keyboard(source_id),
            )
            return
        if kind == "src_delok":
            source_id = str(parsed[1])
            removed = source_manager.remove_source(source_id)
            if removed:
                _apply_live_settings(source_manager.settings)
                await _answer_cb(cb, "🗑 منبع حذف شد (تاریخچه حفظ شد)")
            else:
                await _answer_cb(cb, "منبع پیدا نشد.", show_alert=True)
            await _show_sources(chat_id, message_id, "all", 0)
            return
        if kind == "src_ef":
            source_id, field = str(parsed[1]), str(parsed[2])
            source = source_manager.get(source_id)
            if source is None:
                await _answer_cb(cb, "منبع پیدا نشد.", show_alert=True)
                await _show_sources(chat_id, message_id, "all", 0)
                return
            changes: dict[str, Any] = {}
            if field == "cat":
                base = list(SOURCE_CATEGORIES)
                idx = base.index(source.category) if source.category in base else -1
                changes["category"] = base[(idx + 1) % len(base)]
                label = changes["category"]
            elif field == "type":
                base = list(SOURCE_TYPES)
                idx = base.index(source.source_type) if source.source_type in base else -1
                new_type = base[(idx + 1) % len(base)]
                changes["source_type"] = new_type
                changes["editorial_priority"] = SOURCE_TYPE_DEFAULT_PRIORITY.get(
                    new_type, source.editorial_priority
                )
                label = new_type
            elif field == "trust":
                nxt = next(
                    (c for c in TRUST_CHOICES if c > float(source.weight) + 1e-9), TRUST_CHOICES[0]
                )
                changes["weight"] = nxt
                label = str(nxt)
            else:  # prio
                changes["editorial_priority"] = (int(source.editorial_priority) % 5) + 1
                label = str(changes["editorial_priority"])
            try:
                source_manager.update_source(source_id, **changes)
            except SourceValidationError as exc:
                await _answer_cb(cb, f"ویرایش ناموفق بود: {exc}"[:190], show_alert=True)
                return
            _apply_live_settings(source_manager.settings)
            await _answer_cb(cb, f"به‌روزرسانی شد: {label}")
            await _show_source_detail(
                chat_id, message_id, source_id, header="✏️ مشخصات منبع به‌روزرسانی شد."
            )
            return
        if kind == "src_pf":
            token, field = str(parsed[1]), str(parsed[2])
            pending = _get_source_preview(token)
            if not pending:
                await _answer_cb(cb, "این پیش‌نمایش منقضی شده است.", show_alert=True)
                await _show_sources(chat_id, message_id, "all", 0)
                return
            proposal = pending["proposal"]
            if field == "cat":
                cur = str(proposal.get("category") or "")
                base = list(SOURCE_CATEGORIES)
                idx = base.index(cur) if cur in base else -1
                proposal["category"] = base[(idx + 1) % len(base)]
                label = proposal["category"]
            elif field == "type":
                cur = str(proposal.get("source_type") or "")
                base = list(SOURCE_TYPES)
                idx = base.index(cur) if cur in base else -1
                proposal["source_type"] = base[(idx + 1) % len(base)]
                proposal["editorial_priority"] = SOURCE_TYPE_DEFAULT_PRIORITY.get(
                    proposal["source_type"], proposal.get("editorial_priority", 3)
                )
                label = proposal["source_type"]
            elif field == "trust":
                cur = float(proposal.get("weight") or 0.0)
                nxt = next((c for c in TRUST_CHOICES if c > cur + 1e-9), TRUST_CHOICES[0])
                proposal["weight"] = nxt
                label = str(nxt)
            elif field == "prio":
                cur = int(proposal.get("editorial_priority") or 1)
                proposal["editorial_priority"] = (cur % 5) + 1
                label = str(proposal["editorial_priority"])
            else:  # interval
                cur = int(proposal.get("interval_minutes") or 0)
                choices = (0, 15, 30, 60, 120, 240, 360, 720, 1440)
                nxt = next((c for c in choices if c > cur), 0)
                proposal["interval_minutes"] = nxt
                label = str(nxt)
            await _answer_cb(cb, f"به‌روزرسانی شد: {label}")
            await _show_source_preview(chat_id, message_id, token)
            return
        if kind == "src_psave":
            token = str(parsed[1])
            pending = _get_source_preview(token)
            if not pending:
                await _answer_cb(cb, "این پیش‌نمایش منقضی شده است.", show_alert=True)
                await _show_sources(chat_id, message_id, "all", 0)
                return
            try:
                saved = source_manager.add_source(pending["proposal"], enable=False, tested_ok=False)
            except SourceValidationError as exc:
                await _answer_cb(cb, f"ذخیره ناموفق بود: {exc}"[:190], show_alert=True)
                return
            source_previews.pop(token, None)
            _apply_live_settings(source_manager.settings)
            await _answer_cb(cb, "💾 منبع غیرفعال ذخیره شد")
            await _show_source_detail(
                chat_id, message_id, saved.id,
                header="💾 منبع به‌صورت غیرفعال ذخیره شد؛ برای فعال‌سازی از «تست و فعال‌سازی» استفاده کنید.",
            )
            return
        if kind == "src_penable":
            token = str(parsed[1])
            pending = _get_source_preview(token)
            if not pending:
                await _answer_cb(cb, "این پیش‌نمایش منقضی شده است.", show_alert=True)
                await _show_sources(chat_id, message_id, "all", 0)
                return
            if not pending.get("can_enable"):
                await _answer_cb(cb, "این منبع هنوز تست موفق/آداپتور پیاده‌سازی‌شده ندارد و فعال نمی‌شود.", show_alert=True)
                return
            proposal = dict(pending["proposal"])
            try:
                candidate = source_manager.build_candidate(proposal)
            except SourceValidationError as exc:
                await _answer_cb(cb, f"مشخصات منبع نامعتبر است: {exc}"[:190], show_alert=True)
                return
            if not candidate.method_supported():
                await _answer_cb(cb, "روش دریافت این منبع پیاده‌سازی نشده و فعال نمی‌شود.", show_alert=True)
                return
            test = await source_manager.fetch_test(candidate)
            if not test.get("ok"):
                safe_test_error = sanitize_text(
                    str(test.get("error") or ""), settings.secrets()
                )[:300]
                pending["test_error"] = f"تست دریافت پیش از فعال‌سازی ناموفق بود: {safe_test_error}"
                await _answer_cb(cb, "❌ تست دریافت ناموفق بود؛ منبع فعال نشد.", show_alert=True)
                await _show_source_preview(chat_id, message_id, token)
                return
            try:
                saved = source_manager.add_source(proposal, enable=True, tested_ok=True)
            except SourceValidationError as exc:
                await _answer_cb(cb, f"فعال‌سازی ناموفق بود: {exc}"[:190], show_alert=True)
                return
            source_previews.pop(token, None)
            _apply_live_settings(source_manager.settings)
            await _answer_cb(cb, "✅ منبع فعال شد")
            await _show_source_detail(
                chat_id, message_id, saved.id,
                header=f"✅ تست دریافت موفق ({fa_digits(test.get('items', 0))} آیتم) و منبع فعال شد.",
            )
            return
        if kind == "src_pcancel":
            source_previews.pop(str(parsed[1]), None)
            await _answer_cb(cb, "لغو شد")
            await _show_sources(chat_id, message_id, "all", 0)
            return

    async def _handle_ui_callback(cb: CallbackQuery) -> None:
        _refresh_external_sources()
        parsed = parse_ui_callback(cb.data)
        if not parsed:
            await _answer_cb(cb)
            return
        kind = parsed[0]
        chat_id, message_id = _cb_ids(cb)
        if kind.startswith("src_"):
            await _handle_source_callback(cb, parsed, chat_id, message_id)
            return
        source_prompts.pop(chat_id, None)

        if kind == "act":
            await _dispatch_action(
                cb, parsed[1], parsed[2], parsed[3], chat_id, message_id, "dashboard"
            )
            return

        if kind == "edit_cancel":
            item_id = int(parsed[1])
            item = repo.get_item(item_id)
            if not item or item["status"] != Status.EDITING.value:
                await _answer_cb(cb, "این خبر در حال ویرایش نیست.", show_alert=True)
                fresh = repo.get_item(item_id)
                if fresh:
                    await _show_item(chat_id, message_id, item_id)
                return
            target = dashboard_edit_views.pop(item_id, None)
            repo.cancel_editing(item_id)
            await _answer_cb(cb, "✏️ ویرایش لغو شد")
            fresh = repo.get_item(item_id)
            stored_mid = int(fresh.get("review_message_id") or 0) if fresh else 0
            if fresh and stored_mid:
                await edit_card_safe(
                    bot, int(fresh["review_chat_id"]), stored_mid,
                    card_text(fresh, repo.item_sources(item_id), settings),
                    review_keyboard(item_id, int(fresh["version"])),
                )
            if message_id is None or int(message_id) != stored_mid:
                await _show_item(chat_id, message_id, item_id)
            if target and target != (chat_id, message_id):
                await _show_item(target[0], target[1], item_id)
            return

        if kind in ("home", "refresh"):
            _clear_edit_view_for(chat_id, message_id)
            await _answer_cb(cb, "🔄 به‌روزرسانی شد" if kind == "refresh" else None)
            await _show_home(chat_id, message_id)
            return
        if kind == "pending":
            _clear_edit_view_for(chat_id, message_id)
            await _answer_cb(cb)
            await _show_pending(chat_id, message_id, int(parsed[1]))
            return
        if kind == "item":
            target_item = int(parsed[1])
            if message_id is not None:
                saved_target = (chat_id, int(message_id))
                for iid, saved in list(dashboard_edit_views.items()):
                    if saved == saved_target and iid != target_item:
                        dashboard_edit_views.pop(iid, None)
            await _answer_cb(cb)
            await _show_item(chat_id, message_id, target_item)
            return
        if kind == "status":
            _clear_edit_view_for(chat_id, message_id)
            await _answer_cb(cb)
            await _edit_or_send(
                chat_id, message_id, build_status_text(settings, repo), dashboard_nav_keyboard()
            )
            return
        if kind == "diag":
            _clear_edit_view_for(chat_id, message_id)
            await _answer_cb(cb)
            await _edit_or_send(
                chat_id, message_id,
                build_diag_summary(settings, repo, REJECT_REASON_LABELS_FA),
                dashboard_diag_keyboard(),
            )
            return
        if kind == "diag_full":
            await _answer_cb(cb)
            await _edit_or_send(
                chat_id, message_id, build_diag_text(settings, repo), dashboard_diag_full_keyboard()
            )
            return
        if kind == "help":
            _clear_edit_view_for(chat_id, message_id)
            await _answer_cb(cb)
            await _edit_or_send(chat_id, message_id, build_help_text(), dashboard_nav_keyboard())
            return
        if kind == "toggle_pause":
            _clear_edit_view_for(chat_id, message_id)
            if repo.is_paused():
                repo.set_paused(False)
                repo.log_event("resume", "resumed by admin")
                await _answer_cb(cb, "▶️ ربات فعال شد")
            else:
                repo.set_paused(True)
                repo.log_event("pause", "paused by admin")
                await _answer_cb(cb, "⏸ ربات متوقف شد")
            await _show_home(chat_id, message_id)
            return
        if kind == "test":
            _clear_edit_view_for(chat_id, message_id)
            if "test" in running_commands:
                await _answer_cb(cb, "⏳ آزمایش دیگری در حال اجراست؛ چند لحظه صبر کنید.", show_alert=True)
                return
            running_commands.add("test")
            try:
                await _answer_cb(cb, "⏳ در حال اجرای آزمایش…")
                await _edit_or_send(chat_id, message_id, "🧪 در حال اجرای آزمایش کامل خبر…", None)
                result = await run_test_pipeline(ctx, bot)
                await _edit_or_send(
                    chat_id, message_id, esc(result), dashboard_result_keyboard()
                )
            finally:
                running_commands.discard("test")
            return
        if kind == "doctor":
            _clear_edit_view_for(chat_id, message_id)
            if "doctor" in running_commands:
                await _answer_cb(cb, "⏳ آزمایش doctor دیگری در حال اجراست؛ چند لحظه صبر کنید.", show_alert=True)
                return
            running_commands.add("doctor")
            try:
                await _answer_cb(cb, "⏳ در حال بررسی سیستم…")
                await _edit_or_send(
                    chat_id, message_id,
                    "⏳ در حال بررسی ربات، کانال، مدل‌ها، فیدها و پایگاه داده…", None,
                )
                report = await _run_doctor_report()
                await _deliver_doctor_report(chat_id, message_id, report)
            finally:
                running_commands.discard("doctor")
            return

    # ------------------------------------------------------------------
    # admin edit: next plain text message while an item is in editing mode
    # ------------------------------------------------------------------
    async def _handle_admin_text(message: Message) -> None:
        _refresh_external_sources()
        chat_id = int(message.chat.id)
        prompt_mode = source_prompts.pop(chat_id, None)
        if prompt_mode == "search":
            query = (message.text or "").strip()
            if not query:
                source_prompts[chat_id] = "search"
                await message.answer(
                    "عبارت جست‌وجو خالی است؛ دوباره بفرستید یا /cancel را بزنید.",
                    parse_mode="HTML", reply_markup=source_prompt_keyboard(),
                )
                return
            await _show_sources(chat_id, None, "all", 0, query[:120])
            return
        if prompt_mode == "url":
            url = (message.text or "").strip()
            if not url.startswith(("http://", "https://")) or len(url) > 1000:
                source_prompts[chat_id] = "url"
                await message.answer(
                    "آدرس باید با http:// یا https:// شروع شود و حداکثر ۱۰۰۰ نویسه باشد؛ دوباره بفرستید یا /cancel را بزنید.",
                    parse_mode="HTML", reply_markup=source_prompt_keyboard(),
                )
                return
            placeholder = await message.answer(
                "⏳ در حال بررسی امنیتی، تشخیص نوع و تست دریافت…", parse_mode="HTML"
            )
            try:
                preview = await source_manager.preview_add(url)
            except Exception as exc:  # noqa: BLE001
                log.exception("source preview failed")
                await _edit_or_send(
                    chat_id, int(placeholder.message_id),
                    f"❌ بررسی منبع ناموفق بود: {esc(type(exc).__name__)}",
                    source_prompt_keyboard(),
                )
                return
            if preview.get("blocked"):
                await _edit_or_send(
                    chat_id, int(placeholder.message_id),
                    f"⛔ <b>آدرس رد شد</b>\n\n{esc(str(preview.get('error') or 'بررسی امنیتی ناموفق بود'))}\n\n"
                    "هیچ چیزی ذخیره یا فعال نشد.",
                    source_prompt_keyboard(),
                )
                return
            if preview.get("duplicate_of"):
                await _edit_or_send(
                    chat_id, int(placeholder.message_id),
                    f"♻️ <b>این منبع از قبل در فهرست وجود دارد</b>\n\n"
                    f"شناسه: <code>{esc(str(preview.get('duplicate_of')))}</code>\n"
                    f"{esc(str(preview.get('error') or ''))}\n\n"
                    "برای مشاهده یا ویرایش، آن را از فهرست منابع باز کنید.",
                    source_prompt_keyboard(),
                )
                return
            if not preview.get("proposal"):
                await _edit_or_send(
                    chat_id, int(placeholder.message_id),
                    "❌ نوع این آدرس قابل تشخیص نبود؛ چیزی ذخیره یا فعال نشد.\n"
                    f"{esc(str(preview.get('error') or ''))}",
                    source_prompt_keyboard(),
                )
                return
            token = secrets.token_hex(4)
            preview["chat_id"] = chat_id
            preview["token"] = token
            preview["created_at"] = time.time()
            source_previews[token] = preview
            _prune_source_previews()
            await _show_source_preview(chat_id, int(placeholder.message_id), token)
            return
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
                f"متن خیلی بلند است ({len(text)} نویسه)؛ حداکثر ۳۸۰۰ نویسه مجاز است تا همراه عنوان و امضای پست در سقف ۴۰۹۶ تلگرام جا شود.",
                parse_mode="HTML",
            )
            return
        expected_version = int(item.get("editing_version") or item["version"])
        had_dashboard_view = item_id in dashboard_edit_views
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
            await _sync_dashboard_edit_view(item_id)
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
        await _sync_dashboard_edit_view(item_id)
        if not had_dashboard_view:
            await message.answer(
                f"✅ متن خبر #{fa_digits(item_id)} ویرایش شد (نسخهٔ {fa_digits(new_version)}).",
                parse_mode="HTML",
                reply_markup=dashboard_nav_keyboard(),
            )

    @router.callback_query(F.data.startswith("rv:"))
    async def on_callback(cb: CallbackQuery) -> None:
        try:
            await _handle_review_callback(cb)
        except Exception as exc:  # noqa: BLE001 - DB/IO errors must never crash polling
            log.error(
                "review callback failed: %s",
                sanitize_text(f"{type(exc).__name__}: {str(exc)[:200]}", settings.secrets()),
            )
            await _answer_cb(
                cb, "⚠️ خطای موقت در پردازش درخواست؛ لطفاً دوباره تلاش کنید.", show_alert=True
            )

    @router.callback_query(F.data.startswith("ui:"))
    async def on_ui_callback(cb: CallbackQuery) -> None:
        try:
            await _handle_ui_callback(cb)
        except Exception as exc:  # noqa: BLE001 - YAML/SQLite-locked/I/O errors must not crash polling
            log.error(
                "ui callback failed: %s",
                sanitize_text(f"{type(exc).__name__}: {str(exc)[:200]}", settings.secrets()),
            )
            await _answer_cb(
                cb, "⚠️ خطای موقت در پردازش درخواست؛ لطفاً دوباره تلاش کنید.", show_alert=True
            )

    @router.message(F.text, ~F.text.startswith("/"))
    async def on_admin_text(message: Message) -> None:
        try:
            await _handle_admin_text(message)
        except Exception as exc:  # noqa: BLE001 - YAML/SQLite-locked/I/O errors must not crash polling
            log.error(
                "admin text handler failed: %s",
                sanitize_text(f"{type(exc).__name__}: {str(exc)[:200]}", settings.secrets()),
            )
            try:
                await message.answer(
                    "⚠️ خطای موقت در پردازش پیام؛ لطفاً کمی بعد دوباره تلاش کنید.",
                    parse_mode="HTML",
                )
            except Exception:  # noqa: BLE001 - best effort only
                pass

    return router
