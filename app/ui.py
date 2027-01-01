"""Interactive Persian dashboard: compact views and inline keyboards."""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from .config import (
    CATEGORY_LABELS_FA,
    FETCH_METHOD_LABELS_FA,
    SOURCE_CATEGORIES,
    SOURCE_TYPE_LABELS_FA,
    SOURCE_TYPES,
    Settings,
    source_method_supported,
)
from .post import esc, fa_digits
from .redaction import redact_url, sanitize_text
from .repository import Repository, STATUS_LABELS_FA, Status
from .timeutil import format_age, format_local, now_ts, start_of_day_ts

PENDING_PAGE_SIZE = 4
SOURCES_PAGE_SIZE = 5
_SOURCE_ID_RE = re.compile(r"^[a-z0-9_]{1,40}$")
_SOURCE_TOKEN_RE = re.compile(r"^[a-f0-9]{4,16}$")

HELP_TEXT = """ℹ️ <b>راهنمای ربات</b>

از داشبورد مدیریت می‌توانید وضعیت، صف، آمار، سلامت منابع و خبرهای منتظر تأیید را ببینید، خبر آزمایشی بسازید و منابع خبری را مدیریت کنید.

<b>مدیریت منابع:</b>
در داشبورد «📚 مدیریت منابع» را باز کنید. منابع فعال/غیرفعال را فهرست، جست‌وجو و فیلتر کنید، جزئیات و سلامت هر منبع را ببینید، فید را آزمایش کنید، منبع را فعال/غیرفعال یا حذف کنید و با فرستادن URL منبع جدید، بعد از بررسی امنیتی، تشخیص نوع، تست دریافت و پیش‌نمایش، آن را با تأیید خودتان ذخیره یا فعال کنید. افزودن با URL هرگز منبع را خودکار فعال نمی‌کند.

<b>دستورات سریع:</b>
/start یا /menu — داشبورد مدیریت
/status — وضعیت و آمار
/test — آزمایش کامل با تازه‌ترین خبر
/doctor — بررسی اتصال‌ها و فیدها
/diag — گزارش تشخیصی
/pause و /resume — توقف و ادامهٔ کار خودکار
/cancel_edit — لغو ویرایش در حال انجام
/cancel — لغو جست‌وجو یا افزودن منبع
/help — همین راهنما"""

STATUS_ICONS: dict[str, str] = {
    Status.FRESH.value: "🆕",
    Status.SCORED.value: "📊",
    Status.REWRITTEN.value: "✍️",
    Status.PENDING_REVIEW.value: "📝",
    Status.EDITING.value: "✏️",
    Status.APPROVED.value: "👍",
    Status.PUBLISHING.value: "📤",
    Status.PUBLISHED.value: "✅",
    Status.REJECTED.value: "❌",
    Status.STALE.value: "⏳",
    Status.FAILED.value: "⚠️",
}

# Shared review-action layout: primary action full-width, secondary actions paired.
REVIEW_ACTION_ROWS: tuple[tuple[tuple[str, str], ...], ...] = (
    (("✅ تأیید و انتشار", "approve"),),
    (("✏️ ویرایش", "edit"), ("🔄 بازنویسی", "rewrite")),
    (("❌ رد", "reject"), ("🚫 انصراف", "cancel")),
)


def _btn(label: str, data: str) -> InlineKeyboardButton:
    return InlineKeyboardButton(text=label, callback_data=data)


def _shorten(text: Any, limit: int = 90) -> str:
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: limit - 1].rstrip() + "…"


def _setting_ts(repo: Repository, key: str) -> int | None:
    raw = repo.get_setting(key)
    if raw and str(raw).isdigit():
        return int(raw)
    return None


def _score_text(score: Any) -> str:
    if score is None:
        return "—"
    try:
        value = float(score)
    except (TypeError, ValueError):
        return "—"
    return fa_digits(f"{value:.1f}".rstrip("0").rstrip("."))


def _source_health(settings: Settings, repo: Repository) -> tuple[int, int, list[tuple[str, str]]]:
    health = {h["id"]: h for h in repo.source_health()}
    enabled = [s for s in settings.sources if s.effectively_enabled()]
    healthy = 0
    failing: list[tuple[str, str]] = []
    for source in enabled:
        row = health.get(source.id)
        if row and row.get("last_ok_at") and (
            not row.get("last_error_at") or row["last_ok_at"] >= row["last_error_at"]
        ):
            healthy += 1
        else:
            failing.append((source.name, str((row or {}).get("last_error") or "هنوز بررسی نشده")))
    return healthy, len(enabled), failing


def _published_today(settings: Settings, repo: Repository, now: int) -> int:
    day_start = start_of_day_ts(now, settings.timezone)
    return repo.count_published_today(day_start, day_start + 86400)


def _model_chain(settings: Settings) -> str:
    return "، ".join(
        (p.models[0] + (f" (+{len(p.models) - 1})" if len(p.models) > 1 else ""))
        for p in settings.chain if p.models
    ) or "—"


def build_dashboard_text(settings: Settings, repo: Repository) -> str:
    now = now_ts()
    paused = repo.is_paused()
    counts = repo.counts_by_status()
    total = sum(counts.values())
    pending = counts.get(Status.PENDING_REVIEW.value, 0)
    editing = counts.get(Status.EDITING.value, 0)
    queue = repo.queue_breakdown()
    published_today = _published_today(settings, repo, now)
    healthy, enabled_count, failing = _source_health(settings, repo)
    last_collect = _setting_ts(repo, "last_collection_at")

    state = "⏸ <b>متوقف</b>" if paused else "▶️ <b>فعال</b>"
    health_line = f"🩺 منابع {fa_digits(healthy)}/{fa_digits(enabled_count)}"
    if failing:
        health_line += f" · ⚠️ {fa_digits(len(failing))} مشکل‌دار"
    collect_age = fa_digits(format_age(last_collect, now)) if last_collect else "—"

    lines = [
        "📊 <b>داشبورد مدیریت</b>",
        "",
        f"{state}  ·  {health_line}",
        f"🕒 آخرین جمع‌آوری: {esc(collect_age)}",
        "",
        f"📰 کل اخبار: {fa_digits(total)}  ·  📥 صف پردازش: {fa_digits(queue['processing'])}",
        f"📝 منتظر تأیید: {fa_digits(pending)}  ·  ✏️ در حال ویرایش: {fa_digits(editing)}",
        f"📤 در نوبت انتشار: {fa_digits(queue['publishing'])}  ·  ⏳ کهنه: {fa_digits(queue['stale'])}",
        f"✅ منتشرشده امروز: {fa_digits(published_today)}  ·  ♾ بدون سقف روزانه",
    ]
    if paused:
        lines.extend(["", "برای ادامهٔ کار، دکمهٔ «ادامهٔ ربات» را بزنید."])
    return "\n".join(lines)


def build_pending_text(
    settings: Settings, repo: Repository, page: int = 0
) -> tuple[str, int, int, list[dict[str, Any]]]:
    counts = repo.counts_by_status()
    pending = counts.get(Status.PENDING_REVIEW.value, 0)
    editing = counts.get(Status.EDITING.value, 0)
    total = pending + editing
    total_pages = max(1, (total + PENDING_PAGE_SIZE - 1) // PENDING_PAGE_SIZE)
    page = max(0, min(int(page), total_pages - 1))
    items = (
        repo.list_pending_reviews(limit=PENDING_PAGE_SIZE, offset=page * PENDING_PAGE_SIZE)
        if total else []
    )
    now = now_ts()
    lines = ["📝 <b>منتظر تأیید</b>"]
    if not total:
        lines.extend(["", "✅ خبری در انتظار تأیید نیست."])
        return "\n".join(lines), page, total_pages, items

    summary = f"{fa_digits(pending)} خبر در انتظار تأیید"
    if editing:
        summary += f" · {fa_digits(editing)} در حال ویرایش"
    lines.append(summary)
    if total_pages > 1:
        lines.append(f"صفحهٔ {fa_digits(page + 1)} از {fa_digits(total_pages)}")
    lines.append("")
    for idx, item in enumerate(items, start=page * PENDING_PAGE_SIZE + 1):
        status = str(item.get("status") or "")
        is_editing = status == Status.EDITING.value
        title = item.get("title_fa") or item.get("title") or "بدون عنوان"
        meta = [f"⭐ {_score_text(item.get('score'))}"]
        ts = item.get("published_at") or item.get("updated_at")
        meta.append(f"🕒 {fa_digits(format_age(int(ts), now) if ts else '—')}")
        source = item.get("source_name")
        if source:
            meta.append(f"🏷 {esc(_shorten(source, 28))}")
        marker = "✏️" if is_editing else f"{fa_digits(idx)}."
        lines.append(f"{marker} <b>#{fa_digits(item.get('id', ''))}</b> · " + " · ".join(meta))
        lines.append(f"<b>{esc(_shorten(title, 85))}</b>")
        if is_editing:
            lines.append("در حال ویرایش — منتظر متن جدید شماست")
        lines.append("")
    return "\n".join(lines).rstrip(), page, total_pages, items


def build_status_text(settings: Settings, repo: Repository) -> str:
    now = now_ts()
    paused = repo.is_paused()
    counts = repo.counts_by_status()
    queue = repo.queue_breakdown()
    published_today = _published_today(settings, repo, now)
    llm_today = repo.get_daily_counter("llm_requests", now=now, tz_name=settings.timezone)
    last_collect = _setting_ts(repo, "last_collection_at")
    last_process = _setting_ts(repo, "last_processing_at")
    healthy, enabled_count, failing = _source_health(settings, repo)

    stats_txt = ""
    stats_raw = repo.get_setting("last_collection_stats")
    if stats_raw:
        try:
            st = json.loads(stats_raw)
            stats_txt = (
                f" · تازه {fa_digits(st.get('new_items', 0))}"
                f" · خطا {fa_digits(st.get('sources_failed', 0))}"
            )
        except Exception:  # noqa: BLE001
            stats_txt = ""

    def _status_parts(statuses: tuple[Status, ...]) -> str:
        found = [
            f"{STATUS_LABELS_FA.get(st.value, st.value)} {fa_digits(counts.get(st.value, 0))}"
            for st in statuses
            if counts.get(st.value, 0)
        ]
        return "، ".join(found)

    processing_parts = _status_parts((Status.FRESH, Status.SCORED, Status.REWRITTEN))
    publishing_parts = _status_parts((Status.APPROVED, Status.PUBLISHING))
    unhealthy = repo.count_for_status([Status.FAILED.value])

    lines = [
        "📊 <b>وضعیت کامل</b>",
        "",
        "<b>وضعیت</b>",
        f"• ربات: {'⏸ متوقف' if paused else '▶️ فعال'}",
        f"• منابع سالم: {fa_digits(healthy)}/{fa_digits(enabled_count)}",
        f"• آخرین جمع‌آوری: {esc(format_local(last_collect, settings.timezone))} "
        f"({esc(fa_digits(format_age(last_collect, now)))}){esc(stats_txt)}",
        f"• آخرین پردازش: {esc(format_local(last_process, settings.timezone))} "
        f"({esc(fa_digits(format_age(last_process, now)))})",
        "",
        "<b>صف و انتشار</b>",
        f"• صف پردازش: {fa_digits(queue['processing'])}"
        + (f" ({esc(processing_parts)})" if processing_parts else ""),
        f"• منتظر تأیید: {fa_digits(counts.get(Status.PENDING_REVIEW.value, 0))}"
        f"  ·  ✏️ در حال ویرایش: {fa_digits(counts.get(Status.EDITING.value, 0))}",
        f"• در نوبت انتشار: {fa_digits(queue['publishing'])}"
        + (f" ({esc(publishing_parts)})" if publishing_parts else ""),
        f"• کهنه: {fa_digits(queue['stale'])}  ·  ناموفق: {fa_digits(unhealthy)}",
        "",
        "<b>امروز</b>",
        f"• منتشرشده: {fa_digits(published_today)}",
        "• بدون سقف روزانه؛ کنترل بار با زمان‌بندی و هم‌روندی منابع",
        f"• درخواست مدل: {fa_digits(llm_today)}",
        "",
        "<b>سلامت منابع</b>",
        f"• سالم: {fa_digits(healthy)}/{fa_digits(enabled_count)}",
    ]
    if failing:
        lines.append("• مشکل‌دار:")
        secrets = settings.secrets()
        for name, err in failing[:5]:
            safe_err = _shorten(sanitize_text(err, secrets), 70)
            lines.append(f"  ◦ {esc(name)}: {esc(safe_err)}")
        if len(failing) > 5:
            lines.append(f"  ◦ … و {fa_digits(len(failing) - 5)} منبع دیگر")
    lines.extend(["", "<b>مدل</b>", f"• {esc(_model_chain(settings))}"])
    if settings.skipped_providers:
        skipped = "، ".join(f"{pid}: {why}" for pid, why in settings.skipped_providers)
        lines.append(f"• غیرفعال: {esc(skipped)}")
    return "\n".join(lines)


def build_diag_summary(
    settings: Settings, repo: Repository, reason_labels: dict[str, str]
) -> str:
    now = now_ts()
    counts = repo.counts_by_status()
    total = sum(counts.values())
    last_collect = _setting_ts(repo, "last_collection_at")
    last_process = _setting_ts(repo, "last_processing_at")
    reasons = repo.rejected_reason_counts()
    lines = ["📈 <b>آمار و خطاها</b>", "", f"📰 کل اخبار: {fa_digits(total)}"]
    nonzero = [
        f"{STATUS_LABELS_FA.get(st.value, st.value)} {fa_digits(counts.get(st.value, 0))}"
        for st in Status if counts.get(st.value, 0)
    ]
    if nonzero:
        lines.append("📊 " + " · ".join(nonzero))
    if reasons:
        top = list(reasons.items())[:4]
        lines.append("🚫 دلایل رد: " + " · ".join(
            f"{esc(reason_labels.get(reason, reason))} {fa_digits(n)}" for reason, n in top
        ))
    else:
        lines.append("🚫 دلایل رد: ندارد")
    lines.extend([
        "",
        f"🕒 آخرین جمع‌آوری: {esc(format_local(last_collect, settings.timezone))} "
        f"({esc(fa_digits(format_age(last_collect, now)))})",
        f"🕒 آخرین پردازش: {esc(format_local(last_process, settings.timezone))} "
        f"({esc(fa_digits(format_age(last_process, now)))})",
        f"🧠 درخواست مدل امروز: {fa_digits(repo.get_daily_counter('llm_requests', now=now, tz_name=settings.timezone))}",
    ])
    last_err = repo.get_setting("last_llm_error")
    if last_err:
        raw_ts = repo.get_setting("last_llm_error_at")
        ts = int(raw_ts) if raw_ts and raw_ts.isdigit() else None
        when = format_local(ts, settings.timezone) if ts else "—"
        safe_err = _shorten(sanitize_text(last_err, settings.secrets()), 150)
        lines.append(f"⚠️ آخرین خطای مدل: {esc(when)} — {esc(safe_err)}")
    else:
        lines.append("⚠️ آخرین خطای مدل: ندارد")
    return "\n".join(lines)


def build_help_text() -> str:
    return HELP_TEXT


def build_item_status_text(item: dict[str, Any], settings: Settings) -> str:
    status = str(item.get("status") or "")
    icon = STATUS_ICONS.get(status, "📰")
    label = STATUS_LABELS_FA.get(status, status or "—")
    title = item.get("title_fa") or item.get("title") or "—"
    lines = [
        f"{icon} <b>خبر #{fa_digits(item.get('id', ''))}</b>",
        f"وضعیت: {esc(label)}",
        "",
        f"<b>{esc(title)}</b>",
    ]
    if item.get("source_name"):
        lines.append(f"🏷 منبع: {esc(item['source_name'])}")
    score = _score_text(item.get("score"))
    if score != "—":
        lines.append(f"⭐ امتیاز: {score} از ۱۰")
    if status == Status.PUBLISHED.value and item.get("channel_message_id"):
        lines.append(f"📨 شناسهٔ پیام کانال: {fa_digits(item['channel_message_id'])}")
    if status == Status.FAILED.value and item.get("last_error"):
        safe_err = _shorten(sanitize_text(item["last_error"], settings.secrets()), 180)
        lines.extend(["", f"⚠️ {esc(safe_err)}"])
    return "\n".join(lines)


# ------------------------------------------------------------------
# inline keyboards
# ------------------------------------------------------------------
def dashboard_home_keyboard(repo: Repository) -> InlineKeyboardMarkup:
    counts = repo.counts_by_status()
    pending = counts.get(Status.PENDING_REVIEW.value, 0) + counts.get(Status.EDITING.value, 0)
    pause_label = "▶️ ادامهٔ ربات" if repo.is_paused() else "⏸ توقف ربات"
    return InlineKeyboardMarkup(inline_keyboard=[
        [
            _btn(f"📝 منتظر تأیید ({fa_digits(pending)})", "ui:pending:0"),
            _btn("📊 وضعیت کامل", "ui:status"),
        ],
        [
            _btn("🩺 سلامت سیستم", "ui:doctor"),
            _btn("📈 آمار و خطاها", "ui:diag"),
        ],
        [
            _btn("📚 مدیریت منابع", "ui:src:list:all:0"),
            _btn("🧪 آزمایش خبر", "ui:test"),
        ],
        [
            _btn(pause_label, "ui:toggle_pause"),
            _btn("ℹ️ راهنما", "ui:help"),
        ],
        [
            _btn("🔄 به‌روزرسانی", "ui:refresh"),
        ],
    ])


def dashboard_pending_keyboard(
    page: int, total_pages: int, items: list[dict[str, Any]]
) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    for item in items:
        item_id = int(item["id"])
        editing = item.get("status") == Status.EDITING.value
        label = f"{'✏️ ادامهٔ ویرایش' if editing else '📝 بررسی'} #{fa_digits(item_id)}"
        rows.append([_btn(label, f"ui:item:{item_id}")])
    if total_pages > 1:
        nav: list[InlineKeyboardButton] = []
        if page > 0:
            nav.append(_btn("‹ قبلی", f"ui:pending:{page - 1}"))
        if page < total_pages - 1:
            nav.append(_btn("بعدی ›", f"ui:pending:{page + 1}"))
        if nav:
            rows.append(nav)
    rows.append([
        _btn("🔄 به‌روزرسانی", f"ui:pending:{page}"),
        _btn("🏠 داشبورد", "ui:home"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def dashboard_item_keyboard(item_id: int, version: int) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    for action_row in REVIEW_ACTION_ROWS:
        rows.append([
            _btn(label, f"ui:act:{action}:{item_id}:{version}")
            for label, action in action_row
        ])
    rows.append([
        _btn("⬅️ فهرست منتظر تأیید", "ui:pending:0"),
        _btn("🏠 داشبورد", "ui:home"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def dashboard_editing_keyboard(item_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [_btn("🚫 لغو ویرایش", f"ui:edit_cancel:{item_id}")],
        [
            _btn("⬅️ فهرست منتظر تأیید", "ui:pending:0"),
            _btn("🏠 داشبورد", "ui:home"),
        ],
    ])


def dashboard_item_status_keyboard(
    item_id: int | None = None, version: int | None = None, *, can_retry: bool = False
) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    if can_retry and item_id is not None and version is not None:
        rows.append([_btn("🔁 تلاش دوباره برای انتشار", f"ui:act:retry:{item_id}:{version}")])
    rows.append([
        _btn("⬅️ فهرست منتظر تأیید", "ui:pending:0"),
        _btn("🏠 داشبورد", "ui:home"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def dashboard_nav_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[_btn("🏠 داشبورد", "ui:home")]])


def dashboard_pause_keyboard(repo: Repository) -> InlineKeyboardMarkup:
    if repo.is_paused():
        action = _btn("▶️ ادامهٔ ربات", "ui:toggle_pause")
    else:
        action = _btn("⏸ توقف ربات", "ui:toggle_pause")
    return InlineKeyboardMarkup(inline_keyboard=[
        [action],
        [_btn("🏠 داشبورد", "ui:home")],
    ])


def dashboard_diag_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        _btn("📜 گزارش کامل", "ui:diag_full"),
        _btn("🏠 داشبورد", "ui:home"),
    ]])


def dashboard_diag_full_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[[
        _btn("⬅️ خلاصه", "ui:diag"),
        _btn("🏠 داشبورد", "ui:home"),
    ]])


def dashboard_result_keyboard(
    item_id: int | None = None, version: int | None = None, *, can_retry: bool = False
) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    if can_retry and item_id is not None and version is not None:
        rows.append([_btn("🔁 تلاش دوباره برای انتشار", f"ui:act:retry:{item_id}:{version}")])
    rows.append([
        _btn("📝 منتظر تأیید", "ui:pending:0"),
        _btn("🏠 داشبورد", "ui:home"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


# ------------------------------------------------------------------
# source management views (config.yaml source catalog)
# ------------------------------------------------------------------
SOURCE_FILTERS: tuple[tuple[str, str], ...] = (
    ("all", "همه"),
    ("active", "فعال"),
    ("inactive", "غیرفعال"),
    ("problem", "مشکل‌دار"),
)
SOURCE_FILTER_LABELS_FA: dict[str, str] = dict(SOURCE_FILTERS)
_SOURCE_FIELD_LABELS_FA: dict[str, str] = {"cat": "دسته", "type": "نوع", "trust": "اعتماد", "prio": "اولویت", "interval": "بازه"}


def _method_label(method: Any) -> str:
    value = str(method or "")
    if source_method_supported(value):
        return FETCH_METHOD_LABELS_FA.get(value, value)
    return f"{value} (پیاده‌سازی نشده)"


def _source_category_label(category: Any) -> str:
    value = str(category or "")
    return CATEGORY_LABELS_FA.get(value, value or "—")


def _source_type_label(source_type: Any) -> str:
    value = str(source_type or "")
    return SOURCE_TYPE_LABELS_FA.get(value, value or "—")


def build_sources_text(
    manager: Any, filter_name: str = "all", page: int = 0, search: str = ""
) -> tuple[str, int, int, list[dict[str, Any]], str]:
    filt = filter_name if filter_name in SOURCE_FILTER_LABELS_FA else "all"
    rows = manager.list_sources(status_filter=filt, search=search)
    summary = manager.health_summary()
    try:
        secret_vals = manager.settings.secrets()
    except Exception:  # noqa: BLE001 - rendering must not fail on settings shape
        secret_vals = ()
    total = len(rows)
    total_pages = max(1, (total + SOURCES_PAGE_SIZE - 1) // SOURCES_PAGE_SIZE)
    page = max(0, min(int(page), total_pages - 1))
    chunk = rows[page * SOURCES_PAGE_SIZE : (page + 1) * SOURCES_PAGE_SIZE]
    now = now_ts()
    lines = [
        "📚 <b>مدیریت منابع</b>",
        f"کل: {fa_digits(summary['total'])} · فعال: {fa_digits(summary['active'])} · "
        f"غیرفعال: {fa_digits(summary['inactive'])} · مشکل‌دار: {fa_digits(summary['failing'])}",
        f"فیلتر: {esc(SOURCE_FILTER_LABELS_FA[filt])}",
    ]
    if search:
        lines.append(f"🔎 جست‌وجو: «{esc(_shorten(search, 40))}»")
    if total_pages > 1:
        lines.append(f"صفحهٔ {fa_digits(page + 1)} از {fa_digits(total_pages)}")
    lines.append("")
    if not rows:
        lines.append("منبعی با این فیلتر پیدا نشد.")
    for item in chunk:
        if item.get("failing"):
            icon = "⚠️"
        elif item.get("effectively_enabled"):
            icon = "✅"
        else:
            icon = "⏸"
        enabled_txt = "فعال" if item.get("effectively_enabled") else "غیرفعال"
        lines.append(
            f"{icon} <b>{esc(_shorten(item['name'], 42))}</b> "
            f"· <code>{esc(item['id'])}</code>"
        )
        lines.append(
            f"   {esc(_source_category_label(item.get('category')))} · "
            f"{esc(_source_type_label(item.get('source_type')))} · "
            f"{esc(_method_label(item.get('fetch_method')))} · {enabled_txt}"
        )
        if item.get("failing"):
            err = sanitize_text(item.get("last_error") or "آخرین بررسی ناموفق بود", secret_vals)
            lines.append(f"   ⚠️ {esc(_shorten(err, 60))}")
        elif item.get("effectively_enabled"):
            last_ok = item.get("last_ok_at")
            if last_ok:
                lines.append(
                    f"   🕒 آخرین دریافت موفق: {esc(fa_digits(format_age(int(last_ok), now)))} پیش"
                )
            else:
                lines.append("   🕒 هنوز دریافت موفقی ثبت نشده")
        elif not item.get("supported"):
            reason = sanitize_text(
                item.get("disabled_reason") or "روش دریافت پشتیبانی نمی‌شود", secret_vals
            )
            lines.append(f"   ⛔ {esc(_shorten(reason, 60))}")
        lines.append("")
    return "\n".join(lines).rstrip(), page, total_pages, chunk, filt


def sources_list_keyboard(
    page: int,
    total_pages: int,
    items: list[dict[str, Any]],
    filter_name: str = "all",
) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = []
    for item in items:
        icon = "⚠️" if item.get("failing") else ("✅" if item.get("effectively_enabled") else "⏸")
        rows.append([
            _btn(f"{icon} {_shorten(item['name'], 30)}", f"ui:src:view:{item['id']}")
        ])
    if total_pages > 1:
        nav: list[InlineKeyboardButton] = []
        if page > 0:
            nav.append(_btn("‹ قبلی", f"ui:src:list:{filter_name}:{page - 1}"))
        if page < total_pages - 1:
            nav.append(_btn("بعدی ›", f"ui:src:list:{filter_name}:{page + 1}"))
        if nav:
            rows.append(nav)
    rows.append([
        _btn("➕ افزودن با URL", "ui:src:add"),
        _btn("🔎 جست‌وجو", "ui:src:search"),
    ])
    filter_row: list[InlineKeyboardButton] = []
    for key, label in SOURCE_FILTERS:
        mark = "• " if key == filter_name else ""
        filter_row.append(_btn(f"{mark}{label}", f"ui:src:list:{key}:0"))
        if len(filter_row) == 2:
            rows.append(filter_row)
            filter_row = []
    if filter_row:
        rows.append(filter_row)
    rows.append([
        _btn("🔄 به‌روزرسانی", f"ui:src:list:{filter_name}:{page}"),
        _btn("🏠 داشبورد", "ui:home"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def build_source_detail_text(
    item: Mapping[str, Any],
    header: str = "",
    *,
    timezone: str = "UTC",
    secrets: tuple[str, ...] = (),
) -> str:
    now = now_ts()
    enabled = bool(item.get("effectively_enabled"))
    lines: list[str] = []
    if header:
        lines.extend([esc(sanitize_text(header, secrets)), ""])
    lines.extend([
        f"📚 <b>جزئیات منبع: {esc(_shorten(item['name'], 60))}</b>",
        f"شناسه: <code>{esc(item['id'])}</code>",
        f"وضعیت: {'✅ فعال' if enabled else '⏸ غیرفعال'}",
        f"آدرس: {esc(_shorten(redact_url(str(item.get('url') or '')), 120))}",
        "",
        "<b>مشخصات</b>",
        f"• دسته: {esc(_source_category_label(item.get('category')))} (<code>{esc(item.get('category'))}</code>)",
        f"• نوع: {esc(_source_type_label(item.get('source_type')))} (<code>{esc(item.get('source_type'))}</code>)",
        f"• اعتماد: {fa_digits(item.get('weight', 0))} از ۱ · اولویت تحریریه: {fa_digits(item.get('editorial_priority', 0))} از ۵",
        f"• روش دریافت: {esc(_method_label(item.get('fetch_method')))}",
        f"• بازهٔ به‌روزرسانی: {fa_digits(item.get('interval_minutes', 0)) or 'پیش‌فرض'} دقیقه",
    ])
    if item.get("timeout_seconds"):
        lines.append(f"• مهلت دریافت: {fa_digits(item['timeout_seconds'])} ثانیه")
    if item.get("platform"):
        lines.append(f"• پلتفرم/محصول: {esc(item['platform'])}")
    if item.get("topics"):
        lines.append(f"• موضوعات: {esc('، '.join(item['topics']))}")
    if item.get("include_keywords"):
        lines.append(f"• کلیدواژه‌های لازم: {esc('، '.join(item['include_keywords']))}")
    if item.get("exclude_keywords"):
        lines.append(f"• کلیدواژه‌های ممنوع: {esc('، '.join(item['exclude_keywords']))}")
    if item.get("notes"):
        lines.append(f"• یادداشت: {esc(_shorten(item['notes'], 160))}")
    if not item.get("supported"):
        reason = sanitize_text(
            item.get("disabled_reason") or "روش دریافت این منبع هنوز پیاده‌سازی نشده است",
            secrets,
        )
        lines.append(f"⛔ {esc(reason)}")
    lines.extend(["", "<b>سلامت و تاریخچه</b>"])
    if item.get("last_ok_at"):
        lines.append(
            f"• آخرین دریافت موفق: {esc(format_local(int(item['last_ok_at']), timezone))} "
            f"({esc(fa_digits(format_age(int(item['last_ok_at']), now)))} پیش)"
        )
    else:
        lines.append("• آخرین دریافت موفق: —")
    if item.get("last_entry_count") is not None:
        lines.append(f"• تعداد ورودی آخرین دریافت: {fa_digits(item['last_entry_count'])}")
    if item.get("last_error"):
        when = (
            format_local(int(item['last_error_at']), timezone)
            if item.get("last_error_at") else "—"
        )
        safe_err = _shorten(sanitize_text(item["last_error"], secrets), 140)
        lines.append(f"• آخرین خطا: {esc(when)} — {esc(safe_err)}")
        lines.append(f"• خطاهای پیاپی: {fa_digits(item.get('consecutive_failures', 0))}")
    else:
        lines.append("• آخرین خطا: ندارد")
    return "\n".join(lines)


def source_detail_keyboard(item: Mapping[str, Any]) -> InlineKeyboardMarkup:
    sid = item["id"]
    rows: list[list[InlineKeyboardButton]] = []
    if item.get("effectively_enabled"):
        rows.append([_btn("⏸ غیرفعال‌سازی", f"ui:src:disable:{sid}")])
    elif item.get("supported"):
        rows.append([_btn("▶️ تست و فعال‌سازی", f"ui:src:enable:{sid}")])
    rows.append([
        _btn(f"دسته: {_source_category_label(item.get('category'))}", f"ui:src:ef:{sid}:cat"),
        _btn(f"نوع: {_source_type_label(item.get('source_type'))}", f"ui:src:ef:{sid}:type"),
    ])
    rows.append([
        _btn(f"اعتماد: {fa_digits(item.get('weight', 0))}", f"ui:src:ef:{sid}:trust"),
        _btn(f"اولویت: {fa_digits(item.get('editorial_priority', 0))}", f"ui:src:ef:{sid}:prio"),
    ])
    rows.append([_btn("🧪 تست دریافت", f"ui:src:test:{sid}")])
    rows.append([_btn("🗑 حذف منبع", f"ui:src:del:{sid}")])
    rows.append([
        _btn("⬅️ فهرست منابع", "ui:src:list:all:0"),
        _btn("🏠 داشبورد", "ui:home"),
    ])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def source_delete_keyboard(source_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [_btn("🗑 بله، حذف کن", f"ui:src:delok:{source_id}")],
        [_btn("⬅️ انصراف", f"ui:src:view:{source_id}")],
    ])


def source_prompt_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [_btn("⬅️ بازگشت به فهرست منابع", "ui:src:list:all:0")],
        [_btn("🏠 داشبورد", "ui:home")],
    ])


def build_source_preview_text(
    preview: Mapping[str, Any],
    *,
    timezone: str = "UTC",
    secrets: tuple[str, ...] = (),
) -> str:
    proposal = preview.get("proposal") or {}
    probe = preview.get("probe") or {}
    can_enable = bool(preview.get("can_enable"))
    raw_url = str(proposal.get('url') or probe.get('url') or '')
    final_url = str(probe.get('final_url') or '')
    lines = [
        "👀 <b>پیش‌نمایش منبع جدید</b>",
        "هنوز چیزی ذخیره یا فعال نشده است؛ ابتدا مشخصات را بررسی/ویرایش و سپس تأیید کنید.",
        "",
        f"آدرس: {esc(_shorten(redact_url(raw_url), 120))}",
        f"آدرس نهایی: {esc(_shorten(redact_url(final_url) if final_url else '—', 120))}",
        f"وضعیت HTTP: {fa_digits(probe.get('status_code') or '—')} · "
        f"حجم پاسخ: {fa_digits(probe.get('bytes_len') or 0)} بایت",
    ]
    if probe.get("feed_title"):
        lines.append(f"عنوان فید/صفحه: {esc(_shorten(probe['feed_title'], 80))}")
    if probe.get("description"):
        lines.append(f"توضیح: {esc(_shorten(probe['description'], 140))}")
    lines.extend([
        f"نتیجهٔ تشخیص: {esc(_method_label(probe.get('fetch_method')))} · "
        f"{fa_digits(probe.get('items_count') or 0)} آیتم شناسایی شد",
    ])
    samples = probe.get("sample_items") or []
    if samples:
        lines.append("")
        lines.append("<b>چند نمونهٔ خبری</b>")
        for sample in samples[:3]:
            title = _shorten(sample.get("title") or "بدون عنوان", 70)
            lines.append(f"• {esc(title)}")
    if probe.get("latest_at"):
        lines.append(
            f"تازه‌ترین خبر: {esc(format_local(int(probe['latest_at']), timezone))}"
        )
    lines.extend([
        "",
        "<b>مشخصات پیشنهادی (قابل ویرایش)</b>",
        f"• شناسه: <code>{esc(proposal.get('id') or '—')}</code>",
        f"• نام: {esc(proposal.get('name') or '—')}",
        f"• دسته: {esc(_source_category_label(proposal.get('category')))}",
        f"• نوع: {esc(_source_type_label(proposal.get('source_type')))}",
        f"• اعتماد: {fa_digits(proposal.get('weight', 0))} از ۱",
        f"• اولویت تحریریه: {fa_digits(proposal.get('editorial_priority', 0))} از ۵",
        f"• بازهٔ به‌روزرسانی: {fa_digits(proposal.get('interval_minutes', 0)) or 'پیش‌فرض'} دقیقه",
        f"• روش دریافت: {esc(_method_label(proposal.get('fetch_method')))}",
    ])
    if proposal.get("options"):
        lines.append(f"• گزینه‌های آداپتور: <code>{esc(_shorten(json.dumps(proposal['options'], ensure_ascii=False), 120))}</code>")
    if proposal.get("notes"):
        lines.append(f"• یادداشت: {esc(_shorten(proposal['notes'], 140))}")
    lines.append("")
    if preview.get("test_error"):
        safe_msg = _shorten(sanitize_text(preview["test_error"], secrets), 160)
        lines.append(f"⚠️ آخرین تلاش برای تست دریافت ناموفق بود: {esc(safe_msg)}")
        lines.append("می‌توانید دوباره «تأیید و فعال‌سازی» را بزنید یا منبع را غیرفعال ذخیره کنید.")
    elif can_enable:
        lines.append("✅ تست دریافت موفق بود. با «تأیید و فعال‌سازی» ابتدا دوباره تست می‌شود و فقط در صورت موفقیت فعال خواهد شد.")
    else:
        reason = sanitize_text(
            preview.get("error") or probe.get("error") or "روش دریافت پشتیبانی نمی‌شود",
            secrets,
        )
        lines.append(f"⚠️ فعال‌سازی ممکن نیست: {esc(_shorten(reason, 160))}")
        if preview.get("can_save"):
            lines.append("می‌توانید آن را غیرفعال ذخیره کنید تا بعداً آداپتور/تنظیماتش را کامل کنید.")
    return "\n".join(lines)


def source_preview_keyboard(
    proposal: Mapping[str, Any], token: str, *, can_save: bool, can_enable: bool
) -> InlineKeyboardMarkup:
    rows: list[list[InlineKeyboardButton]] = [
        [
            _btn(f"دسته: {_source_category_label(proposal.get('category'))}", f"ui:src:pf:{token}:cat"),
            _btn(f"نوع: {_source_type_label(proposal.get('source_type'))}", f"ui:src:pf:{token}:type"),
        ],
        [
            _btn(f"اعتماد: {fa_digits(proposal.get('weight', 0))}", f"ui:src:pf:{token}:trust"),
            _btn(f"اولویت: {fa_digits(proposal.get('editorial_priority', 0))}", f"ui:src:pf:{token}:prio"),
        ],
        [
            _btn(
                f"بازه: {fa_digits(proposal.get('interval_minutes', 0)) or 'پیش‌فرض'}د",
                f"ui:src:pf:{token}:interval",
            ),
        ],
    ]
    if can_save:
        rows.append([_btn("💾 ذخیره به‌صورت غیرفعال", f"ui:src:psave:{token}")])
    if can_enable:
        rows.append([_btn("✅ تأیید و فعال‌سازی", f"ui:src:penable:{token}")])
    rows.append([_btn("✖️ لغو", f"ui:src:pcancel:{token}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def parse_ui_callback(data: str | None) -> tuple[Any, ...] | None:
    if not data:
        return None
    parts = data.split(":")
    if len(parts) < 2 or parts[0] != "ui":
        return None
    kind = parts[1]
    simple = {
        "home", "refresh", "status", "diag", "diag_full", "doctor",
        "test", "help", "toggle_pause",
    }
    if kind in simple:
        return (kind,) if len(parts) == 2 else None
    if kind == "src":
        if len(parts) < 3:
            return None
        sub = parts[2]
        if sub in ("search", "add") and len(parts) == 3:
            return (f"src_{sub}",)
        if sub == "list" and len(parts) == 5 and parts[3] in SOURCE_FILTER_LABELS_FA:
            try:
                page = max(0, int(parts[4]))
            except ValueError:
                return None
            return ("src_list", parts[3], page)
        if sub in ("view", "test", "enable", "disable", "del", "delok") and len(parts) == 4:
            if _SOURCE_ID_RE.match(parts[3]):
                return (f"src_{sub}", parts[3])
            return None
        if sub == "ef" and len(parts) == 5 and parts[4] in _SOURCE_FIELD_LABELS_FA:
            if _SOURCE_ID_RE.match(parts[3]):
                return ("src_ef", parts[3], parts[4])
            return None
        if sub in ("psave", "penable", "pcancel") and len(parts) == 4:
            if _SOURCE_TOKEN_RE.match(parts[3]):
                return (f"src_{sub}", parts[3])
            return None
        if sub == "pf" and len(parts) == 5 and parts[4] in _SOURCE_FIELD_LABELS_FA:
            if _SOURCE_TOKEN_RE.match(parts[3]):
                return ("src_pf", parts[3], parts[4])
        return None
    try:
        if kind == "pending":
            if len(parts) == 2:
                return ("pending", 0)
            if len(parts) == 3:
                return ("pending", max(0, int(parts[2])))
        elif kind == "item":
            if len(parts) == 3:
                item_id = int(parts[2])
                if item_id > 0:
                    return ("item", item_id)
        elif kind == "edit_cancel":
            if len(parts) == 3:
                item_id = int(parts[2])
                if item_id > 0:
                    return ("edit_cancel", item_id)
        elif kind == "act":
            if len(parts) == 5 and parts[2] in {
                "approve", "reject", "edit", "rewrite", "cancel", "retry",
            }:
                item_id, version = int(parts[3]), int(parts[4])
                if item_id > 0 and version > 0:
                    return ("act", parts[2], item_id, version)
    except ValueError:
        return None
    return None
