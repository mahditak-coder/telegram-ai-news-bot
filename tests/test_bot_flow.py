"""End-to-end-ish tests of the admin bot handlers using a fake Telegram session.

No network is used: a FakeSession records every Bot API method call, and the
updates are fed through a real aiogram Dispatcher + the production router.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.client.session.base import BaseSession
from aiogram.methods import (
    AnswerCallbackQuery,
    EditMessageText,
    GetMe,
    SendMessage,
)
from aiogram.types import CallbackQuery, Chat, Message, Update, User

from app.bot import BotContext, build_router
from app.config import SourceConfig
from app.pipeline import Processor
from app.publisher import Publisher
from app.repository import Status, seen_keys
from app.review import send_review_card
from app.sources import FeedItem
from app.timeutil import now_ts, start_of_day_ts
from conftest import insert_item
from test_pipeline import FakeLLM

ADMIN_ID = 123456
CHAT = Chat(id=ADMIN_ID, type="private")
ADMIN = User(id=ADMIN_ID, is_bot=False, first_name="Admin")
STRANGER = User(id=999999, is_bot=False, first_name="Stranger")


class FakeSession(BaseSession):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[Any] = []
        self._next_id = 5000

    async def close(self) -> None:  # pragma: no cover - nothing to close
        return None

    async def stream_content(self, *args: Any, **kwargs: Any):  # pragma: no cover
        yield b""

    def _message(self, chat_id: int, message_id: int, text: str | None) -> Message:
        return Message(message_id=message_id, date=datetime.now(timezone.utc),
                       chat=Chat(id=int(chat_id), type="private"), text=text)

    async def make_request(self, bot: Bot, method: Any, timeout: int | None = None) -> Any:
        self.calls.append(method)
        if isinstance(method, GetMe):
            return User(id=bot.id, is_bot=True, first_name="TestBot", username="test_bot")
        if isinstance(method, SendMessage):
            self._next_id += 1
            return self._message(int(method.chat_id), self._next_id, method.text)
        if isinstance(method, EditMessageText):
            return self._message(int(method.chat_id), int(method.message_id or 1), method.text)
        if isinstance(method, AnswerCallbackQuery):
            return True
        return True

    def calls_of(self, kind: type) -> list[Any]:
        return [c for c in self.calls if isinstance(c, kind)]


class Sender:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str]] = []

    async def __call__(self, item, delivery) -> int:
        self.calls.append((int(item["id"]), delivery.mode))
        return 7000 + len(self.calls)


def callback_update(update_id: int, data: str, user: User = ADMIN, message_id: int = 500) -> Update:
    card = Message(message_id=message_id, date=datetime.now(timezone.utc), chat=CHAT, text="card")
    cb = CallbackQuery(id=f"cb{update_id}", from_user=user, chat_instance="ci", message=card, data=data)
    return Update(update_id=update_id, callback_query=cb)


def text_update(update_id: int, text: str, user: User = ADMIN, message_id: int = 900) -> Update:
    msg = Message(message_id=message_id, date=datetime.now(timezone.utc), chat=CHAT, from_user=user, text=text)
    return Update(update_id=update_id, message=msg)


def make_review_item(repo, n: int) -> int:
    now = now_ts()
    item_id = insert_item(
        repo,
        url=f"https://example.com/review-{n}",
        title=f"OpenAI launches product number {n} for developers",
        published_at=now - 300,
        fetched_at=now,
    )
    assert repo.set_score(item_id, 8.0, False, min_score=4.0) == Status.SCORED.value
    assert repo.transition(item_id, Status.REWRITTEN.value)
    assert repo.save_rewrite(item_id, f"عنوان خبر {n}", f"متن خبر شمارهٔ {n} برای آزمایش", origin="rewrite") == 1
    # Simulate the review card that was already sent to the admin (message_id 500 is used by callback_update).
    repo.mark_review_sent(item_id, ADMIN_ID, 500, now=now)
    return item_id


def _add_status(repo, status: str, n: int) -> int:
    item_id = insert_item(
        repo,
        url=f"https://example.com/status-{status}-{n}",
        title=f"Status {status} story {n}",
        published_at=now_ts() - 100,
        fetched_at=now_ts(),
    )
    repo.db.execute("UPDATE items SET status = ? WHERE id = ?", (status, item_id))
    return item_id


def test_queue_breakdown_partitions_queue_count(repo):
    for status, count in (
        (Status.FRESH.value, 2),
        (Status.SCORED.value, 1),
        (Status.REWRITTEN.value, 1),
        (Status.PENDING_REVIEW.value, 1),
        (Status.EDITING.value, 1),
        (Status.APPROVED.value, 1),
        (Status.PUBLISHING.value, 1),
        (Status.STALE.value, 2),
        (Status.PUBLISHED.value, 2),
        (Status.REJECTED.value, 1),
        (Status.FAILED.value, 1),
    ):
        for n in range(count):
            _add_status(repo, status, n)

    breakdown = repo.queue_breakdown()
    assert breakdown == {
        "processing": 4,
        "review": 2,
        "publishing": 2,
        "stale": 2,
    }
    assert sum(breakdown.values()) == repo.queue_count() == 10


def test_dashboard_and_status_show_separate_queue_stages_without_quota_wording(repo, settings):
    from app.ui import build_dashboard_text, build_status_text

    for status, count in (
        (Status.FRESH.value, 2), (Status.SCORED.value, 1), (Status.REWRITTEN.value, 1),
        (Status.PENDING_REVIEW.value, 1), (Status.EDITING.value, 1),
        (Status.APPROVED.value, 1), (Status.PUBLISHING.value, 1), (Status.STALE.value, 2),
    ):
        for n in range(count):
            _add_status(repo, status, n)

    dashboard = build_dashboard_text(settings, repo)
    assert "📥 صف پردازش: ۴" in dashboard
    assert "📝 منتظر تأیید: ۱  ·  ✏️ در حال ویرایش: ۱" in dashboard
    assert "📤 در نوبت انتشار: ۲  ·  ⏳ کهنه: ۲" in dashboard
    assert "📥 صف:" not in dashboard
    assert "بدون سقف روزانه" in dashboard and "سهمیه" not in dashboard

    status = build_status_text(settings, repo)
    assert "صف پردازش: ۴" in status and "بازنویسی‌شده ۱" in status
    assert "منتظر تأیید: ۱" in status and "در حال ویرایش: ۱" in status
    assert "در نوبت انتشار: ۲" in status and "تأییدشده ۱" in status and "در حال انتشار ۱" in status
    assert "کهنه: ۲" in status
    assert "سهمیه" not in status
    assert "بدون سقف روزانه" in status
    assert "سقف انتشار روزانه" not in status


def test_published_today_uses_local_day_and_channel_publish_timestamp(repo, settings):
    from app.ui import _published_today

    now = 1_800_000_000
    day_start = start_of_day_ts(now, settings.timezone)
    for offset, expected in (
        (day_start - 1, False),
        (day_start, True),
        (day_start + 1, True),
        (day_start + 86400 - 1, True),
        (day_start + 86400, False),
    ):
        item_id = insert_item(
            repo,
            url=f"https://example.com/pub-{offset}",
            title=f"Published at {offset}",
            published_at=day_start,
            fetched_at=day_start,
        )
        repo.db.execute(
            "UPDATE items SET status = 'published', channel_published_at = ? WHERE id = ?",
            (offset, item_id),
        )
    # Non-published rows and published rows without a publish timestamp are excluded.
    pending_id = _add_status(repo, Status.PENDING_REVIEW.value, 50)
    repo.db.execute("UPDATE items SET channel_published_at = ? WHERE id = ?", (day_start + 10, pending_id))
    unpublished_id = insert_item(
        repo, url="https://example.com/pub-unpublished",
        title="Published without timestamp", published_at=day_start, fetched_at=day_start,
    )
    repo.db.execute("UPDATE items SET status = 'published' WHERE id = ?", (unpublished_id,))

    assert repo.count_published_today(day_start, day_start + 86400) == 3
    assert _published_today(settings, repo, now) == 3


@pytest.fixture
def harness(repo, settings):
    s = dataclasses.replace(settings, admin_user_id=ADMIN_ID, channel_id="@testchannel", card_delay_seconds=0.0)
    session = FakeSession()
    bot = Bot(token="123456:TEST-SECRET-TOKEN", session=session, default=DefaultBotProperties(parse_mode=None))
    sender = Sender()
    publisher = Publisher(repo, s, send_post=sender)
    llm = FakeLLM(default_score=(8.0, False))
    ctx = BotContext(settings=s, repo=repo, llm=llm, publisher=publisher)
    dp = Dispatcher()
    dp.include_router(build_router(ctx, bot))
    return {"repo": repo, "settings": s, "session": session, "bot": bot, "sender": sender, "dp": dp,
            "llm": llm, "publisher": publisher, "card": None, "ctx": ctx}


class FakeCollector:
    def __init__(self, candidates: list[tuple[SourceConfig, FeedItem, int]]) -> None:
        self.candidates = candidates

    async def fetch_latest_for_test(self, limit: int = 30):
        return list(self.candidates[:limit])


@pytest.mark.asyncio
async def test_approve_publishes_once_and_second_click_is_refused(harness):
    repo, dp, bot, session, sender = (harness[k] for k in ("repo", "dp", "bot", "session", "sender"))
    item_id = make_review_item(repo, 1)

    await dp.feed_update(bot, callback_update(1, f"rv:approve:{item_id}:1"))
    assert repo.get_item(item_id)["status"] == Status.PUBLISHED.value
    assert sender.calls == [(item_id, "text")]
    assert repo.get_publish_log(item_id)["state"] == "sent"
    edits = session.calls_of(EditMessageText)
    assert edits and "✅ منتشر شد در کانال" in (edits[-1].text or "")
    assert edits[-1].reply_markup is None
    answers = session.calls_of(AnswerCallbackQuery)
    assert "در حال انتشار" in (answers[-1].text or "")

    # Double click on the same (old) card: refused with an alert, nothing is sent again.
    await dp.feed_update(bot, callback_update(2, f"rv:approve:{item_id}:1"))
    assert sender.calls == [(item_id, "text")]
    answers = session.calls_of(AnswerCallbackQuery)
    assert answers[-1].show_alert is True
    assert "قبلاً منتشر شده" in (answers[-1].text or "")
    # The successful header must not be overwritten by the losing click.
    assert "✅ منتشر شد در کانال" in (session.calls_of(EditMessageText)[-1].text or "")


@pytest.mark.asyncio
async def test_edit_then_rewrite_then_approve_new_version(harness):
    repo, dp, bot, session, sender, llm = (harness[k] for k in ("repo", "dp", "bot", "session", "sender", "llm"))
    item_id = make_review_item(repo, 2)

    # 1) Enter edit mode.
    await dp.feed_update(bot, callback_update(10, f"rv:edit:{item_id}:1"))
    assert repo.get_item(item_id)["status"] == Status.EDITING.value
    assert any("در حال ویرایش" in (c.text or "") for c in session.calls_of(EditMessageText))

    # 2) Admin sends the new text -> version 2, back to pending_review, card updated with version 2 buttons.
    new_text = "متن ویرایش‌شدهٔ کامل خبر توسط ناظر که باید منتشر شود."
    await dp.feed_update(bot, text_update(11, new_text, message_id=901))
    item = repo.get_item(item_id)
    assert item["status"] == Status.PENDING_REVIEW.value
    assert item["version"] == 2 and item["body_fa"] == new_text
    last_edit = session.calls_of(EditMessageText)[-1]
    markup = last_edit.reply_markup
    callbacks = [b.callback_data for row in markup.inline_keyboard for b in row]
    assert f"rv:approve:{item_id}:2" in callbacks
    confirmations = [c for c in session.calls_of(SendMessage) if "ویرایش شد" in (c.text or "")]
    assert confirmations

    # 3) Rewrite again: version 3 with the LLM's new text, buttons point to version 3.
    await dp.feed_update(bot, callback_update(12, f"rv:rewrite:{item_id}:2"))
    item = repo.get_item(item_id)
    assert item["version"] == 3 and item["status"] == Status.PENDING_REVIEW.value
    assert item["title_fa"] == "عنوان آزمایشی خبر"
    markup = session.calls_of(EditMessageText)[-1].reply_markup
    callbacks = [b.callback_data for row in markup.inline_keyboard for b in row]
    assert f"rv:approve:{item_id}:3" in callbacks
    versions = repo.db.query_all("SELECT version, origin FROM item_versions WHERE item_id=? ORDER BY version", (item_id,))
    assert [(r["version"], r["origin"]) for r in versions] == [(1, "rewrite"), (2, "admin_edit"), (3, "rewrite_again")]

    # 4) The old version-2 approve button is stale and must be refused.
    await dp.feed_update(bot, callback_update(13, f"rv:approve:{item_id}:2"))
    assert repo.get_item(item_id)["status"] == Status.PENDING_REVIEW.value
    assert sender.calls == []
    assert "قدیمی" in (session.calls_of(AnswerCallbackQuery)[-1].text or "")

    # 5) Approving the current version (3) publishes the rewritten text once.
    await dp.feed_update(bot, callback_update(14, f"rv:approve:{item_id}:3"))
    assert repo.get_item(item_id)["status"] == Status.PUBLISHED.value
    assert sender.calls == [(item_id, "text")]


@pytest.mark.asyncio
async def test_reject_records_cooldown_and_cancel_edit_restores_card(harness):
    repo, dp, bot, session, settings = (harness[k] for k in ("repo", "dp", "bot", "session", "settings"))
    item_id = make_review_item(repo, 3)

    # Start editing then cancel it: card goes back to pending_review, text unchanged.
    await dp.feed_update(bot, callback_update(20, f"rv:edit:{item_id}:1"))
    assert repo.get_item(item_id)["status"] == Status.EDITING.value
    await dp.feed_update(bot, text_update(21, "/cancel_edit", message_id=902))
    item = repo.get_item(item_id)
    assert item["status"] == Status.PENDING_REVIEW.value and item["version"] == 1
    markup = session.calls_of(EditMessageText)[-1].reply_markup
    assert f"rv:approve:{item_id}:1" in [b.callback_data for row in markup.inline_keyboard for b in row]

    # Reject: status rejected, keyboard removed, URL+title keys put in seen for 7 days.
    now = now_ts()
    await dp.feed_update(bot, callback_update(22, f"rv:reject:{item_id}:1"))
    item = repo.get_item(item_id)
    assert item["status"] == Status.REJECTED.value
    assert session.calls_of(EditMessageText)[-1].reply_markup is None
    keys = seen_keys(item["canonical_url"], item["title_norm"])
    assert repo.is_seen(keys, now + 86400)
    assert not repo.is_seen(keys, now + 8 * 86400)
    # Further approve clicks on a rejected item do nothing.
    await dp.feed_update(bot, callback_update(23, f"rv:approve:{item_id}:1"))
    assert repo.get_item(item_id)["status"] == Status.REJECTED.value


@pytest.mark.asyncio
async def test_non_admin_is_ignored_for_messages_and_callbacks(harness):
    repo, dp, bot, session, sender, card = (harness[k] for k in ("repo", "dp", "bot", "session", "sender", "card"))
    item_id = make_review_item(repo, 4)
    before = len(session.calls)
    await dp.feed_update(bot, callback_update(30, f"rv:approve:{item_id}:1", user=STRANGER))
    await dp.feed_update(bot, text_update(31, "/pause", user=STRANGER, message_id=903))
    await dp.feed_update(bot, text_update(32, "متن جعلی", user=STRANGER, message_id=904))
    assert len(session.calls) == before  # no API call, no answer
    assert sender.calls == []
    assert repo.get_item(item_id)["status"] == Status.PENDING_REVIEW.value
    assert repo.is_paused() is False


@pytest.mark.asyncio
async def test_commands_pause_resume_status_start(harness):
    repo, dp, bot, session = (harness[k] for k in ("repo", "dp", "bot", "session"))

    await dp.feed_update(bot, text_update(40, "/pause", message_id=910))
    assert repo.is_paused() is True
    await dp.feed_update(bot, text_update(40, "/pause", message_id=910))
    assert "همین حالا متوقف" in (session.calls_of(SendMessage)[-1].text or "")
    await dp.feed_update(bot, text_update(41, "/resume", message_id=911))
    assert repo.is_paused() is False
    await dp.feed_update(bot, text_update(41, "/resume", message_id=911))
    assert "همین حالا فعال" in (session.calls_of(SendMessage)[-1].text or "")
    await dp.feed_update(bot, text_update(42, "/start", message_id=912))
    start_msg = session.calls_of(SendMessage)[-1]
    start_text = start_msg.text or ""
    assert "داشبورد مدیریت" in start_text and "▶️ <b>فعال</b>" in start_text
    assert "منتظر تأیید" in start_text and "بدون سقف روزانه" in start_text
    assert "سهمیه" not in start_text
    start_callbacks = [
        b.callback_data for row in start_msg.reply_markup.inline_keyboard for b in row
    ]
    for data in ("ui:pending:0", "ui:status", "ui:doctor", "ui:diag", "ui:test",
                 "ui:src:list:all:0", "ui:toggle_pause", "ui:help", "ui:refresh"):
        assert data in start_callbacks
    await dp.feed_update(bot, text_update(42, "/menu", message_id=912))
    assert "داشبورد مدیریت" in (session.calls_of(SendMessage)[-1].text or "")
    await dp.feed_update(bot, text_update(42, "/help", message_id=912))
    help_text = session.calls_of(SendMessage)[-1].text or ""
    assert "دستورات سریع" in help_text and "/help" in help_text and "/test" in help_text
    await dp.feed_update(bot, text_update(43, "/status", message_id=913))
    status_text = session.calls_of(SendMessage)[-1].text or ""
    assert "داشبورد مدیریت" in status_text and "▶️ <b>فعال</b>" in status_text
    assert "بدون سقف روزانه" in status_text and "سهمیه" not in status_text
    assert "منتظر تأیید" in status_text
    # Plain text while nothing is being edited is ignored silently.
    before = len(session.calls)
    await dp.feed_update(bot, text_update(44, "سلام", message_id=914))
    assert len(session.calls) == before


@pytest.mark.asyncio
async def test_test_command_ignores_first_run_and_sends_card_and_approve_publishes(harness):
    repo, dp, bot, session, sender, settings, llm, ctx = (
        harness[k] for k in ("repo", "dp", "bot", "session", "sender", "settings", "llm", "ctx")
    )
    now = now_ts()
    repo.set_setting("installed_at", str(now))
    # Many items already waiting for review today must not block /test (no daily cap).
    for i in range(20):
        make_review_item(repo, 100 + i)
    day_start = start_of_day_ts(now, settings.timezone)
    assert repo.count_published_today(day_start, day_start + 86400) == 0

    src = SourceConfig(id="src1", name="Source One", url="https://s1.test/feed", weight=0.9)
    old_published = now - 30 * 86400  # older than installed_at: normal collector would skip it
    feed_item = FeedItem(
        title="OpenAI launches an experimental model for developers",
        url="https://s1.test/test-story",
        canonical_url="https://s1.test/test-story",
        title_norm="openai launches an experimental model for developers",
        summary="OpenAI announced an experimental model today.",
        published_at=old_published,
        image_url=None,
        language="en",
    )
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(404)))

    async def notify(item_id: int) -> bool:
        return (await send_review_card(bot, repo, settings, item_id)) is not None

    ctx.collector = FakeCollector([(src, feed_item, old_published)])
    ctx.processor = Processor(repo, settings, llm, mock_http, notify_review=notify)
    ctx.http = mock_http
    try:
        await dp.feed_update(bot, text_update(50, "/test", message_id=950))
    finally:
        await mock_http.aclose()

    item = repo.get_item_by_url("https://s1.test/test-story")
    assert item is not None
    assert item["status"] == Status.PENDING_REVIEW.value
    assert item["score"] >= settings.min_score and item["title_fa"]
    assert item["review_message_id"]
    cards = [m for m in session.calls_of(SendMessage) if "پیش‌نویس خبر" in (m.text or "")]
    assert cards, "a real review card must be sent by /test"
    card = cards[-1]
    assert "<b>" in (card.text or "") and "HTML" in str(card.parse_mode)
    assert "Source One" in (card.text or "")
    # Approve the card created by /test -> published to channel once.
    await dp.feed_update(bot, callback_update(51, f"rv:approve:{item['id']}:1"))
    assert repo.get_item(item["id"])["status"] == Status.PUBLISHED.value
    assert sender.calls == [(item["id"], "text")]


@pytest.mark.asyncio
async def test_test_command_rearms_latest_rejected_item_and_skips_published(harness):
    repo, dp, bot, session, settings, llm, ctx = (
        harness[k] for k in ("repo", "dp", "bot", "session", "settings", "llm", "ctx")
    )
    now = now_ts()
    repo.set_setting("installed_at", str(now))
    published_id = insert_item(repo, url="https://s2.test/already-published", title="Published AI story",
                               source_id="src2", source_name="Source Two",
                               published_at=now - 100, fetched_at=now)
    repo.update_fields(published_id, {"status": Status.PUBLISHED.value}, now=now)
    rejected_id = insert_item(repo, url="https://s2.test/was-rejected", title="OpenAI model story",
                              source_id="src2", source_name="Source Two",
                              published_at=now - 200, fetched_at=now)
    repo.set_score(rejected_id, 2.0, False, min_score=4.0, now=now)
    assert repo.get_item(rejected_id)["status"] == Status.REJECTED.value

    src = SourceConfig(id="src2", name="Source Two", url="https://s2.test/feed", weight=0.9)
    newest = FeedItem(
        title="Published AI story", url="https://s2.test/already-published",
        canonical_url="https://s2.test/already-published", title_norm="published ai story",
        summary="Already sent to the channel.", published_at=now - 100, image_url=None, language="en",
    )
    older = FeedItem(
        title="OpenAI model story", url="https://s2.test/was-rejected",
        canonical_url="https://s2.test/was-rejected", title_norm="openai model story",
        summary="Was rejected earlier but /test must still produce a real card.",
        published_at=now - 200, image_url=None, language="en",
    )
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(404)))

    async def notify(item_id: int) -> bool:
        return (await send_review_card(bot, repo, settings, item_id)) is not None

    ctx.collector = FakeCollector([(src, newest, now - 100), (src, older, now - 200)])
    ctx.processor = Processor(repo, settings, llm, mock_http, notify_review=notify)
    ctx.http = mock_http
    try:
        await dp.feed_update(bot, text_update(55, "/test", message_id=955))
    finally:
        await mock_http.aclose()

    assert repo.get_item(published_id)["status"] == Status.PUBLISHED.value
    item = repo.get_item(rejected_id)
    assert item["status"] == Status.PENDING_REVIEW.value
    assert item["title_fa"] and item["review_message_id"]
    cards = [m for m in session.calls_of(SendMessage) if "پیش‌نویس خبر" in (m.text or "")]
    assert len(cards) == 1 and "Source Two" in (cards[0].text or "")


@pytest.mark.asyncio
async def test_diag_command_shows_counts_reasons_escaped_error_and_times(harness):
    repo, dp, bot, session, settings = (harness[k] for k in ("repo", "dp", "bot", "session", "settings"))
    now = now_ts()
    low_id = insert_item(repo, url="https://example.com/diag-low", title="AI low score story",
                         published_at=now - 300, fetched_at=now)
    repo.set_score(low_id, 2.0, False, min_score=4.0, now=now)
    admin_rej = insert_item(repo, url="https://example.com/diag-admin", title="AI admin rejected story",
                            published_at=now - 300, fetched_at=now)
    repo.reject_item(admin_rej, 1, "rejected_by_admin", cooldown_until=now + 86400, now=now)
    insert_item(repo, url="https://example.com/diag-fresh", title="AI fresh story",
                published_at=now - 200, fetched_at=now)
    repo.set_setting("last_collection_at", str(now - 120))
    repo.set_setting("last_processing_at", str(now - 60))
    repo.record_llm_error("scoring", "<script>alert(1)</script> HTTP 429", now=now)

    await dp.feed_update(bot, text_update(60, "/diag", message_id=960))
    msg = session.calls_of(SendMessage)[-1]
    text = msg.text or ""
    assert "گزارش تشخیصی" in text
    assert "تازه (fresh): 1" in text and "ردشده (rejected): 2" in text
    assert "امتیاز پایین" in text and "low_score" in text
    assert "رد توسط ناظر" in text and "rejected_by_admin" in text
    assert "&lt;script&gt;" in text and "<script>" not in text
    assert "آخرین خطای مدل" in text and "HTTP 429" in text
    assert "آخرین جمع‌آوری" in text and "آخرین پردازش" in text
    assert "درخواست‌های مدل امروز" in text
    assert "HTML" in str(msg.parse_mode)


@pytest.mark.asyncio
async def test_non_admin_cannot_run_test_or_diag(harness):
    repo, dp, bot, session = (harness[k] for k in ("repo", "dp", "bot", "session"))
    before = len(session.calls)
    await dp.feed_update(bot, text_update(70, "/test", user=STRANGER, message_id=970))
    await dp.feed_update(bot, text_update(71, "/diag", user=STRANGER, message_id=971))
    assert len(session.calls) == before


def _callbacks(markup) -> list[str]:
    return [b.callback_data for row in markup.inline_keyboard for b in row]


@pytest.mark.asyncio
async def test_dashboard_navigation_pending_and_approve(harness):
    repo, dp, bot, session, sender = (harness[k] for k in ("repo", "dp", "bot", "session", "sender"))
    item_id = make_review_item(repo, 50)

    await dp.feed_update(bot, text_update(100, "/start", message_id=1000))
    dash = session.calls_of(SendMessage)[-1]
    assert "داشبورد مدیریت" in (dash.text or "")
    assert "ui:pending:0" in _callbacks(dash.reply_markup)

    await dp.feed_update(bot, callback_update(101, "ui:pending:0", message_id=5001))
    pending_edit = session.calls_of(EditMessageText)[-1]
    assert "منتظر تأیید" in (pending_edit.text or "")
    assert f"ui:item:{item_id}" in _callbacks(pending_edit.reply_markup)

    await dp.feed_update(bot, callback_update(102, f"ui:item:{item_id}", message_id=5001))
    detail_edit = session.calls_of(EditMessageText)[-1]
    assert "عنوان خبر 50" in (detail_edit.text or "")
    detail_callbacks = _callbacks(detail_edit.reply_markup)
    assert f"ui:act:approve:{item_id}:1" in detail_callbacks
    assert f"ui:act:edit:{item_id}:1" in detail_callbacks
    assert "ui:home" in detail_callbacks

    await dp.feed_update(bot, callback_update(103, f"ui:act:approve:{item_id}:1", message_id=5001))
    assert repo.get_item(item_id)["status"] == Status.PUBLISHED.value
    assert sender.calls == [(item_id, "text")]
    result_edit = session.calls_of(EditMessageText)[-1]
    assert "منتشر شد در کانال" in (result_edit.text or "")
    result_callbacks = _callbacks(result_edit.reply_markup)
    assert "ui:pending:0" in result_callbacks and "ui:home" in result_callbacks
    # The original review card is also finalized (no stale buttons left behind).
    card_edits = [e for e in session.calls_of(EditMessageText) if int(e.message_id or 0) == 500]
    assert card_edits and "✅ منتشر شد در کانال" in (card_edits[-1].text or "")
    assert card_edits[-1].reply_markup is None


@pytest.mark.asyncio
async def test_dashboard_edit_rewrite_and_pause_toggle(harness):
    repo, dp, bot, session = (harness[k] for k in ("repo", "dp", "bot", "session"))
    item_id = make_review_item(repo, 51)

    await dp.feed_update(bot, text_update(110, "/menu", message_id=1100))
    await dp.feed_update(bot, callback_update(111, f"ui:item:{item_id}", message_id=5001))
    await dp.feed_update(bot, callback_update(112, f"ui:act:edit:{item_id}:1", message_id=5001))
    assert repo.get_item(item_id)["status"] == Status.EDITING.value
    edit_view = session.calls_of(EditMessageText)[-1]
    assert "در حال ویرایش" in (edit_view.text or "")
    assert f"ui:edit_cancel:{item_id}" in _callbacks(edit_view.reply_markup)

    await dp.feed_update(bot, text_update(113, "متن تازهٔ کامل برای خبر آزمایشی داشبورد.", message_id=1101))
    item = repo.get_item(item_id)
    assert item["status"] == Status.PENDING_REVIEW.value and item["version"] == 2
    dash_edit = session.calls_of(EditMessageText)[-1]
    assert "متن تازهٔ کامل" in (dash_edit.text or "")
    assert f"ui:act:approve:{item_id}:2" in _callbacks(dash_edit.reply_markup)

    await dp.feed_update(bot, callback_update(114, f"ui:act:rewrite:{item_id}:2", message_id=5001))
    item = repo.get_item(item_id)
    assert item["version"] == 3 and item["status"] == Status.PENDING_REVIEW.value
    rewritten_view = session.calls_of(EditMessageText)[-1]
    assert f"ui:act:approve:{item_id}:3" in _callbacks(rewritten_view.reply_markup)

    await dp.feed_update(bot, callback_update(115, "ui:toggle_pause", message_id=5001))
    assert repo.is_paused() is True
    home = session.calls_of(EditMessageText)[-1]
    assert "⏸ <b>متوقف</b>" in (home.text or "")
    assert "▶️ ادامهٔ ربات" in [b.text for row in home.reply_markup.inline_keyboard for b in row]
    await dp.feed_update(bot, callback_update(116, "ui:toggle_pause", message_id=5001))
    assert repo.is_paused() is False
    home2 = session.calls_of(EditMessageText)[-1]
    assert "▶️ <b>فعال</b>" in (home2.text or "")


@pytest.mark.asyncio
async def test_dashboard_views_reject_and_edit_cancel(harness):
    repo, dp, bot, session = (harness[k] for k in ("repo", "dp", "bot", "session"))
    item_id = make_review_item(repo, 60)
    await dp.feed_update(bot, text_update(120, "/start", message_id=1200))

    for idx, (data, expected) in enumerate([
        ("ui:status", "وضعیت کامل"),
        ("ui:diag", "آمار و خطاها"),
        ("ui:diag_full", "گزارش تشخیصی"),
        ("ui:help", "راهنمای ربات"),
        ("ui:refresh", "داشبورد مدیریت"),
    ]):
        await dp.feed_update(bot, callback_update(121 + idx, data, message_id=5001))
        edit = session.calls_of(EditMessageText)[-1]
        assert expected in (edit.text or "")
        assert edit.reply_markup is not None

    # Reject from the dashboard detail view -> removed from pending list and card finalized.
    await dp.feed_update(bot, callback_update(130, f"ui:item:{item_id}", message_id=5001))
    await dp.feed_update(bot, callback_update(131, f"ui:act:reject:{item_id}:1", message_id=5001))
    assert repo.get_item(item_id)["status"] == Status.REJECTED.value
    pending_edit = session.calls_of(EditMessageText)[-1]
    assert "منتظر تأیید" in (pending_edit.text or "")
    card_edits = [e for e in session.calls_of(EditMessageText) if int(e.message_id or 0) == 500]
    assert card_edits and "رد شد" in (card_edits[-1].text or "") and card_edits[-1].reply_markup is None

    # Start editing from dashboard then cancel it -> item returns to pending review with buttons.
    item2 = make_review_item(repo, 61)
    await dp.feed_update(bot, callback_update(132, "ui:pending:0", message_id=5001))
    await dp.feed_update(bot, callback_update(133, f"ui:item:{item2}", message_id=5001))
    await dp.feed_update(bot, callback_update(134, f"ui:act:edit:{item2}:1", message_id=5001))
    assert repo.get_item(item2)["status"] == Status.EDITING.value
    await dp.feed_update(bot, callback_update(135, f"ui:edit_cancel:{item2}", message_id=5001))
    assert repo.get_item(item2)["status"] == Status.PENDING_REVIEW.value
    restored = session.calls_of(EditMessageText)[-1]
    assert "عنوان خبر 61" in (restored.text or "")
    assert f"ui:act:approve:{item2}:1" in _callbacks(restored.reply_markup)
