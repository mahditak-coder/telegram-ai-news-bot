"""End-to-end-ish tests of the admin bot handlers using a fake Telegram session.

No network is used: a FakeSession records every Bot API method call, and the
updates are fed through a real aiogram Dispatcher + the production router.
"""

from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
from typing import Any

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
from app.publisher import Publisher
from app.repository import Status, seen_keys
from app.timeutil import now_ts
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
            "llm": llm, "publisher": publisher, "card": None}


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
    await dp.feed_update(bot, text_update(41, "/resume", message_id=911))
    assert repo.is_paused() is False
    await dp.feed_update(bot, text_update(42, "/start", message_id=912))
    assert "دستورات" in (session.calls_of(SendMessage)[-1].text or "")
    await dp.feed_update(bot, text_update(43, "/status", message_id=913))
    status_text = session.calls_of(SendMessage)[-1].text or ""
    assert "وضعیت سیستم" in status_text and "▶️ فعال" in status_text
    assert "0/8" in status_text  # daily cap is shown as used/cap
    # Plain text while nothing is being edited is ignored silently.
    before = len(session.calls)
    await dp.feed_update(bot, text_update(44, "سلام", message_id=914))
    assert len(session.calls) == before
