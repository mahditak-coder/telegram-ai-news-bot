from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from app.llm import LLMResult, LLMTarget
from app.repository import Status
from app.rewrite_backfill import BACKFILL_ORIGIN, backfill_open_reviews
from app.timeutil import now_ts
from conftest import insert_item

ADMIN_ID = 123456

NEW_BODY = (
    "این خبر آزمایشی برای مخاطب عمومی به زبان ساده توضیح داده می‌شود و خلاصهٔ اصل ماجرا را می‌گوید.\n\n"
    "در این خبر آمده که یک شرکت فناوری محصول تازه‌ای را معرفی کرده است. "
    "این محصول قرار است به‌زودی در دسترس کاربران قرار بگیرد و کار با آن ساده‌تر از نسخه‌های قبلی باشد.\n\n"
    "کارشناسان می‌گویند باید نتیجهٔ این تغییر را در روزهای آینده دنبال کرد. "
    "هنوز تست‌های مستقل منتشر نشده، اما اگر ادعای شرکت درست باشد، این محصول می‌تواند رقابت را جدی‌تر کند."
)


def _dummy_target() -> LLMTarget:
    return LLMTarget(provider_id="fake", model="fake-model", base_url="https://fake.test/v1", api_key="x")


class FakeLLM:
    def __init__(self, *, fail_ids: set[int] | None = None, hook: Any = None) -> None:
        self.fail_ids = fail_ids or set()
        self.hook = hook
        self.contexts: list[str] = []
        self.users: list[str] = []

    async def generate_json(self, messages, *, purpose="rewrite", validator=None, context="", **kwargs):
        self.contexts.append(context)
        self.users.append(str(messages[-1]["content"]) if messages else "")
        item_id = int(context.rsplit("=", 1)[-1]) if "=" in context else 0
        if item_id in self.fail_ids:
            raise RuntimeError("llm down for test")
        if self.hook is not None:
            self.hook(item_id)
        parsed = {"title": "عنوان تازه برای مخاطب عمومی", "body": NEW_BODY}
        parsed = validator(parsed) if validator else parsed
        result = LLMResult(text="{}", provider_id="fake", model="fake-model", target=_dummy_target())
        return parsed, result


class FakeBot:
    def __init__(self, *, fail_edit: bool = False) -> None:
        self.fail_edit = fail_edit
        self.edits: list[dict[str, Any]] = []
        self.sends: list[dict[str, Any]] = []
        self._next_id = 9000

    async def edit_message_text(self, **kwargs):
        if self.fail_edit:
            raise RuntimeError("telegram down for test")
        self.edits.append(kwargs)
        return SimpleNamespace(message_id=kwargs["message_id"])

    async def send_message(self, **kwargs):
        self.sends.append(kwargs)
        self._next_id += 1
        return SimpleNamespace(message_id=self._next_id)


def _open_item(
    repo,
    n: int,
    *,
    status: str = Status.PENDING_REVIEW.value,
    message_id: int | None = 101,
    body: str = "متن قدیمی تک‌پاراگرافی برای آزمایش.",
) -> int:
    now = now_ts()
    item_id = insert_item(
        repo,
        url=f"https://example.com/backfill-{n}",
        title=f"OpenAI story {n}",
        source_id="techcrunch",
        source_name="TechCrunch",
        published_at=now - 300,
        fetched_at=now,
    )
    assert repo.set_score(item_id, 8.0, False, min_score=4.0, now=now) == Status.SCORED.value
    assert repo.transition(item_id, Status.REWRITTEN.value, now=now)
    assert repo.save_rewrite(item_id, f"عنوان قدیمی {n}", body, origin="rewrite", now=now) == 1
    if message_id is not None:
        repo.mark_review_sent(item_id, ADMIN_ID, message_id, now=now)
    if status == Status.EDITING.value:
        ok, reason, _ = repo.start_editing(item_id, 1, ADMIN_ID, now=now)
        assert ok and reason == "ok"
    return item_id


def test_backfill_dry_run_lists_only_open_reviews_and_changes_nothing(repo, settings):
    pending_id = _open_item(repo, 1, message_id=101)
    editing_id = _open_item(repo, 2, status=Status.EDITING.value, message_id=102)
    published_id = _open_item(repo, 3, message_id=103)
    repo.update_fields(published_id, {"status": Status.PUBLISHED.value})
    before = {i: repo.get_item(i) for i in (pending_id, editing_id, published_id)}

    results = asyncio.run(backfill_open_reviews(repo, settings, apply=False))
    assert [r.item_id for r in results] == [pending_id, editing_id]
    assert all(not r.saved and not r.card_updated and not r.ok for r in results)
    assert [r.paragraphs for r in results] == [1, 1]
    for item_id, old in before.items():
        fresh = repo.get_item(item_id)
        assert fresh["body_fa"] == old["body_fa"]
        assert fresh["version"] == old["version"]
        assert fresh["status"] == old["status"]

    # Item filtering also works for targeted retries.
    only = asyncio.run(backfill_open_reviews(repo, settings, apply=False, item_ids=[editing_id]))
    assert [r.item_id for r in only] == [editing_id]


def test_backfill_apply_refreshes_open_reviews_and_updates_only_admin_cards(repo, settings):
    pending_id = _open_item(repo, 10, message_id=201)
    editing_id = _open_item(repo, 11, status=Status.EDITING.value, message_id=202)
    missing_card_id = _open_item(repo, 12, message_id=None)
    published_id = _open_item(repo, 13, message_id=203)
    repo.update_fields(published_id, {"status": Status.PUBLISHED.value})
    published_before = repo.get_item(published_id)

    llm = FakeLLM()
    bot = FakeBot()
    results = asyncio.run(
        backfill_open_reviews(repo, settings, llm, bot, apply=True, delay_seconds=0)
    )
    assert [r.item_id for r in results] == [pending_id, editing_id, missing_card_id]
    assert all(r.ok and r.saved and r.card_updated for r in results)
    assert all(r.new_version == 2 and r.words == len(NEW_BODY.split()) and r.paragraphs == 3 for r in results)
    assert all("previous_version" not in user for user in llm.users)

    for item_id in (pending_id, editing_id, missing_card_id):
        fresh = repo.get_item(item_id)
        assert fresh["status"] == Status.PENDING_REVIEW.value
        assert fresh["version"] == 2
        assert fresh["title_fa"] == "عنوان تازه برای مخاطب عمومی"
        assert fresh["body_fa"] == NEW_BODY
        version_row = repo.db.query_one(
            "SELECT origin, body_fa FROM item_versions WHERE item_id=? AND version=2", (item_id,)
        )
        assert version_row["origin"] == BACKFILL_ORIGIN and version_row["body_fa"] == NEW_BODY
        events = repo.db.query_all("SELECT detail FROM events_log WHERE kind='rewrite_refresh' AND detail LIKE ?", (f"item={item_id} %",))
        assert events

    # Existing cards were edited in place with new-version buttons; missing card was sent once.
    assert len(bot.edits) == 2
    edited_by_msg = {e["message_id"]: e for e in bot.edits}
    assert set(edited_by_msg) == {201, 202}
    for item_id, msg_id in ((pending_id, 201), (editing_id, 202)):
        edit = edited_by_msg[msg_id]
        assert edit["chat_id"] == ADMIN_ID
        paragraphs = NEW_BODY.split("\n\n")
        assert f"<blockquote>{paragraphs[0]}</blockquote>" in edit["text"]
        assert all(p in edit["text"] for p in paragraphs)
        assert "🏷 منبع: TechCrunch" in edit["text"]
        callbacks = [
            b.callback_data for row in edit["reply_markup"].inline_keyboard for b in row
        ]
        assert f"rv:approve:{item_id}:2" in callbacks
        assert f"rv:rewrite:{item_id}:2" in callbacks
    assert len(bot.sends) == 1
    assert "پیش‌نویس خبر" in bot.sends[0]["text"]
    assert all(p in bot.sends[0]["text"] for p in NEW_BODY.split("\n\n"))
    assert repo.get_item(missing_card_id)["review_message_id"] == 9001

    # Published item is completely untouched.
    after_published = repo.get_item(published_id)
    assert after_published["status"] == Status.PUBLISHED.value
    assert after_published["version"] == published_before["version"]
    assert after_published["body_fa"] == published_before["body_fa"]


def test_backfill_llm_failure_and_concurrent_change_do_not_edit_items(repo, settings):
    bad_id = _open_item(repo, 20, message_id=301)
    race_id = _open_item(repo, 21, message_id=302)
    ok_id = _open_item(repo, 22, message_id=303)
    bad_before = repo.get_item(bad_id)

    def hook(item_id: int) -> None:
        if item_id == race_id:
            # Simulate the admin approving the item while the LLM was running.
            repo.update_fields(race_id, {"status": Status.APPROVED.value})
    race_before = repo.get_item(race_id)

    llm = FakeLLM(fail_ids={bad_id}, hook=hook)
    bot = FakeBot()
    results = asyncio.run(
        backfill_open_reviews(repo, settings, llm, bot, apply=True, delay_seconds=0)
    )
    by_id = {r.item_id: r for r in results}
    assert by_id[bad_id].error and not by_id[bad_id].saved
    assert by_id[race_id].error == "concurrent_change" and not by_id[race_id].saved
    assert by_id[ok_id].ok and by_id[ok_id].new_version == 2

    bad_after = repo.get_item(bad_id)
    assert bad_after["body_fa"] == bad_before["body_fa"]
    assert bad_after["version"] == bad_before["version"]
    assert bad_after["status"] == bad_before["status"]
    race_after = repo.get_item(race_id)
    assert race_after["status"] == Status.APPROVED.value
    assert race_after["body_fa"] == race_before["body_fa"]
    assert race_after["version"] == race_before["version"]
    assert [e["message_id"] for e in bot.edits] == [303]


def test_backfill_card_failure_reports_error_without_publishing(repo, settings):
    item_id = _open_item(repo, 30, message_id=401)
    bot = FakeBot(fail_edit=True)
    results = asyncio.run(
        backfill_open_reviews(repo, settings, FakeLLM(), bot, apply=True, delay_seconds=0)
    )
    assert len(results) == 1
    result = results[0]
    assert result.saved and result.new_version == 2
    assert not result.card_updated and result.error == "card_edit_failed" and not result.ok
    assert repo.get_item(item_id)["status"] == Status.PENDING_REVIEW.value
    assert repo.get_item(item_id)["version"] == 2
