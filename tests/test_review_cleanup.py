from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

from app.post import REMOVED_LOW_SCORE_HEADER
from app.repository import Status
from app.review_cleanup import CLEANUP_REASON, cleanup_low_score_reviews
from app.timeutil import now_ts
from conftest import insert_item

ADMIN_ID = 123456


class FakeBot:
    def __init__(self, *, fail_delete: bool = False, fail_edit: bool = False) -> None:
        self.fail_delete = fail_delete
        self.fail_edit = fail_edit
        self.deleted: list[dict[str, Any]] = []
        self.edits: list[dict[str, Any]] = []

    async def delete_message(self, **kwargs):
        if self.fail_delete:
            raise RuntimeError("telegram refused delete")
        self.deleted.append(kwargs)
        return True

    async def edit_message_text(self, **kwargs):
        if self.fail_edit:
            raise RuntimeError("telegram edit down")
        self.edits.append(kwargs)
        return SimpleNamespace(message_id=kwargs["message_id"])


def _make_item(
    repo,
    n: int,
    *,
    score: float = 5.0,
    status: str = Status.PENDING_REVIEW.value,
    urgent: bool = False,
    message_id: int | None = 101,
) -> int:
    now = now_ts()
    item_id = insert_item(
        repo,
        url=f"https://example.com/cleanup-{n}",
        title=f"OpenAI model story {n}",
        source_id="techcrunch",
        source_name="TechCrunch",
        published_at=now - 300,
        fetched_at=now,
    )
    assert repo.set_score(
        item_id, score, urgent, min_score=1.0, cooldown_days=7, now=now
    ) == Status.SCORED.value
    assert repo.transition(item_id, Status.REWRITTEN.value, now=now)
    assert repo.save_rewrite(
        item_id,
        f"عنوان آزمایشی {n}",
        "این یک خبر آزمایشی برای بررسی پاک‌سازی است.\n\nپاراگراف دوم دربارهٔ OpenAI و مدل تازه.",
        origin="rewrite",
        now=now,
    ) == 1
    if message_id is not None:
        repo.mark_review_sent(item_id, ADMIN_ID, message_id, now=now)
    if status == Status.EDITING.value:
        ok, reason, _ = repo.start_editing(item_id, 1, ADMIN_ID, now=now)
        assert ok and reason == "ok"
    elif status != Status.PENDING_REVIEW.value:
        repo.update_fields(item_id, {"status": status}, now=now)
    return item_id


def test_cleanup_dry_run_lists_only_nonurgent_low_score_pending_cards(repo, settings):
    low_id = _make_item(repo, 1, score=4.0, message_id=101)
    high_id = _make_item(repo, 2, score=6.0, message_id=102)
    urgent_id = _make_item(repo, 3, score=4.0, urgent=True, message_id=103)
    editing_id = _make_item(repo, 4, score=4.0, status=Status.EDITING.value, message_id=104)
    published_id = _make_item(repo, 5, score=4.0, status=Status.PUBLISHED.value, message_id=105)
    no_card_id = _make_item(repo, 6, score=5.0, message_id=None)
    before = {i: repo.get_item(i) for i in (low_id, high_id, urgent_id, editing_id, published_id, no_card_id)}
    events_before = repo.db.query_one("SELECT COUNT(*) AS n FROM events_log")["n"]

    results = asyncio.run(cleanup_low_score_reviews(repo, settings, apply=False))
    assert [r.item_id for r in results] == [low_id, no_card_id]
    assert [r.score for r in results] == [4.0, 5.0]
    assert all(not r.rejected and not r.card_deleted and not r.card_edited for r in results)
    assert results[0].card_message_id == 101
    assert results[1].card_message_id is None
    assert repo.db.query_one("SELECT COUNT(*) AS n FROM events_log")["n"] == events_before
    for item_id, old in before.items():
        fresh = repo.get_item(item_id)
        assert fresh["status"] == old["status"]
        assert fresh["reject_reason"] == old["reject_reason"]
        assert fresh["version"] == old["version"]

    only = asyncio.run(
        cleanup_low_score_reviews(repo, settings, apply=False, item_ids=[no_card_id])
    )
    assert [r.item_id for r in only] == [no_card_id]
    limited = asyncio.run(cleanup_low_score_reviews(repo, settings, apply=False, limit=1))
    assert [r.item_id for r in limited] == [low_id]
    # Explicit lower threshold changes the candidate set without touching state.
    below_4 = asyncio.run(cleanup_low_score_reviews(repo, settings, apply=False, below_score=4.0))
    assert below_4 == []
    below_45 = asyncio.run(cleanup_low_score_reviews(repo, settings, apply=False, below_score=4.5))
    assert [r.item_id for r in below_45] == [low_id]
    # Invalid thresholds are rejected.
    try:
        asyncio.run(cleanup_low_score_reviews(repo, settings, apply=False, below_score=0.5))
    except ValueError:
        pass
    else:
        raise AssertionError("below_score outside 1..10 should fail")


def test_cleanup_apply_rejects_low_scores_deletes_cards_and_leaves_others(repo, settings):
    low_id = _make_item(repo, 10, score=4.0, message_id=201)
    low2_id = _make_item(repo, 11, score=5.0, message_id=202)
    high_id = _make_item(repo, 12, score=6.0, message_id=203)
    editing_id = _make_item(repo, 13, score=4.0, status=Status.EDITING.value, message_id=204)
    urgent_id = _make_item(repo, 14, score=4.0, urgent=True, message_id=205)
    published_id = _make_item(repo, 15, score=4.0, status=Status.PUBLISHED.value, message_id=206)
    bot = FakeBot()

    results = asyncio.run(
        cleanup_low_score_reviews(repo, settings, bot, apply=True, delay_seconds=0)
    )
    assert [r.item_id for r in results] == [low_id, low2_id]
    assert all(r.ok and r.rejected and r.card_deleted and not r.card_edited for r in results)
    assert [d["message_id"] for d in bot.deleted] == [201, 202]
    assert all(d["chat_id"] == ADMIN_ID for d in bot.deleted)
    assert bot.edits == []

    now = now_ts()
    for item_id in (low_id, low2_id):
        fresh = repo.get_item(item_id)
        assert fresh["status"] == Status.REJECTED.value
        assert fresh["reject_reason"] == CLEANUP_REASON
        assert fresh["version"] == 1
        seen = repo.db.query_all(
            "SELECT reason, expires_at FROM seen WHERE item_id = ?", (item_id,)
        )
        assert seen and all(row["reason"] == CLEANUP_REASON for row in seen)
        assert all(int(row["expires_at"]) > now for row in seen)
        events = repo.db.query_all(
            "SELECT detail FROM events_log WHERE kind = ? AND detail LIKE ?",
            (CLEANUP_REASON, f"item={item_id} %"),
        )
        assert len(events) == 1
    assert repo.db.query_one("SELECT COUNT(*) AS n FROM events_log WHERE kind = ?", (CLEANUP_REASON,))["n"] == 2

    # High-score, editing, urgent and published items are untouched.
    for item_id, status in (
        (high_id, Status.PENDING_REVIEW.value),
        (editing_id, Status.EDITING.value),
        (urgent_id, Status.PENDING_REVIEW.value),
        (published_id, Status.PUBLISHED.value),
    ):
        fresh = repo.get_item(item_id)
        assert fresh["status"] == status
        assert fresh["reject_reason"] is None
        assert fresh["version"] == 1

    # Nothing left to clean on a second run.
    again = asyncio.run(
        cleanup_low_score_reviews(repo, settings, FakeBot(), apply=True, delay_seconds=0)
    )
    assert again == []


def test_cleanup_falls_back_to_inert_card_without_buttons_when_delete_fails(repo, settings):
    item_id = _make_item(repo, 20, score=4.0, message_id=301)
    bot = FakeBot(fail_delete=True)
    results = asyncio.run(
        cleanup_low_score_reviews(repo, settings, bot, apply=True, delay_seconds=0)
    )
    assert len(results) == 1
    result = results[0]
    assert result.ok and result.rejected
    assert not result.card_deleted and result.card_edited
    assert len(bot.edits) == 1
    edit = bot.edits[0]
    assert edit["chat_id"] == ADMIN_ID and edit["message_id"] == 301
    assert edit["reply_markup"] is None
    assert REMOVED_LOW_SCORE_HEADER in edit["text"]
    assert "🏷 منبع: TechCrunch" in edit["text"]
    assert repo.get_item(item_id)["status"] == Status.REJECTED.value
    assert repo.get_item(item_id)["reject_reason"] == CLEANUP_REASON


def test_cleanup_card_failure_does_not_stop_other_items_and_never_publishes(repo, settings):
    bad_id = _make_item(repo, 30, score=4.0, message_id=401)
    good_id = _make_item(repo, 31, score=5.0, message_id=402)
    bot = FakeBot(fail_delete=True, fail_edit=True)
    results = asyncio.run(
        cleanup_low_score_reviews(repo, settings, bot, apply=True, delay_seconds=0)
    )
    by_id = {r.item_id: r for r in results}
    assert by_id[bad_id].rejected and not by_id[bad_id].ok
    assert by_id[bad_id].error == "card_cleanup_failed"
    assert by_id[good_id].rejected and not by_id[good_id].ok
    assert by_id[good_id].error == "card_cleanup_failed"
    # Both are still rejected so their old buttons can never approve them.
    for item_id in (bad_id, good_id):
        fresh = repo.get_item(item_id)
        assert fresh["status"] == Status.REJECTED.value
        assert fresh["channel_message_id"] is None
    assert repo.db.query_one("SELECT COUNT(*) AS n FROM publish_log")["n"] == 0


def test_cleanup_skips_item_changed_after_snapshot_and_rejects_below_threshold_only(repo, settings):
    item_id = _make_item(repo, 40, score=5.0, message_id=501)

    class RacingRepo:
        def __init__(self, inner):
            self._inner = inner

        def list_low_score_pending_reviews(self, below_score):
            rows = self._inner.list_low_score_pending_reviews(below_score)
            # Simulate the admin approving the card right after the snapshot.
            self._inner.update_fields(item_id, {"status": Status.APPROVED.value})
            return rows

        def __getattr__(self, name):
            return getattr(self._inner, name)

    bot = FakeBot()
    results = asyncio.run(
        cleanup_low_score_reviews(RacingRepo(repo), settings, bot, apply=True, delay_seconds=0)
    )
    assert len(results) == 1
    result = results[0]
    assert not result.rejected and result.error == "not_eligible_or_changed" and not result.ok
    assert repo.get_item(item_id)["status"] == Status.APPROVED.value
    assert bot.deleted == [] and bot.edits == []

    # Repository guard: wrong version, non-pending status, urgent flag or score not below
    # threshold can never be rejected by cleanup; editing/published are never touched.
    item2 = _make_item(repo, 41, score=5.0, message_id=502)
    now = now_ts()
    assert not repo.reject_pending_low_score(
        item2, 99, below_score=6.0, cooldown_until=now + 100, now=now
    )
    assert not repo.reject_pending_low_score(
        item2, 1, below_score=5.0, cooldown_until=now + 100, now=now
    )
    assert repo.get_item(item2)["status"] == Status.PENDING_REVIEW.value
    editing_id = _make_item(repo, 42, score=5.0, status=Status.EDITING.value, message_id=503)
    assert not repo.reject_pending_low_score(
        editing_id, 1, below_score=6.0, cooldown_until=now + 100, now=now
    )
    assert repo.get_item(editing_id)["status"] == Status.EDITING.value
    urgent_id = _make_item(repo, 43, score=5.0, urgent=True, message_id=504)
    assert not repo.reject_pending_low_score(
        urgent_id, 1, below_score=6.0, cooldown_until=now + 100, now=now
    )
    assert repo.get_item(urgent_id)["status"] == Status.PENDING_REVIEW.value
    published_id = _make_item(repo, 44, score=5.0, status=Status.PUBLISHED.value, message_id=505)
    assert not repo.reject_pending_low_score(
        published_id, 1, below_score=6.0, cooldown_until=now + 100, now=now
    )
    assert repo.get_item(published_id)["status"] == Status.PUBLISHED.value


def test_default_min_score_threshold_rejects_below_six_and_keeps_six(repo, settings):
    assert settings.min_score == 6.0
    now = now_ts()
    low = insert_item(
        repo, url="https://example.com/threshold-low", title="Low score AI story",
        published_at=now - 100, fetched_at=now,
    )
    edge = insert_item(
        repo, url="https://example.com/threshold-edge", title="Edge score AI story",
        published_at=now - 100, fetched_at=now,
    )
    assert repo.set_score(low, 5.9, False, min_score=settings.min_score, now=now) == Status.REJECTED.value
    assert repo.set_score(edge, 6.0, False, min_score=settings.min_score, now=now) == Status.SCORED.value
    assert repo.get_item(low)["reject_reason"] == "low_score"
    assert repo.get_item(edge)["status"] == Status.SCORED.value
