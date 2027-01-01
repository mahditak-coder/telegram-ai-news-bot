from __future__ import annotations

import dataclasses
import json

import httpx
import pytest

import app.pipeline as pipeline_mod
from app.config import SourceConfig
from app.llm import AllModelsFailed, LLMResult, LLMTarget
from app.pipeline import Collector, Processor
from app.repository import Status
from app.sources import FeedItem
from app.timeutil import now_ts
from conftest import insert_item, make_draft

REWRITE_BODY = (
    "این یک خبر آزمایشی دربارهٔ فناوری است که امروز منتشر شد و برای مخاطب عمومی به زبان ساده توضیح داده می‌شود.\n\n"
    "در این خبر آمده که یک شرکت فناوری محصول تازه‌ای را معرفی کرده است. "
    "این محصول قرار است به‌زودی در دسترس کاربران قرار بگیرد و کار با آن ساده‌تر از نسخه‌های قبلی باشد.\n\n"
    "کارشناسان می‌گویند باید نتیجهٔ این تغییر را در روزهای آینده دنبال کرد. "
    "هنوز تست‌های مستقل منتشر نشده، اما اگر ادعای شرکت درست باشد، این محصول می‌تواند رقابت را جدی‌تر کند."
)


def _dummy_target() -> LLMTarget:
    return LLMTarget(provider_id="fake", model="fake-model", base_url="https://fake.test/v1", api_key="x")


class FakeLLM:
    """Deterministic LLM stub: scores via callback, rewrites to fixed Persian text."""

    def __init__(self, scores: dict[int, tuple[float, bool]] | None = None,
                 default_score: tuple[float, bool] = (8.0, False),
                 fail_scoring: bool = False, fail_rewrite: bool = False) -> None:
        self.scores = scores or {}
        self.default_score = default_score
        self.fail_scoring = fail_scoring
        self.fail_rewrite = fail_rewrite
        self.calls: list[str] = []

    async def generate_json(self, messages, *, purpose="rewrite", validator=None, max_tokens=None, context=""):
        self.calls.append(purpose)
        if purpose == "scoring":
            if self.fail_scoring:
                raise AllModelsFailed("scoring down", ["fake: 429"])
            content = messages[-1]["content"]
            payload = json.loads(content[content.index("{"):])
            items = []
            for entry in payload["items"]:
                score, urgent = self.scores.get(entry["id"], self.default_score)
                items.append({"id": entry["id"], "score": score, "urgent": urgent, "reason": "test"})
            parsed = {"items": items}
            parsed = validator(parsed) if validator else parsed
        else:
            if self.fail_rewrite:
                raise AllModelsFailed("rewrite down", ["fake: 503"])
            parsed = {"title": "عنوان آزمایشی خبر", "body": REWRITE_BODY}
            parsed = validator(parsed) if validator else parsed
        result = LLMResult(text="{}", provider_id="fake", model="fake-model", target=_dummy_target())
        return parsed, result


def _feed_item(title: str, url: str, published_at: int | None, summary: str = "Summary text.") -> FeedItem:
    from app.dedup import normalize_title, normalize_url
    return FeedItem(
        title=title, url=url, canonical_url=normalize_url(url), title_norm=normalize_title(title),
        summary=summary, published_at=published_at, image_url=None, language="en",
    )


@pytest.mark.asyncio
async def test_collector_first_run_rule_dedup_and_same_source_duplicate(repo, settings, monkeypatch):
    now = now_ts()
    repo.set_setting("installed_at", str(now - 3600))
    s1 = SourceConfig(id="src1", name="Source One", url="https://s1.test/feed", weight=0.9)
    s2 = SourceConfig(id="src2", name="Source Two", url="https://s2.test/feed", weight=0.9)
    s3 = SourceConfig(id="weak", name="Weak Source", url="https://weak.test/feed", weight=0.3)
    test_settings = dataclasses.replace(settings, sources=(s1, s2, s3))
    feeds = {
        "src1": [
            _feed_item("OpenAI launches a new model for developers", "https://s1.test/a?utm_source=x", now - 600),
            _feed_item("OpenAI launches a new model for developers", "https://s1.test/a-copy", now - 550),
            _feed_item("Too old to matter", "https://s1.test/old", now - 7200),
            _feed_item("Undated item", "https://s1.test/undated", None),
        ],
        "src2": [
            _feed_item("OpenAI launches a new model for developers today", "https://s2.test/b", now - 500),
        ],
        "weak": [
            _feed_item("Unverified claim about a chip", "https://weak.test/c", now - 400),
        ],
    }

    async def fake_fetch(client, src, *, timeout=25.0, max_summary_chars=1400, now=None):
        return feeds[src.id], len(feeds[src.id])

    monkeypatch.setattr(pipeline_mod, "fetch_feed", fake_fetch)

    collector = Collector(repo, test_settings, client=None)  # type: ignore[arg-type]
    report = await collector.collect()

    assert report.sources_ok == 3 and report.sources_failed == 0
    assert report.new_items == 2  # primary event + the unverified/weak item
    assert report.duplicates_merged == 1
    assert report.skipped_old == 1
    assert report.skipped_undated == 1
    assert report.skipped_seen == 1  # same-source near-duplicate

    rows = repo.db.query_all("SELECT * FROM items ORDER BY id")
    assert len(rows) == 2
    main = dict(rows[0])
    assert main["canonical_url"] == "https://s1.test/a"
    assert main["title"] == "OpenAI launches a new model for developers"
    assert main["unverified"] == 0
    secondary = repo.item_sources(main["id"])
    assert [s["source_id"] for s in secondary] == ["src2"]

    weak = dict(rows[1])
    assert weak["unverified"] == 1  # weight 0.3 < 0.5

    # Collection metadata is persisted for /status and the daily health message.
    assert repo.get_setting("last_collection_at") == str(now)
    stats = json.loads(repo.get_setting("last_collection_stats") or "{}")
    assert stats["new_items"] == 2
    health = {h["id"]: h for h in repo.source_health()}
    assert health["src1"]["last_ok_at"] and health["src1"]["last_error"] is None


@pytest.mark.asyncio
async def test_collector_records_source_failure_and_keeps_going(repo, settings, monkeypatch):
    now = now_ts()
    repo.set_setting("installed_at", str(now - 3600))
    good = SourceConfig(id="good", name="Good", url="https://good.test/feed", weight=0.9)
    bad = SourceConfig(id="bad", name="Bad", url="https://bad.test/feed", weight=0.9)
    test_settings = dataclasses.replace(settings, sources=(good, bad))

    async def fake_fetch(client, src, **kwargs):
        if src.id == "bad":
            raise pipeline_mod.FeedError("HTTP 503")
        return [_feed_item("Google ships a new AI tool", "https://good.test/1", now - 100)], 1

    monkeypatch.setattr(pipeline_mod, "fetch_feed", fake_fetch)
    report = await Collector(repo, test_settings, client=None).collect()  # type: ignore[arg-type]
    assert report.sources_ok == 1 and report.sources_failed == 1 and report.new_items == 1
    health = {h["id"]: h for h in repo.source_health()}
    assert health["bad"]["last_error"] == "HTTP 503"
    assert health["bad"]["consecutive_failures"] == 1


@pytest.mark.asyncio
async def test_processor_scores_batch_in_one_request_without_daily_cap(repo, settings):
    now = now_ts()
    repo.set_setting("installed_at", str(now - 86400))
    ids = []
    for i in range(11):
        item_id = insert_item(repo, url=f"https://example.com/p{i}", title=f"AI news story number {i} today",
                              published_at=now - 300 - i, fetched_at=now)
        ids.append(item_id)
    # ids[0] is low score, ids[1] is urgent, the rest score 8.
    llm = FakeLLM(scores={ids[0]: (2.5, False), ids[1]: (9.5, True)}, default_score=(8.0, False))
    test_settings = dataclasses.replace(settings, rewrite_per_cycle=20, score_batch_size=8)
    assert not hasattr(test_settings, "daily_cap")
    notified: list[int] = []

    async def notify(item_id: int) -> bool:
        notified.append(item_id)
        item = repo.get_item(item_id)
        repo.mark_review_sent(item_id, 123, 1000 + item_id, now=now)
        return True

    processor = Processor(repo, test_settings, llm, client=None, notify_review=notify)  # type: ignore[arg-type]
    report = await processor.process_cycle()

    assert report.scored == 10 and report.rejected_low_score == 1
    assert report.llm_errors == 0
    # 11 items / batch size 8 -> exactly 2 scoring requests (batched, not one per item).
    assert llm.calls.count("scoring") == 2
    # No daily cap: all 10 above-threshold items are rewritten (including the urgent one).
    assert report.rewritten == 10
    assert len(notified) == 10
    statuses = repo.counts_by_status()
    assert statuses[Status.PENDING_REVIEW.value] == 10
    assert statuses.get(Status.SCORED.value, 0) == 0
    assert statuses[Status.REJECTED.value] == 1
    assert ids[1] in notified
    assert ids[0] not in notified
    item = repo.get_item(ids[1])
    assert item["urgent"] == 1 and item["status"] == Status.PENDING_REVIEW.value
    assert item["version"] == 1 and item["title_fa"] == "عنوان آزمایشی خبر"
    # First generated version is stored in item_versions.
    versions = repo.db.query_all("SELECT * FROM item_versions WHERE item_id=?", (ids[1],))
    assert len(versions) == 1 and versions[0]["origin"] == "rewrite"

    # Next cycle: nothing left to score/rewrite; existing pending reviews never block.
    llm.calls.clear()
    notified.clear()
    report2 = await processor.process_cycle()
    assert report2.scored == 0 and report2.rewritten == 0 and notified == []


@pytest.mark.asyncio
async def test_stale_items_are_low_priority_but_still_processed(repo, settings):
    now = now_ts()
    repo.set_setting("installed_at", str(now - 86400 * 3))
    old_id = insert_item(repo, url="https://example.com/old", title="Older AI development story one",
                         published_at=now - 13 * 3600, fetched_at=now - 13 * 3600)
    new_id = insert_item(repo, url="https://example.com/new", title="Fresh AI development story two",
                         published_at=now - 600, fetched_at=now)
    llm = FakeLLM(default_score=(7.0, False))
    test_settings = dataclasses.replace(settings, rewrite_per_cycle=1)
    processor = Processor(repo, test_settings, llm, client=None, notify_review=None)  # type: ignore[arg-type]

    report = await processor.process_cycle()
    assert report.scored == 2
    assert repo.get_item(old_id)["status"] == Status.STALE.value
    assert repo.get_item(old_id)["stale"] == 1
    assert report.rewritten == 1
    # The fresh item goes first even though both have the same score.
    assert repo.get_item(new_id)["status"] == Status.PENDING_REVIEW.value
    assert repo.get_item(old_id)["status"] == Status.STALE.value

    report2 = await processor.process_cycle()
    assert report2.rewritten == 1
    assert repo.get_item(old_id)["status"] == Status.PENDING_REVIEW.value


@pytest.mark.asyncio
async def test_llm_failure_never_crashes_processor_and_item_is_eventually_failed(repo, settings):
    now = now_ts()
    item_id = insert_item(repo, url="https://example.com/fail", title="AI failure handling story",
                          published_at=now - 60, fetched_at=now)
    test_settings = dataclasses.replace(settings, max_attempts=1, rewrite_per_cycle=5)
    llm = FakeLLM(fail_scoring=True, fail_rewrite=True)
    processor = Processor(repo, test_settings, llm, client=None, notify_review=None)  # type: ignore[arg-type]

    report = await processor.process_cycle()  # must not raise
    assert report.llm_errors == 1
    item = repo.get_item(item_id)
    assert item["attempts"] == 1 and item["status"] == Status.FAILED.value
    assert "scoring failed" in (item["last_error"] or "")

    # Running again does not raise and does not touch the failed item.
    report2 = await processor.process_cycle()
    assert report2.llm_errors == 0 and report2.rewritten == 0
    assert repo.get_item(item_id)["attempts"] == 1


@pytest.mark.asyncio
async def test_processor_does_not_download_images_before_admin_approval(repo, settings):
    now = now_ts()
    item_id = insert_item(
        repo, url="https://example.com/with-image", title="OpenAI image story",
        published_at=now - 300, fetched_at=now, image_url="https://news.test/pic.jpg",
    )
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"\xff\xd8\xff\xe0fake-jpeg")

    async def notify(item_id: int) -> bool:
        repo.mark_review_sent(item_id, 123, 700 + item_id, now=now)
        return True

    test_settings = dataclasses.replace(settings, rewrite_per_cycle=1, images_enabled=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        processor = Processor(repo, test_settings, FakeLLM(), client=client, notify_review=notify)
        report = await processor.process_cycle()

    assert report.rewritten == 1
    assert repo.get_item(item_id)["status"] == Status.PENDING_REVIEW.value
    assert requested == []
