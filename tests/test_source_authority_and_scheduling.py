from __future__ import annotations

import asyncio
import dataclasses

import pytest

import app.pipeline as pipeline_mod
from app.config import SourceConfig
from app.pipeline import Collector
from app.repository import Status
from app.sources import FeedItem
from app.timeutil import now_ts
from conftest import insert_item, make_draft


def _feed_item(title: str, url: str, published_at: int) -> FeedItem:
    from app.dedup import normalize_title, normalize_url
    return FeedItem(
        title=title, url=url, canonical_url=normalize_url(url),
        title_norm=normalize_title(title), summary="Summary.", published_at=published_at,
        image_url=None, language="en",
    )


# ---------------------------------------------------------------------------
# primary-source authority in repository
# ---------------------------------------------------------------------------
def test_upgrade_primary_source_promotes_official_and_preserves_previous_source(repo):
    now = 1_800_000_000
    item_id = insert_item(
        repo, url="https://community.test/post", title="OpenAI launches new model",
        source_id="hn", source_name="Community", source_weight=0.99,
        source_type="community", source_priority=1, unverified=True,
        published_at=now - 100, fetched_at=now,
    )
    # Community is unverified even with high weight.
    assert repo.refresh_unverified(item_id, 0.5) is True

    upgraded = repo.upgrade_primary_source(
        item_id, source_id="openai_news", source_name="OpenAI News",
        source_type="official", source_priority=5, weight=0.95,
        url="https://openai.test/announcement", title="OpenAI launches new model",
        title_norm="openai launches new model", summary="Official announcement",
        canonical_url="https://openai.test/announcement", published_at=now - 50,
        image_url=None, unverified_below=0.5, now=now,
    )
    assert upgraded is True
    item = repo.get_item(item_id)
    assert item["source_id"] == "openai_news"
    assert item["source_type"] == "official" and item["source_priority"] == 5
    assert item["source_weight"] == 0.95
    assert item["url"] == "https://openai.test/announcement"
    assert item["unverified"] == 0

    # Original community attribution is preserved as a secondary source.
    sources = repo.item_sources(item_id)
    assert [s["source_id"] for s in sources] == ["hn"]
    assert sources[0]["source_type"] == "community"

    # A lower-authority source never replaces an official primary later.
    lowered = repo.upgrade_primary_source(
        item_id, source_id="verge_ai", source_name="The Verge AI",
        source_type="media", source_priority=3, weight=0.9,
        url="https://verge.test/story", title="OpenAI launches new model",
        title_norm="openai launches new model", summary="Media report",
        canonical_url="https://verge.test/story", published_at=now,
        image_url=None, unverified_below=0.5, now=now,
    )
    assert lowered is False
    assert repo.get_item(item_id)["source_id"] == "openai_news"

    # Another official report with higher weight can still upgrade before review.
    upgraded_again = repo.upgrade_primary_source(
        item_id, source_id="openai_codex", source_name="OpenAI Codex Releases",
        source_type="release", source_priority=4, weight=0.99,
        url="https://github.com/openai/codex/releases/tag/v1", title="Codex v1",
        title_norm="codex v1", summary="Release notes",
        canonical_url="https://github.com/openai/codex/releases/tag/v1",
        published_at=now, image_url=None, unverified_below=0.5, now=now,
    )
    # release (rank 4) is below official (rank 5), even with higher weight.
    assert upgraded_again is False


def test_upgrade_primary_source_never_overwrites_after_review_started(repo):
    now = 1_800_000_000
    item_id = insert_item(
        repo, url="https://media.test/story", title="Big AI news",
        source_id="media", source_name="Media", source_weight=0.8,
        source_type="media", source_priority=2, published_at=now - 100, fetched_at=now,
    )
    assert repo.set_score(item_id, 8.0, False, min_score=4.0, now=now) == Status.SCORED.value
    assert repo.transition(item_id, Status.REWRITTEN.value) is True
    updated = repo.upgrade_primary_source(
        item_id, source_id="official", source_name="Official",
        source_type="official", source_priority=5, weight=0.95,
        url="https://official.test/news", title="Big AI news",
        title_norm="big ai news", summary="Official", canonical_url="https://official.test/news",
        published_at=now, image_url=None, unverified_below=0.5, now=now,
    )
    assert updated is False
    assert repo.get_item(item_id)["source_id"] == "media"


def test_refresh_unverified_uses_primary_and_secondary_types(repo):
    now = 1_800_000_000
    low_official = insert_item(
        repo, url="https://official-low.test/1", title="Low trust official claim",
        source_id="official_low", source_name="Official Low", source_weight=0.2,
        source_type="official", source_priority=5, unverified=True,
        published_at=now - 100, fetched_at=now,
    )
    # Below unverified_below -> unverified, even for an official type.
    assert repo.refresh_unverified(low_official, 0.5) is True
    # A verified secondary source makes the clustered item verified.
    repo.add_item_source(
        low_official, source_id="media", source_name="Media",
        url="https://media.test/1", title="Low trust official claim",
        weight=0.85, source_type="media", source_priority=2, now=now,
    )
    assert repo.refresh_unverified(low_official, 0.5) is False

    community = insert_item(
        repo, url="https://community.test/1", title="Community rumor",
        source_id="hn", source_name="HN", source_weight=0.99,
        source_type="community", source_priority=1, unverified=True,
        published_at=now - 100, fetched_at=now,
    )
    repo.add_item_source(
        community, source_id="agg", source_name="Aggregator",
        url="https://agg.test/1", title="Community rumor",
        weight=0.4, source_type="aggregator", source_priority=1, now=now,
    )
    # A community primary stays unverified even with high weight, and low-trust
    # secondary sources do not verify it.
    assert repo.refresh_unverified(community, 0.5) is True

    official = insert_item(
        repo, url="https://official.test/2", title="Official statement",
        source_id="official", source_name="Official", source_weight=0.95,
        source_type="official", source_priority=5, unverified=False,
        published_at=now - 100, fetched_at=now,
    )
    assert repo.refresh_unverified(official, 0.5) is False


def test_item_sources_ordered_by_authority_and_weight_and_rewrite_priority(repo):
    now = 1_800_000_000
    item_id = insert_item(
        repo, url="https://x.test/item", title="Authority ordering story",
        source_id="media", source_name="Media", source_weight=0.8,
        source_type="media", source_priority=2, published_at=now - 100, fetched_at=now,
    )
    repo.add_item_source(
        item_id, source_id="community", source_name="Community",
        url="https://c.test/1", title="x", weight=0.99,
        source_type="community", source_priority=1, now=now,
    )
    repo.add_item_source(
        item_id, source_id="official", source_name="Official",
        url="https://o.test/1", title="x", weight=0.7,
        source_type="official", source_priority=5, now=now,
    )
    repo.add_item_source(
        item_id, source_id="release", source_name="Release",
        url="https://r.test/1", title="x", weight=0.9,
        source_type="release", source_priority=4, now=now,
    )
    # Primary source is stored on items; item_sources holds secondary attributions.
    order = [s["source_id"] for s in repo.item_sources(item_id)]
    assert order == ["official", "release", "community"]

    # Same score/staleness -> higher editorial priority then weight wins rewriting slots.
    base = insert_item(
        repo, url="https://rewrite.test/1", title="Rewrite ranking story one",
        source_id="low", source_name="Low", source_weight=0.99,
        source_type="media", source_priority=2, published_at=now - 50, fetched_at=now,
    )
    high = insert_item(
        repo, url="https://rewrite.test/2", title="Rewrite ranking story two",
        source_id="high", source_name="High", source_weight=0.7,
        source_type="official", source_priority=5, published_at=now - 60, fetched_at=now,
    )
    for iid in (base, high):
        assert repo.set_score(iid, 8.0, False, min_score=4.0, now=now) == Status.SCORED.value
    candidates = repo.get_rewrite_candidates(limit=10)
    ids = [c["id"] for c in candidates]
    assert ids.index(high) < ids.index(base)


# ---------------------------------------------------------------------------
# collector: event clustering + authority promotion + scheduling
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_collector_promotes_official_source_over_community_claim(repo, settings, monkeypatch):
    now = now_ts()
    repo.set_setting("installed_at", str(now - 3600))
    community = SourceConfig(
        id="hn", name="Hacker News", url="https://hn.test/rss", weight=0.99,
        source_type="community", editorial_priority=1, enabled=True,
    )
    official = SourceConfig(
        id="openai_news", name="OpenAI News", url="https://openai.test/rss", weight=0.95,
        source_type="official", editorial_priority=5, enabled=True,
    )
    media = SourceConfig(
        id="verge_ai", name="The Verge AI", url="https://verge.test/rss", weight=0.86,
        source_type="media", editorial_priority=3, enabled=True,
    )
    test_settings = dataclasses.replace(settings, sources=(community, official, media))
    title = "OpenAI launches a major new model for developers today"
    feeds = {
        "hn": [_feed_item(title, "https://hn.test/1", now - 600)],
        "openai_news": [_feed_item(title, "https://openai.test/1", now - 500)],
        "verge_ai": [_feed_item(title, "https://verge.test/1", now - 400)],
    }

    async def fake_fetch(client, src, **kwargs):
        return feeds[src.id], 1

    monkeypatch.setattr(pipeline_mod, "fetch_feed", fake_fetch)
    report = await Collector(repo, test_settings, client=None).collect()  # type: ignore[arg-type]

    assert report.new_items == 1
    assert report.duplicates_merged == 2
    rows = repo.db.query_all("SELECT * FROM items")
    assert len(rows) == 1
    item = dict(rows[0])
    # Official source must win primary attribution over community/media.
    assert item["source_id"] == "openai_news"
    assert item["source_type"] == "official" and item["source_priority"] == 5
    assert item["url"] == "https://openai.test/1"
    assert item["unverified"] == 0
    secondary = {s["source_id"]: s for s in repo.item_sources(item["id"])}
    assert {"hn", "verge_ai"} <= set(secondary)
    assert secondary["hn"]["source_type"] == "community"

    # Also verify community-only item is marked unverified in collection.
    feeds["hn"] = [_feed_item("Unconfirmed community rumor about a chip", "https://hn.test/2", now - 100)]
    test_settings2 = dataclasses.replace(settings, sources=(community,))
    report2 = await Collector(repo, test_settings2, client=None).collect()  # type: ignore[arg-type]
    assert report2.new_items == 1
    row = repo.db.query_one("SELECT unverified, source_type FROM items ORDER BY id DESC LIMIT 1")
    assert row["unverified"] == 1 and row["source_type"] == "community"


@pytest.mark.asyncio
async def test_collector_per_source_interval_timeout_concurrency_and_unsupported(repo, settings, monkeypatch):
    now = now_ts()
    repo.set_setting("installed_at", str(now - 3600))

    due_a = SourceConfig(
        id="due_a", name="Due A", url="https://a.test/feed", weight=0.8,
        interval_minutes=0, timeout_seconds=7.5,
    )
    not_due = SourceConfig(
        id="not_due", name="Not Due", url="https://b.test/feed", weight=0.8,
        interval_minutes=60, timeout_seconds=0,
    )
    unsupported = SourceConfig(
        id="js_only", name="JS Only", url="https://c.test/changelog", weight=0.8,
        fetch_method="html_custom", enabled=True,
    )
    # Four extra due sources to observe bounded concurrency (limit = 2).
    extra = [
        SourceConfig(
            id=f"due_{i}", name=f"Due {i}", url=f"https://d{i}.test/feed", weight=0.7,
            interval_minutes=0, timeout_seconds=0,
        )
        for i in range(4)
    ]
    test_settings = dataclasses.replace(
        settings, sources=(due_a, not_due, unsupported, *extra),
        collect_concurrency=2, request_timeout_seconds=25.0,
    )
    repo.sync_sources(test_settings.sources, now)
    repo.record_source_success("not_due", 1, now=now - 60)

    active = 0
    max_active = 0
    seen: dict[str, float] = {}

    async def fake_fetch(client, src, **kwargs):
        nonlocal active, max_active
        seen[src.id] = kwargs.get("timeout")
        active += 1
        max_active = max(max_active, active)
        try:
            await asyncio.sleep(0.02)
            return [_feed_item(f"Fresh AI story from {src.id}", f"https://{src.id}.test/1", now - 120)], 1
        finally:
            active -= 1

    monkeypatch.setattr(pipeline_mod, "fetch_feed", fake_fetch)
    report = await Collector(repo, test_settings, client=None).collect()  # type: ignore[arg-type]

    assert report.sources_ok == 5  # due_a + 4 extras
    assert "not_due" not in seen  # interval not elapsed -> skipped
    assert "js_only" not in seen  # unsupported adapter never fetched
    assert seen["due_a"] == 7.5
    assert seen["due_0"] == 25.0
    assert max_active <= 2

    # Force fetch (/test) ignores intervals and returns newest first, clamping future dates.
    seen.clear()
    future = now + 10_000

    async def fake_fetch_forced(client, src, **kwargs):
        published = future if src.id == "due_a" else now - 100
        return [_feed_item(f"Story {src.id}", f"https://forced.test/{src.id}", published)], 1

    monkeypatch.setattr(pipeline_mod, "fetch_feed", fake_fetch_forced)
    candidates = await Collector(repo, test_settings, client=None).fetch_latest_for_test(limit=30)
    ids = [src.id for src, _item, _ts in candidates]
    assert "not_due" in ids
    assert "js_only" not in ids
    first_src, _first_item, first_ts = candidates[0]
    assert first_src.id == "due_a"
    assert first_ts <= now + 3600  # future timestamp clamped by clock-skew guard
