from __future__ import annotations

import dataclasses

import pytest

import app.pipeline as pipeline_mod
from app.config import SourceConfig
from app.dedup import find_cross_language_duplicate
from app.pipeline import Collector
from app.repository import Status
from app.sources import FeedItem
from app.timeutil import now_ts, start_of_day_ts
from conftest import insert_item


def _feed_item(title: str, url: str, published_at: int, *, language: str, summary: str) -> FeedItem:
    from app.dedup import normalize_title, normalize_url

    return FeedItem(
        title=title,
        url=url,
        canonical_url=normalize_url(url),
        title_norm=normalize_title(title),
        summary=summary,
        published_at=published_at,
        image_url=None,
        language=language,
    )


def test_find_cross_language_duplicate_matches_shared_company_and_product():
    now = 1_800_000_000
    existing = [{
        "id": 5,
        "language": "en",
        "title": "OpenAI launches GPT-5 model for developers",
        "summary": "OpenAI launched its newest GPT-5 model today for developers.",
        "fetched_at": now,
        "status": Status.FRESH.value,
    }]
    match, info = find_cross_language_duplicate(
        "fa",
        "اوپن‌ای‌آی مدل GPT-5 را برای توسعه‌دهندگان معرفی کرد",
        "اوپن‌ای‌آی از مدل تازه‌ای رونمایی کرده که برای توسعه‌دهندگان است.",
        existing,
        now - 3600,
    )
    assert match is not None and match["id"] == 5
    assert "ent:openai" in info["shared_entities"] and "ent:gpt" in info["shared_entities"]
    assert info["total"] >= 3


def test_find_cross_language_duplicate_rejects_same_language_old_or_unrelated():
    now = 1_800_000_000
    en = {
        "id": 1, "language": "en",
        "title": "OpenAI launches GPT-5 model for developers",
        "summary": "OpenAI launched GPT-5 for developers.", "fetched_at": now,
    }
    # Same language: not cross-language.
    assert find_cross_language_duplicate(
        "en", "OpenAI launches GPT-5 model", "OpenAI launched GPT-5.", [en], now - 3600
    )[0] is None
    # Collected before today's local midnight: not compared.
    assert find_cross_language_duplicate(
        "fa", "اوپن‌ای‌آی مدل GPT-5 را معرفی کرد", "", [en], now + 1
    )[0] is None
    # Different story: no shared concepts.
    assert find_cross_language_duplicate(
        "fa", "گلکسی بادز سامسونگ حالا نقش سمعک هم دارد", "سامسونگ قابلیت تازه‌ای اضافه کرد",
        [en], now - 3600,
    )[0] is None


@pytest.mark.asyncio
async def test_collector_merges_cross_language_item_as_secondary_source(repo, settings, monkeypatch):
    now = now_ts()
    repo.set_setting("installed_at", str(now - 3600))
    en_src = SourceConfig(id="en_src", name="English Source", url="https://en.test/feed", weight=0.9, language="en")
    fa_src = SourceConfig(id="fa_src", name="Persian Source", url="https://fa.test/feed", weight=0.85, language="fa")
    test_settings = dataclasses.replace(settings, sources=(en_src, fa_src))
    feeds = {
        "en_src": [
            _feed_item(
                "OpenAI launches GPT-5 model for developers",
                "https://en.test/openai-gpt5",
                now - 600,
                language="en",
                summary="OpenAI launched its newest GPT-5 model today for developers.",
            )
        ],
        "fa_src": [
            _feed_item(
                "اوپن‌ای‌آی مدل GPT-5 را برای توسعه‌دهندگان معرفی کرد",
                "https://fa.test/openai-gpt5",
                now - 500,
                language="fa",
                summary="اوپن‌ای‌آی از مدل تازه‌ای رونمایی کرده که برای توسعه‌دهندگان است.",
            )
        ],
    }

    async def fake_fetch(client, src, **kwargs):
        return feeds[src.id], len(feeds[src.id])

    monkeypatch.setattr(pipeline_mod, "fetch_feed", fake_fetch)
    report = await Collector(repo, test_settings, client=None).collect()  # type: ignore[arg-type]

    assert report.new_items == 1
    assert report.duplicates_merged == 1
    assert report.cross_language_merged == 1
    rows = repo.db.query_all("SELECT * FROM items ORDER BY id")
    assert len(rows) == 1
    main = dict(rows[0])
    assert main["source_id"] == "en_src"
    assert main["language"] == "en"
    sources = repo.item_sources(main["id"])
    assert [(s["source_id"], s["source_name"]) for s in sources] == [("fa_src", "Persian Source")]


@pytest.mark.asyncio
async def test_collector_does_not_cross_language_merge_item_from_previous_day(repo, settings, monkeypatch):
    now = now_ts()
    repo.set_setting("installed_at", str(now - 3 * 86400))
    day_start = start_of_day_ts(now, settings.timezone)
    old_id = insert_item(
        repo,
        url="https://en.test/yesterday-openai",
        title="OpenAI launches GPT-5 model for developers",
        summary="OpenAI launched its newest GPT-5 model today for developers.",
        language="en",
        published_at=day_start - 3600,
        fetched_at=day_start - 3600,
    )
    fa_src = SourceConfig(id="fa_src", name="Persian Source", url="https://fa.test/feed", weight=0.85, language="fa")
    # Use a small stale threshold so yesterday's item is stale regardless of the
    # wall-clock time this test runs (03:00 runs would otherwise be < 12h old).
    test_settings = dataclasses.replace(settings, sources=(fa_src,), stale_after_hours=0.1)
    feeds = {
        "fa_src": [
            _feed_item(
                "اوپن‌ای‌آی مدل GPT-5 را برای توسعه‌دهندگان معرفی کرد",
                "https://fa.test/openai-gpt5-today",
                now - 100,
                language="fa",
                summary="اوپن‌ای‌آی از مدل تازه‌ای رونمایی کرده که برای توسعه‌دهندگان است.",
            )
        ],
    }

    async def fake_fetch(client, src, **kwargs):
        return feeds[src.id], len(feeds[src.id])

    monkeypatch.setattr(pipeline_mod, "fetch_feed", fake_fetch)
    report = await Collector(repo, test_settings, client=None).collect()  # type: ignore[arg-type]

    assert report.new_items == 1
    assert report.cross_language_merged == 0
    assert repo.get_item(old_id) is not None
    assert repo.item_sources(old_id) == []
    counts = repo.counts_by_status()
    assert counts.get(Status.FRESH.value) == 1  # the new Persian item
    assert counts.get(Status.STALE.value) == 1  # yesterday's untouched item is stale, still separate
    assert sum(counts.values()) == 2
