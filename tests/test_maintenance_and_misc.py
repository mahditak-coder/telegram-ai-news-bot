from __future__ import annotations

import dataclasses
import os
import sqlite3
import subprocess
import tarfile

import httpx
import pytest

from app.config import SourceConfig, load_settings
from app.health import ping_healthcheck
from app.images import extract_og_image, fetch_og_image, prepare_image
from app.repository import Status
from app.sources import FeedError, ImageError, download_image, fetch_feed
from app.timeutil import now_ts
from conftest import ROOT, insert_item


def test_cleanup_old_items_only_deletes_old_rejected_and_stale_with_relations(repo):
    now = 1_800_000_000
    old_rej = insert_item(repo, url="https://example.com/old-rej", title="Old rejected AI story",
                          published_at=now - 31 * 86400, fetched_at=now)
    repo.reject_item(old_rej, 1, "rejected_by_admin", cooldown_until=now + 86400, now=now)
    repo.add_item_source(old_rej, source_id="other", source_name="Other", url="https://other.test/x",
                         title="Old rejected AI story", weight=0.8, now=now)

    old_stale = insert_item(repo, url="https://example.com/old-stale", title="Old stale AI story",
                            published_at=now - 40 * 86400, fetched_at=now)
    repo.update_fields(old_stale, {"status": Status.STALE.value}, now=now)

    new_rej = insert_item(repo, url="https://example.com/new-rej", title="New rejected AI story",
                          published_at=now - 5 * 86400, fetched_at=now)
    repo.reject_item(new_rej, 1, "rejected_by_admin", cooldown_until=now + 86400, now=now)

    old_pending = insert_item(repo, url="https://example.com/old-pending", title="Old pending AI story",
                              published_at=now - 60 * 86400, fetched_at=now)
    repo.update_fields(old_pending, {"status": Status.PENDING_REVIEW.value}, now=now)

    removed = repo.cleanup_old_items(now=now, retention_days=30)
    assert removed == 2
    assert repo.get_item(old_rej) is None
    assert repo.get_item(old_stale) is None
    assert repo.item_sources(old_rej) == []
    assert repo.get_item(new_rej) is not None
    assert repo.get_item(old_pending) is not None


def test_daily_counter_tracks_local_day_and_rolls_over(repo):
    now = 1_800_000_000
    assert repo.get_daily_counter("llm_requests", now=now, tz_name="Asia/Tehran") == 0
    assert repo.bump_daily_counter("llm_requests", now=now, tz_name="Asia/Tehran") == 1
    assert repo.bump_daily_counter("llm_requests", now=now, tz_name="Asia/Tehran") == 2
    assert repo.get_daily_counter("llm_requests", now=now, tz_name="Asia/Tehran") == 2
    assert repo.get_daily_counter("llm_requests", now=now + 2 * 86400, tz_name="Asia/Tehran") == 0


@pytest.mark.asyncio
async def test_healthcheck_ping_only_runs_when_url_configured(settings):
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, text="OK")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        empty = dataclasses.replace(settings, healthcheck_ping_url="")
        assert await ping_healthcheck(empty, client) is False
        assert requests == []

        bad_scheme = dataclasses.replace(settings, healthcheck_ping_url="ftp://hc.test/ping")
        assert await ping_healthcheck(bad_scheme, client) is False
        assert requests == []

        configured = dataclasses.replace(
            settings, healthcheck_ping_url="https://hc.test/ping/secret-token-123456"
        )
        assert await ping_healthcheck(configured, client) is True
        assert len(requests) == 1
        assert requests[0].url.path == "/ping/secret-token-123456"
    finally:
        await client.aclose()


def test_extract_og_image_handles_relative_and_rejects_non_http():
    html = (
        '<html><head><meta content="/img/cover.jpg?x=1&amp;y=2" property="og:image"></head>'
        "<body>full article text</body></html>"
    )
    assert extract_og_image(html, "https://news.test/story/1") == "https://news.test/img/cover.jpg?x=1&y=2"
    assert extract_og_image('<meta name="og:image" content="//cdn.test/a.png">', "https://news.test/x") == "https://cdn.test/a.png"
    assert extract_og_image('<meta property="og:image" content="javascript:alert(1)">', "https://news.test/x") is None
    assert extract_og_image("<html><body>no meta</body></html>", "https://news.test/x") is None


class FakeImageRepo:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def set_image(self, item_id, *, data, mime, source, ai=False, now=None):
        self.calls.append((item_id, data, mime, source, ai))


@pytest.mark.asyncio
async def test_og_image_fallback_only_for_important_items_and_never_stores_page_text(settings):
    seen_urls: list[str] = []
    jpeg = b"\xff\xd8\xff\xe0" + b"fake-jpeg-data" * 4

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if str(request.url) == "https://news.test/article":
            return httpx.Response(
                200,
                text=(
                    "<html><head>"
                    '<meta property="og:image" content="/cover.jpg">'
                    "</head><body>SECRET FULL PAGE TEXT</body></html>"
                ),
                headers={"content-type": "text/html"},
            )
        if str(request.url) == "https://news.test/cover.jpg":
            return httpx.Response(200, content=jpeg, headers={"content-type": "image/jpeg"})
        return httpx.Response(404)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    test_settings = dataclasses.replace(
        settings, images_enabled=True, image_og_enabled=True, image_og_min_score=7.0,
        image_og_timeout_seconds=2.0, image_max_bytes=1000,
    )
    try:
        important = {"id": 1, "url": "https://news.test/article", "score": 8.0, "urgent": False,
                     "image_url": None, "image_bytes": None, "title_fa": "خبر مهم"}
        repo1 = FakeImageRepo()
        source = await prepare_image(repo1, test_settings, important, client)
        assert source == "og"
        assert repo1.calls == [(1, jpeg, "image/jpeg", "og", False)]
        assert all(b"SECRET FULL PAGE TEXT" not in call[1] for call in repo1.calls)

        seen_urls.clear()
        unimportant = {"id": 2, "url": "https://news.test/article", "score": 5.0, "urgent": False,
                       "image_url": None, "image_bytes": None, "title_fa": "خبر کم‌اهمیت"}
        repo2 = FakeImageRepo()
        assert await prepare_image(repo2, test_settings, unimportant, client) is None
        assert seen_urls == []  # no page fetch for unimportant items
        assert repo2.calls == []
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_fetch_feed_retries_transient_429_then_parses(monkeypatch):
    calls = {"n": 0}
    rss = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Test</title>
<item><title>OpenAI ships a new model</title><link>https://news.test/a</link>
<description>Summary text</description><pubDate>Wed, 31 Dec 2026 10:00:00 GMT</pubDate></item>
</channel></rss>"""

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="rate limited")
        return httpx.Response(200, content=rss, headers={"content-type": "application/rss+xml"})

    async def fake_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr("app.sources.asyncio.sleep", fake_sleep)
    src = SourceConfig(id="gnews", name="Google News", url="https://news.google.com/rss/search?q=test", weight=0.8)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        items, entries = await fetch_feed(client, src, timeout=5)
    finally:
        await client.aclose()
    assert calls["n"] == 2
    assert entries == 1 and len(items) == 1
    assert items[0].title == "OpenAI ships a new model"


def test_optional_providers_enabled_when_keys_exist_and_healthcheck_setting(settings):
    env = {
        "TELEGRAM_BOT_TOKEN": "123456:TEST-SECRET-TOKEN",
        "ADMIN_USER_ID": "123456",
        "CHANNEL_ID": "@testchannel",
        "OPENAI_COMPATIBLE_BASE_URL": "https://llm.test/v1",
        "OPENAI_COMPATIBLE_API_KEY": "sk-test-secret-key-123456",
        "OPENAI_COMPATIBLE_MODELS": "test-model-1",
        "OPENROUTER_API_KEY": "sk-or-test-123456",
        "GROQ_API_KEY": "gsk-test-123456",
        "GEMINI_API_KEY": "AIza-test-123456",
        "HEALTHCHECK_PING_URL": "https://hc.test/ping/secret-123456",
    }
    s = load_settings(base_dir=ROOT, env=env)
    ids = [p.id for p in s.chain]
    assert ids == ["subq", "openrouter", "groq", "gemini"]
    models = {p.id: p.models for p in s.chain}
    assert models["openrouter"] == ("openai/gpt-4o-mini", "google/gemini-2.5-flash")
    assert models["groq"] == ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")
    assert models["gemini"] == ("gemini-2.5-flash", "gemini-2.0-flash")
    assert s.skipped_providers == ()
    assert s.healthcheck_ping_url == "https://hc.test/ping/secret-123456"
    assert "https://hc.test/ping/secret-123456" in s.secrets()


def test_backup_script_archives_env_config_and_sqlite_snapshot(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("TELEGRAM_BOT_TOKEN=fake-secret\n", encoding="utf-8")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("app:\n  name: test\n", encoding="utf-8")
    db_file = tmp_path / "bot.sqlite3"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, title TEXT)")
    conn.execute("INSERT INTO items(title) VALUES ('backup test row')")
    conn.commit()
    conn.close()

    dest = tmp_path / "backups"
    env = {
        **os.environ,
        "ENV_FILE": str(env_file),
        "CONFIG_FILE": str(config_file),
        "DB_FILE": str(db_file),
    }
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "backup.sh"), str(dest)],
        env=env, capture_output=True, text=True, check=True,
    )
    archive = result.stdout.strip().splitlines()[-1]
    assert os.path.isfile(archive)
    assert oct(os.stat(archive).st_mode & 0o777) == "0o600"
    with tarfile.open(archive, "r:gz") as tf:
        names = set(tf.getnames())
        assert {".env", "config.yaml", "bot.sqlite3"} <= names
        extracted = tmp_path / "restored.sqlite3"
        extracted.write_bytes(tf.extractfile("bot.sqlite3").read())
    conn2 = sqlite3.connect(extracted)
    try:
        assert conn2.execute("SELECT title FROM items").fetchone()[0] == "backup test row"
    finally:
        conn2.close()


@pytest.mark.asyncio
async def test_fetch_feed_rejects_oversized_response():
    rss = (
        b'<?xml version="1.0"?><rss version="2.0"><channel><title>T</title>'
        + b"x" * 500
        + b"</channel></rss>"
    )
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, content=rss)

    src = SourceConfig(id="big", name="Big", url="https://big.test/feed", weight=0.9)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(FeedError, match="too large"):
            await fetch_feed(client, src, timeout=5, max_feed_bytes=200)
    finally:
        await client.aclose()
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_fetch_feed_parses_once(monkeypatch):
    import feedparser

    calls = {"n": 0}
    original_parse = feedparser.parse

    def counting_parse(*args, **kwargs):
        calls["n"] += 1
        return original_parse(*args, **kwargs)

    monkeypatch.setattr("app.sources.feedparser.parse", counting_parse)
    rss = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Test</title>
<item><title>OpenAI ships a new model</title><link>https://news.test/a</link>
<description>Summary text</description><pubDate>Wed, 31 Dec 2026 10:00:00 GMT</pubDate></item>
</channel></rss>"""
    src = SourceConfig(id="src", name="Source", url="https://news.test/feed", weight=0.9)
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(200, content=rss)))
    try:
        items, entries = await fetch_feed(client, src, timeout=5)
    finally:
        await client.aclose()
    assert entries == 1 and len(items) == 1
    assert calls["n"] == 1


@pytest.mark.asyncio
async def test_ssrf_blocks_private_hosts_and_redirect_hops(monkeypatch):
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
        return httpx.Response(200, content=b"\xff\xd8\xff\xe0fake-jpeg")

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        for url in (
            "http://127.0.0.1/x.jpg",
            "http://169.254.169.254/latest/meta-data",
            "http://[::1]/x.jpg",
            "http://localhost/x.jpg",
        ):
            with pytest.raises(ImageError):
                await download_image(client, url)
        assert seen_urls == []

        async def private_dns(host: str, port: int) -> list[str]:
            return ["10.0.0.5"]

        monkeypatch.setattr("app.sources._resolve_host_ips", private_dns)
        with pytest.raises(ImageError):
            await download_image(client, "https://internal.example/x.jpg")
        assert seen_urls == []

        async def public_dns(host: str, port: int) -> list[str]:
            return ["93.184.216.34"]

        monkeypatch.setattr("app.sources._resolve_host_ips", public_dns)
        with pytest.raises(ImageError):
            await download_image(client, "https://public.test/redirect")
        assert seen_urls == ["https://public.test/redirect"]

        seen_urls.clear()
        with pytest.raises(FeedError):
            await fetch_feed(
                client,
                SourceConfig(id="r", name="R", url="https://public.test/redirect", weight=0.9),
                timeout=2,
            )
        assert seen_urls == ["https://public.test/redirect"]

        seen_urls.clear()
        assert await fetch_og_image(client, "http://127.0.0.1/page") is None
        assert seen_urls == []
        with pytest.raises(FeedError):
            await fetch_feed(
                client,
                SourceConfig(id="p", name="P", url="http://10.0.0.1/feed", weight=0.9),
                timeout=2,
            )
        assert seen_urls == []
    finally:
        await client.aclose()


def test_database_migrates_v1_schema_preserving_rows(tmp_path):
    from app.db import Database, SCHEMA

    # Emulate a genuine v1 database: no v2 review-delivery columns and no v3
    # source-metadata/authority columns exist yet.
    old_schema = SCHEMA
    for fragment in (
        "    review_sending_at INTEGER,\n",
        "    review_next_attempt_at INTEGER,\n",
        "    review_attempts INTEGER NOT NULL DEFAULT 0,\n",
        "    next_attempt_at INTEGER,\n",
        "    source_type TEXT NOT NULL DEFAULT 'media',\n",
        "    source_priority INTEGER NOT NULL DEFAULT 2,\n",
        "    editorial_priority INTEGER NOT NULL DEFAULT 2,\n",
        "    topics TEXT NOT NULL DEFAULT '',\n",
        "    platform TEXT NOT NULL DEFAULT '',\n",
        "    fetch_method TEXT NOT NULL DEFAULT 'rss',\n",
        "    interval_minutes INTEGER NOT NULL DEFAULT 0,\n",
        "    timeout_seconds REAL NOT NULL DEFAULT 0,\n",
        "    options_json TEXT NOT NULL DEFAULT '{}',\n",
        "    notes TEXT NOT NULL DEFAULT '',\n",
        "    in_config INTEGER NOT NULL DEFAULT 1,\n",
        "    removed_at INTEGER\n",
    ):
        old_schema = old_schema.replace(fragment, "")
    # The last v1 column of `sources` must not keep a trailing comma.
    old_schema = old_schema.replace(
        "    updated_at INTEGER NOT NULL,\n);",
        "    updated_at INTEGER NOT NULL\n);",
    )
    db_file = tmp_path / "old.sqlite3"
    conn = sqlite3.connect(db_file)
    conn.executescript(old_schema)
    conn.execute("PRAGMA user_version = 1")
    conn.execute(
        "INSERT INTO items(source_id, source_name, url, canonical_url, title, title_norm, "
        "published_at, fetched_at, created_at, updated_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
        ("s", "S", "https://example.com/a", "https://example.com/a", "Old title", "old title", 1, 1, 1, 1),
    )
    conn.execute(
        "INSERT INTO sources(id, name, url, weight, category, language, enabled, updated_at) "
        "VALUES(?,?,?,?,?,?,?,?)",
        ("legacy", "Legacy Source", "https://example.com/feed", 0.8, "world", "en", 1, 1),
    )
    conn.commit()
    conn.close()
    db = Database(db_file)
    try:
        assert int(db.query_one("PRAGMA user_version")[0]) == 4
        item_cols = {str(r[1]) for r in db.query_all("PRAGMA table_info(items)")}
        assert {
            "review_sending_at", "review_next_attempt_at", "review_attempts",
            "source_type", "source_priority", "next_attempt_at",
        } <= item_cols
        item_indexes = {str(r[1]) for r in db.query_all("PRAGMA index_list(items)")}
        assert "idx_items_next_attempt" in item_indexes
        source_cols = {str(r[1]) for r in db.query_all("PRAGMA table_info(sources)")}
        assert {
            "source_type", "editorial_priority", "topics", "platform", "fetch_method",
            "interval_minutes", "timeout_seconds", "options_json", "notes",
            "in_config", "removed_at",
        } <= source_cols
        item_source_cols = {str(r[1]) for r in db.query_all("PRAGMA table_info(item_sources)")}
        assert {"source_type", "source_priority"} <= item_source_cols
        row = db.query_one(
            "SELECT title, review_attempts, source_type, source_priority FROM items "
            "WHERE canonical_url = ?",
            ("https://example.com/a",),
        )
        assert row["title"] == "Old title" and row["review_attempts"] == 0
        assert row["source_type"] == "media" and row["source_priority"] == 2
        legacy = db.query_one("SELECT name, in_config, source_type FROM sources WHERE id='legacy'")
        assert legacy["name"] == "Legacy Source" and legacy["in_config"] == 1
        assert legacy["source_type"] == "media"
    finally:
        db.close()
