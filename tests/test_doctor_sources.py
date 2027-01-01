from __future__ import annotations

import dataclasses
import hashlib
import sqlite3

import httpx
import pytest

import app.doctor as doctor_mod
from app.config import SourceConfig
from app.doctor import run_doctor
from app.sources import FeedError
from conftest import make_legacy_v2_db


class FakeBot:
    async def get_me(self):
        class Me:
            id = 123456
            username = "test_bot"
        return Me()

    async def get_chat(self, chat_id: str):
        class Chat:
            type = "channel"
            title = "Test Channel"
            username = "testchannel"
        return Chat()

    async def get_chat_member(self, chat_id: str, user_id: int):
        class Member:
            status = "administrator"
        return Member()


class FakeLLM:
    async def probe(self, target):
        return True, "pong"


@pytest.mark.asyncio
async def test_doctor_checks_sources_method_aware_with_per_source_timeout(repo, settings, monkeypatch):
    ok_src = SourceConfig(
        id="custom_feed", name="Custom Feed", url="https://custom.test/feed",
        weight=0.8, enabled=True, timeout_seconds=7.5, fetch_method="rss",
    )
    fail_src = SourceConfig(
        id="broken_feed", name="Broken Feed", url="https://broken.test/feed",
        weight=0.8, enabled=True, timeout_seconds=0, fetch_method="atom",
    )
    inactive = SourceConfig(
        id="stale_inactive", name="Stale Inactive", url="https://stale.test/feed",
        weight=0.7, enabled=False, fetch_method="rss",
    )
    unsupported = SourceConfig(
        id="js_only", name="JS Only", url="https://js.test/changelog",
        weight=0.7, enabled=True, fetch_method="html_custom",
        disabled_reason="نیازمند آداپتور اختصاصی است",
    )
    test_settings = dataclasses.replace(
        settings,
        sources=(ok_src, fail_src, inactive, unsupported),
        request_timeout_seconds=25.0,
    )
    seen: dict[str, float] = {}

    async def fake_fetch(client, src, *, timeout=25.0, max_summary_chars=1400, **kwargs):
        seen[src.id] = timeout
        if src.id == "broken_feed":
            raise FeedError("HTTP 503")
        return [], 0

    monkeypatch.setattr(doctor_mod, "fetch_feed", fake_fetch)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
        results = await run_doctor(
            test_settings, repo=repo, bot=FakeBot(), llm=FakeLLM(), client=client
        )

    by_key = {r.key: r for r in results}
    # Unsupported source is never fetched; reported skipped with its adapter reason.
    assert "js_only" not in seen
    assert by_key["feed:js_only"].skipped is True
    assert by_key["feed:js_only"].ok is True
    assert "آداپتور" in by_key["feed:js_only"].detail
    # Configured-disabled source is skipped without fetching.
    assert "stale_inactive" not in seen
    assert by_key["feed:stale_inactive"].skipped is True
    # Enabled sources use their own timeout override or global fallback.
    assert seen["custom_feed"] == 7.5
    assert seen["broken_feed"] == 25.0
    assert by_key["feed:custom_feed"].ok is True
    assert by_key["feed:broken_feed"].ok is False
    assert "HTTP 503" in by_key["feed:broken_feed"].detail
    # Database integrity check still reports ok.
    assert by_key["database"].ok is True


@pytest.mark.asyncio
async def test_doctor_skips_unconfigured_optional_bits_and_reports_disabled_imagegen(repo, settings):
    test_settings = dataclasses.replace(
        settings,
        sources=(),
        image_gen=dataclasses.replace(settings.image_gen, enabled=False, disabled_reason="کلید تنظیم نشده"),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
        results = await run_doctor(
            test_settings, repo=repo, bot=FakeBot(), llm=FakeLLM(), client=client
        )
    by_key = {r.key: r for r in results}
    assert by_key["imagegen"].skipped is True and "کلید تنظیم نشده" in by_key["imagegen"].detail
    assert not any(k.startswith("feed:") for k in by_key)


@pytest.mark.asyncio
async def test_doctor_missing_db_is_reported_without_creating_files(tmp_path, settings):
    db_path = tmp_path / "missing-data" / "bot.sqlite3"
    log_dir = tmp_path / "logs-not-created"
    test_settings = dataclasses.replace(
        settings, db_path=db_path, log_dir=log_dir, sources=(),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
        results = await run_doctor(
            test_settings, bot=FakeBot(), llm=FakeLLM(), client=client
        )
    by_key = {r.key: r for r in results}
    assert by_key["database"].ok is False
    assert "پیدا نشد" in by_key["database"].detail
    assert not db_path.exists()
    assert not db_path.parent.exists()
    assert not log_dir.exists()


@pytest.mark.asyncio
async def test_doctor_existing_legacy_db_is_read_only_and_untouched(tmp_path, settings):
    db_path = make_legacy_v2_db(
        tmp_path / "data" / "bot.sqlite3",
        source_rows=[{
            "id": "legacy_source", "url": "https://legacy.test/feed",
            "last_ok_at": 1_700_000_123, "last_error": "old https://x.test/f?token=OLDTOKEN",
        }],
        item_rows=[{"url": "https://legacy.test/news/1"}],
    )
    log_dir = tmp_path / "logs-not-created"
    test_settings = dataclasses.replace(
        settings, db_path=db_path, log_dir=log_dir, sources=(),
    )
    before_bytes = db_path.read_bytes()
    before_hash = hashlib.sha256(before_bytes).hexdigest()
    before_mtime = db_path.stat().st_mtime_ns
    before_data_files = sorted(p.name for p in db_path.parent.iterdir())

    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
        results = await run_doctor(
            test_settings, bot=FakeBot(), llm=FakeLLM(), client=client
        )

    by_key = {r.key: r for r in results}
    assert by_key["database"].ok is True
    assert "integrity=ok" in by_key["database"].detail
    assert db_path.read_bytes() == before_bytes
    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before_hash
    assert db_path.stat().st_mtime_ns == before_mtime
    assert sorted(p.name for p in db_path.parent.iterdir()) == before_data_files
    assert not (db_path.parent / "bot.sqlite3-wal").exists()
    assert not (db_path.parent / "bot.sqlite3-shm").exists()
    assert not log_dir.exists()
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        cols = {r[1] for r in conn.execute("PRAGMA table_info(items)")}
        assert "next_attempt_at" not in cols
    finally:
        conn.close()


@pytest.mark.asyncio
async def test_doctor_sanitizes_secret_values_and_url_tokens(repo, settings, monkeypatch):
    source = SourceConfig(
        id="leaky_feed", name="Leaky Feed", url="https://leaky.test/feed",
        weight=0.8, enabled=True, fetch_method="rss",
    )
    test_settings = dataclasses.replace(settings, sources=(source,))
    bot_token = test_settings.bot_token
    api_key = test_settings.chain[0].api_key

    async def leaky_fetch(client, src, **kwargs):
        raise FeedError(f"failed {src.url}?api_key={api_key} token=FEEDSECRET")

    class LeakyLLM:
        async def probe(self, target):
            return False, f"denied for {api_key} with {bot_token}"

    monkeypatch.setattr(doctor_mod, "fetch_feed", leaky_fetch)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
        results = await run_doctor(
            test_settings, repo=repo, bot=FakeBot(), llm=LeakyLLM(), client=client
        )
    report = doctor_mod.format_report(results)
    assert bot_token not in report
    assert api_key not in report
    assert "FEEDSECRET" not in report
    assert "***REDACTED***" in report
    by_key = {r.key: r for r in results}
    assert by_key["feed:leaky_feed"].ok is False
