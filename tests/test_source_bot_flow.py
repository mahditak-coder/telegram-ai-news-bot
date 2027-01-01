from __future__ import annotations

import dataclasses
import os
import shutil
import sqlite3
from pathlib import Path

import pytest
import yaml
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.methods import AnswerCallbackQuery, EditMessageText, SendMessage

import app.bot as bot_mod
from app.bot import BotContext, build_router
from app.pipeline import Processor
from app.publisher import Publisher
from app.source_manager import SourceManager
from app.sources import FeedError, FeedItem, SourceProbe
from app.ui import (
    SOURCES_PAGE_SIZE,
    build_source_detail_text,
    build_source_preview_text,
    build_sources_text,
    source_detail_keyboard,
    source_preview_keyboard,
    sources_list_keyboard,
)
from app.timeutil import format_local
from conftest import ROOT
from test_bot_flow import (
    ADMIN_ID,
    CHAT,
    STRANGER,
    FakeSession,
    Sender,
    callback_update,
    text_update,
)
from test_pipeline import FakeLLM


def _callbacks(markup) -> list[str]:
    return [b.callback_data for row in markup.inline_keyboard for b in row]


def _buttons(markup):
    return [b for row in markup.inline_keyboard for b in row]


def _probe_ok(url: str) -> SourceProbe:
    return SourceProbe(
        url=url, ok=True, stage="detect", status_code=200,
        content_type="application/rss+xml", fetch_method="rss",
        adapter_supported=True, suggested_name="New Feed", feed_title="New Feed",
        items_count=2,
        sample_items=[
            {"title": "Story A", "url": "https://newblog.test/a", "published_at": 1800000000},
            {"title": "Story B", "url": "https://newblog.test/b", "published_at": 1799999000},
        ],
        latest_at=1800000000, suggested_options={},
    )


@pytest.fixture
def source_harness(repo, settings, tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    shutil.copyfile(ROOT / "config.yaml", cfg)
    s = dataclasses.replace(
        settings,
        config_path=cfg,
        db_path=tmp_path / "bot.sqlite3",
        admin_user_id=ADMIN_ID,
        channel_id="@testchannel",
        card_delay_seconds=0.0,
    )
    manager = SourceManager.from_settings(s, repo=repo)
    manager.reload_settings(sync_repo=True)
    session = FakeSession()
    bot = Bot(token="123456:TEST-SECRET-TOKEN", session=session,
              default=DefaultBotProperties(parse_mode=None))
    sender = Sender()
    publisher = Publisher(repo, s, send_post=sender)
    llm = FakeLLM(default_score=(8.0, False))
    ctx = BotContext(settings=s, repo=repo, llm=llm, publisher=publisher,
                     source_manager=manager)
    dp = Dispatcher()
    dp.include_router(build_router(ctx, bot))

    state = {"probe_ok": True, "fetch_ok": True, "fetch_calls": 0}

    async def fake_probe(client, url, *, timeout=25.0):
        if not state["probe_ok"]:
            return SourceProbe(url=url, ok=False, stage="fetch", error="HTTP 503")
        return _probe_ok(url)

    async def fake_fetch(client, source, *, timeout=25.0, max_summary_chars=1400, now=None):
        state["fetch_calls"] += 1
        if not state["fetch_ok"]:
            raise FeedError("HTTP 503")
        item = FeedItem(
            title="OpenAI ships new model", url="https://newblog.test/a",
            canonical_url="https://newblog.test/a", title_norm="openai ships new model",
            summary="summary", published_at=1800000000, image_url=None, language="en",
        )
        return [item], 1

    monkeypatch.setattr("app.source_manager.probe_source", fake_probe)
    monkeypatch.setattr("app.source_manager.fetch_feed", fake_fetch)
    return {
        "repo": repo, "settings": s, "cfg": cfg, "manager": manager, "session": session,
        "bot": bot, "dp": dp, "sender": sender, "ctx": ctx, "state": state, "llm": llm,
    }


def _yaml_sources(h) -> list[dict]:
    raw = yaml.safe_load(h["cfg"].read_text(encoding="utf-8"))
    return raw["sources"]["list"]


def _last_edit(session):
    return session.calls_of(EditMessageText)[-1]


def _last_send(session):
    return session.calls_of(SendMessage)[-1]


def _answers(session) -> list[AnswerCallbackQuery]:
    return session.calls_of(AnswerCallbackQuery)


# ---------------------------------------------------------------------------
# rendering, limits, dashboard entry
# ---------------------------------------------------------------------------
def test_source_views_escape_and_fit_telegram_limits(source_harness):
    manager = source_harness["manager"]
    rows = manager.list_sources()
    assert len(rows) == 79
    for filt in ("all", "active", "inactive", "problem"):
        page = 0
        total_pages = 1
        while page < total_pages:
            text, page, total_pages, chunk, _f = build_sources_text(manager, filt, page)
            assert len(text) <= 4096, (filt, page, len(text))
            kb = sources_list_keyboard(page, total_pages, chunk, filt)
            for data in _callbacks(kb):
                assert len(data.encode("utf-8")) <= 64, data
            page += 1
    for row in rows:
        text = build_source_detail_text(row)
        assert len(text) <= 4096, row["id"]
        for data in _callbacks(source_detail_keyboard(row)):
            assert len(data.encode("utf-8")) <= 64, data
    preview = {
        "proposal": {
            "id": "x", "name": "X", "url": "https://x.test/feed", "category": "world",
            "source_type": "media", "weight": 0.8, "editorial_priority": 3,
            "interval_minutes": 30, "fetch_method": "rss", "options": {},
        },
        "probe": _probe_ok("https://x.test/feed").__dict__,
        "can_save": True, "can_enable": True,
    }
    text = build_source_preview_text(preview)
    assert len(text) <= 4096
    for data in _callbacks(source_preview_keyboard(preview["proposal"], "abcd1234",
                                                   can_save=True, can_enable=True)):
        assert len(data.encode("utf-8")) <= 64, data


@pytest.mark.asyncio
async def test_dashboard_shows_source_management_and_filters(source_harness):
    h = source_harness
    session, dp, bot = h["session"], h["dp"], h["bot"]

    await dp.feed_update(bot, text_update(1000, "/start", message_id=1000))
    dash = _last_send(session)
    assert any("مدیریت منابع" in b.text for b in _buttons(dash.reply_markup))
    assert "ui:src:list:all:0" in _callbacks(dash.reply_markup)

    await dp.feed_update(bot, callback_update(1001, "ui:src:list:all:0", message_id=5001))
    edit = _last_edit(session)
    assert "مدیریت منابع" in edit.text
    assert "کل: ۷۹" in edit.text and "فعال: ۶۹" in edit.text and "غیرفعال: ۱۰" in edit.text
    assert "تک‌کرانچ" not in edit.text  # English name stored in catalog
    assert "TechCrunch AI" in edit.text
    assert len(edit.text) <= 4096

    await dp.feed_update(bot, callback_update(1002, "ui:src:list:inactive:0", message_id=5001))
    inactive = _last_edit(session)
    assert "فیلتر: غیرفعال" in inactive.text
    assert "bolt_blog" in inactive.text
    assert "TechCrunch AI" not in inactive.text

    await dp.feed_update(bot, callback_update(1003, "ui:src:list:active:0", message_id=5001))
    active = _last_edit(session)
    assert "فیلتر: فعال" in active.text and "TechCrunch AI" in active.text

    # Search prompt + text message shows filtered sources.
    await dp.feed_update(bot, callback_update(1004, "ui:src:search", message_id=5001))
    assert "جست‌وجوی منابع" in _last_edit(session).text
    await dp.feed_update(bot, text_update(1005, "دیجیاتو", message_id=1200))
    result = _last_send(session)
    assert "دیجیاتو" in result.text and "digiato" in result.text
    assert len(result.text) <= 4096


# ---------------------------------------------------------------------------
# add-by-URL flow: preview -> edit -> save disabled -> enable/disable -> delete
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_add_url_preview_edit_save_disable_enable_delete_flow(source_harness):
    h = source_harness
    session, dp, bot, manager, repo, cfg = (
        h["session"], h["dp"], h["bot"], h["manager"], h["repo"], h["cfg"]
    )

    await dp.feed_update(bot, callback_update(2000, "ui:src:add", message_id=5001))
    assert "افزودن منبع با URL" in _last_edit(session).text

    # Invalid URL stays in prompt mode.
    await dp.feed_update(bot, text_update(2001, "not-a-url", message_id=1200))
    assert "باید با http" in _last_send(session).text

    # Valid URL: placeholder then preview (nothing saved yet).
    config_before = cfg.read_text(encoding="utf-8")
    await dp.feed_update(bot, text_update(2002, "https://newblog.test/feed", message_id=1201))
    preview_msg = _last_edit(session)
    assert "پیش‌نمایش منبع جدید" in preview_msg.text
    assert "هنوز چیزی ذخیره یا فعال نشده" in preview_msg.text
    assert "New Feed" in preview_msg.text
    assert "fetch" not in preview_msg.text.lower() or "تست دریافت موفق" in preview_msg.text
    preview_callbacks = _callbacks(preview_msg.reply_markup)
    assert any(c.startswith("ui:src:pf:") for c in preview_callbacks)
    assert any(c.startswith("ui:src:psave:") for c in preview_callbacks)
    assert any(c.startswith("ui:src:penable:") for c in preview_callbacks)
    assert cfg.read_text(encoding="utf-8") == config_before
    # Preview now performs a real fetch-test before offering enable, while
    # still not saving or enabling anything.
    assert h["state"]["fetch_calls"] == 1
    assert "تست دریافت موفق" in preview_msg.text

    token = next(c.split(":")[3] for c in preview_callbacks if c.startswith("ui:src:pf:"))
    # Cycle category / type / trust / priority / interval inside the preview.
    await dp.feed_update(bot, callback_update(2003, f"ui:src:pf:{token}:cat", message_id=5002))
    await dp.feed_update(bot, callback_update(2004, f"ui:src:pf:{token}:trust", message_id=5002))
    await dp.feed_update(bot, callback_update(2005, f"ui:src:pf:{token}:interval", message_id=5002))
    edited = _last_edit(session)
    assert "دسته: هوش مصنوعی" in edited.text or "دسته:" in edited.text
    assert cfg.read_text(encoding="utf-8") == config_before

    # Save disabled: source persisted but inactive; preview removed.
    await dp.feed_update(bot, callback_update(2006, f"ui:src:psave:{token}", message_id=5002))
    saved_id = "new_feed"
    detail = _last_edit(session)
    assert "جزئیات منبع" in detail.text and "غیرفعال" in detail.text
    assert any("ذخیره" in (a.text or "") for a in _answers(session))
    saved = next(s for s in _yaml_sources(h) if s["id"] == saved_id)
    assert saved["enabled"] is False and saved["url"] == "https://newblog.test/feed"
    row = repo.db.query_one("SELECT enabled, in_config FROM sources WHERE id=?", (saved_id,))
    assert row["enabled"] == 0 and row["in_config"] == 1

    # Enable with failing fetch test keeps it disabled and reports failure.
    h["state"]["fetch_ok"] = False
    await dp.feed_update(bot, callback_update(2007, f"ui:src:enable:{saved_id}", message_id=5002))
    assert "تست دریافت ناموفق" in _last_edit(session).text
    assert next(s for s in _yaml_sources(h) if s["id"] == saved_id)["enabled"] is False

    # Retry with passing test enables it.
    h["state"]["fetch_ok"] = True
    await dp.feed_update(bot, callback_update(2008, f"ui:src:enable:{saved_id}", message_id=5002))
    assert "و منبع فعال شد" in _last_edit(session).text
    assert next(s for s in _yaml_sources(h) if s["id"] == saved_id)["enabled"] is True
    assert h["state"]["fetch_calls"] >= 2

    # Direct test button reports result without changing enabled state.
    await dp.feed_update(bot, callback_update(2009, f"ui:src:test:{saved_id}", message_id=5002))
    assert "تست دریافت موفق" in _last_edit(session).text

    # Disable.
    await dp.feed_update(bot, callback_update(2010, f"ui:src:disable:{saved_id}", message_id=5002))
    assert next(s for s in _yaml_sources(h) if s["id"] == saved_id)["enabled"] is False
    assert "منبع غیرفعال شد" in _last_edit(session).text

    # Delete requires confirmation; after confirm config removes it, DB keeps history.
    await dp.feed_update(bot, callback_update(2011, f"ui:src:del:{saved_id}", message_id=5002))
    confirm = _last_edit(session)
    assert "حذف منبع" in confirm.text and "تاریخچه" in confirm.text
    assert f"ui:src:delok:{saved_id}" in _callbacks(confirm.reply_markup)
    assert any(s["id"] == saved_id for s in _yaml_sources(h))

    await dp.feed_update(bot, callback_update(2012, f"ui:src:delok:{saved_id}", message_id=5002))
    assert all(s["id"] != saved_id for s in _yaml_sources(h))
    hist = repo.db.query_one("SELECT in_config, enabled, removed_at FROM sources WHERE id=?", (saved_id,))
    assert hist["in_config"] == 0 and hist["enabled"] == 0 and hist["removed_at"] is not None
    assert "مدیریت منابع" in _last_edit(session).text


@pytest.mark.asyncio
async def test_add_url_blocks_ssrf_and_duplicates_without_saving(source_harness):
    h = source_harness
    session, dp, bot, cfg = h["session"], h["dp"], h["bot"], h["cfg"]
    before = cfg.read_text(encoding="utf-8")

    await dp.feed_update(bot, callback_update(3000, "ui:src:add", message_id=5001))
    await dp.feed_update(bot, text_update(3001, "http://127.0.0.1/feed", message_id=1300))
    blocked = _last_edit(session)
    assert "آدرس رد شد" in blocked.text
    assert "ذخیره یا فعال نشد" in blocked.text
    assert cfg.read_text(encoding="utf-8") == before

    await dp.feed_update(bot, callback_update(3002, "ui:src:add", message_id=5001))
    await dp.feed_update(bot, text_update(
        3003, "https://techcrunch.com/category/artificial-intelligence/feed/", message_id=1301
    ))
    dup = _last_edit(session)
    assert "از قبل در فهرست وجود دارد" in dup.text
    assert "techcrunch_ai" in dup.text
    assert cfg.read_text(encoding="utf-8") == before

    # A URL whose fetch test failed is shown with a warning; enable is not offered.
    h["state"]["probe_ok"] = False
    await dp.feed_update(bot, callback_update(3004, "ui:src:add", message_id=5001))
    await dp.feed_update(bot, text_update(3005, "https://broken.test/feed", message_id=1302))
    failed = _last_edit(session)
    assert "فعال‌سازی ممکن نیست" in failed.text
    failed_callbacks = _callbacks(failed.reply_markup)
    assert not any(c.startswith("ui:src:penable:") for c in failed_callbacks)
    assert any(c.startswith("ui:src:psave:") for c in failed_callbacks)
    assert cfg.read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_source_detail_field_edit_cycles_and_saves(source_harness):
    h = source_harness
    session, dp, bot = h["session"], h["dp"], h["bot"]
    before = next(s for s in _yaml_sources(h) if s["id"] == "techcrunch_ai")

    await dp.feed_update(bot, callback_update(4000, "ui:src:view:techcrunch_ai", message_id=5001))
    view = _last_edit(session)
    assert "جزئیات منبع: TechCrunch AI" in view.text
    assert "techcrunch_ai" in view.text
    kb_cb = _callbacks(view.reply_markup)
    assert "ui:src:ef:techcrunch_ai:cat" in kb_cb
    assert "ui:src:ef:techcrunch_ai:type" in kb_cb
    assert "ui:src:ef:techcrunch_ai:trust" in kb_cb
    assert "ui:src:ef:techcrunch_ai:prio" in kb_cb

    await dp.feed_update(bot, callback_update(4001, "ui:src:ef:techcrunch_ai:trust", message_id=5001))
    after_trust = next(s for s in _yaml_sources(h) if s["id"] == "techcrunch_ai")
    assert after_trust["weight"] != before["weight"]
    assert after_trust["enabled"] is True  # metadata edit must not disable active source
    assert "مشخصات منبع به‌روزرسانی شد" in _last_edit(session).text

    await dp.feed_update(bot, callback_update(4002, "ui:src:ef:techcrunch_ai:prio", message_id=5001))
    after_prio = next(s for s in _yaml_sources(h) if s["id"] == "techcrunch_ai")
    assert after_prio["editorial_priority"] != before["editorial_priority"]

    await dp.feed_update(bot, callback_update(4003, "ui:src:ef:techcrunch_ai:type", message_id=5001))
    after_type = next(s for s in _yaml_sources(h) if s["id"] == "techcrunch_ai")
    assert after_type["source_type"] != before["source_type"]

    # Unknown/malformed callbacks are safely ignored (answered only).
    before_calls = len(session.calls)
    await dp.feed_update(bot, callback_update(4004, "ui:src:view:../etc", message_id=5001))
    assert len(session.calls) == before_calls + 1  # only AnswerCallbackQuery
    assert isinstance(session.calls[-1], AnswerCallbackQuery)


@pytest.mark.asyncio
async def test_non_admin_cannot_use_source_callbacks_or_add_url(source_harness):
    h = source_harness
    session, dp, bot = h["session"], h["dp"], h["bot"]
    before = len(session.calls)

    await dp.feed_update(bot, callback_update(5000, "ui:src:list:all:0", user=STRANGER, message_id=5001))
    await dp.feed_update(bot, callback_update(5001, "ui:src:add", user=STRANGER, message_id=5001))
    await dp.feed_update(bot, text_update(5002, "https://newblog.test/feed", user=STRANGER, message_id=1400))
    await dp.feed_update(bot, text_update(5003, "/start", user=STRANGER, message_id=1401))
    assert len(session.calls) == before

    # Admin still has no pending prompt from stranger's attempts; sending URL
    # as plain chat text must not trigger the add flow.
    await dp.feed_update(bot, text_update(5004, "https://newblog.test/feed", message_id=1402))
    assert len(session.calls) == before  # no editing item and no prompt -> ignored


async def _create_preview(h, update_id: int, url: str):
    session, dp, bot = h["session"], h["dp"], h["bot"]
    await dp.feed_update(bot, callback_update(update_id, "ui:src:add", message_id=5001))
    await dp.feed_update(bot, text_update(update_id + 1, url, message_id=7000 + update_id))
    edit = _last_edit(session)
    assert "پیش‌نمایش منبع جدید" in edit.text, edit.text
    callbacks = _callbacks(edit.reply_markup)
    token = next(c.split(":")[3] for c in callbacks if c.startswith("ui:src:pf:"))
    return token, edit


@pytest.mark.asyncio
async def test_source_previews_expire_and_are_capped(source_harness, monkeypatch):
    h = source_harness
    session, dp, bot = h["session"], h["dp"], h["bot"]
    clock = {"now": 1_000_000.0}
    monkeypatch.setattr(bot_mod.time, "time", lambda: clock["now"])
    monkeypatch.setattr(bot_mod, "SOURCE_PREVIEW_TTL_SECONDS", 100)
    monkeypatch.setattr(bot_mod, "SOURCE_PREVIEW_MAX_ITEMS", 2)

    t1, _ = await _create_preview(h, 6000, "https://p1.test/feed")
    clock["now"] += 1
    t2, _ = await _create_preview(h, 6010, "https://p2.test/feed")
    clock["now"] += 1
    t3, _ = await _create_preview(h, 6020, "https://p3.test/feed")

    # Adding the third preview evicted the oldest one (cap = 2).
    before = len(session.calls)
    await dp.feed_update(bot, callback_update(6030, f"ui:src:pf:{t1}:cat", message_id=5001))
    assert "منقضی شده" in (_answers(session)[-1].text or "")
    assert "مدیریت منابع" in _last_edit(session).text

    # Newer previews still work.
    second = [c for c in session.calls[before:] if isinstance(c, AnswerCallbackQuery)][-1]
    assert "منقضی شده" in (second.text or "")
    await dp.feed_update(bot, callback_update(6031, f"ui:src:pf:{t2}:trust", message_id=5001))
    assert "به‌روزرسانی شد" in (_answers(session)[-1].text or "")

    # TTL expiry uses created_at and rejects the stale preview safely.
    clock["now"] += 50
    t4, _ = await _create_preview(h, 6040, "https://p4.test/feed")
    clock["now"] += 101
    await dp.feed_update(bot, callback_update(6050, f"ui:src:pf:{t4}:cat", message_id=5001))
    assert "منقضی شده" in (_answers(session)[-1].text or "")
    assert "مدیریت منابع" in _last_edit(session).text


@pytest.mark.asyncio
async def test_source_handlers_survive_refresh_yaml_db_and_io_errors(source_harness, monkeypatch):
    h = source_harness
    session, dp, bot, repo = h["session"], h["dp"], h["bot"], h["repo"]
    manager, cfg = h["manager"], h["cfg"]
    secret = h["settings"].bot_token

    # Corrupt external YAML: refresh keeps last-known-good and handlers still work.
    good_sources = list(manager.settings.sources)
    cfg.write_text("sources: [broken: yaml", encoding="utf-8")
    os.utime(cfg, ns=(cfg.stat().st_atime_ns, cfg.stat().st_mtime_ns + 1_000_000))
    await dp.feed_update(bot, callback_update(7000, "ui:src:list:all:0", message_id=5001))
    assert "مدیریت منابع" in _last_edit(session).text
    assert manager.settings.sources == tuple(good_sources)

    # Even if refresh raises unexpectedly (e.g. monkeypatched IO failure), /start and
    # ui callbacks must keep responding.
    def explode_refresh():
        raise RuntimeError(f"io error {secret} https://err.test/?token=REFRESHSECRET")

    monkeypatch.setattr(manager, "refresh_if_changed", explode_refresh)
    sends_before = len(session.calls_of(SendMessage))
    await dp.feed_update(bot, text_update(7010, "/start", message_id=7100))
    assert len(session.calls_of(SendMessage)) > sends_before
    await dp.feed_update(bot, callback_update(7011, "ui:home", message_id=5001))
    assert "داشبورد" in _last_edit(session).text or "پنل" in _last_edit(session).text
    combined = "\n".join(
        (getattr(c, "text", None) or "") for c in session.calls
    )
    assert secret not in combined and "REFRESHSECRET" not in combined

    # SQLite lock/error inside an rv callback is answered safely.
    def explode_get_item(item_id):
        raise sqlite3.OperationalError(f"database is locked {secret} token=DBSECRET")

    monkeypatch.setattr(repo, "get_item", explode_get_item)
    await dp.feed_update(bot, callback_update(7020, "rv:approve:1:1", message_id=5002))
    last_answer = _answers(session)[-1]
    assert last_answer.show_alert is True
    assert "خطای موقت" in (last_answer.text or "")
    assert secret not in (last_answer.text or "") and "DBSECRET" not in (last_answer.text or "")

    # SQLite/YAML error inside ui:* callback is answered safely.
    def explode_list_sources(*args, **kwargs):
        raise sqlite3.OperationalError(f"database is locked {secret} https://x.test/?token=UISECRET")

    monkeypatch.setattr(manager, "list_sources", explode_list_sources)
    await dp.feed_update(bot, callback_update(7021, "ui:src:list:all:0", message_id=5002))
    last_answer = _answers(session)[-1]
    assert last_answer.show_alert is True
    assert "خطای موقت" in (last_answer.text or "")
    assert secret not in (last_answer.text or "") and "UISECRET" not in (last_answer.text or "")

    # Error inside on_admin_text replies safely instead of crashing polling.
    def explode_editing(chat_id):
        raise sqlite3.OperationalError(f"database is locked {secret} token=TEXTSECRET")

    monkeypatch.setattr(repo, "get_editing_item", explode_editing)
    await dp.feed_update(bot, text_update(7030, "plain text", message_id=7200))
    last_send = _last_send(session)
    assert "خطای موقت" in (last_send.text or "")
    assert secret not in (last_send.text or "") and "TEXTSECRET" not in (last_send.text or "")


@pytest.mark.asyncio
async def test_add_url_blocks_credentials_ipv6_and_private_dns(source_harness, monkeypatch):
    h = source_harness
    session, dp, bot, cfg = h["session"], h["dp"], h["bot"], h["cfg"]
    before = cfg.read_text(encoding="utf-8")

    for update_id, url in (
        (7100, "https://user:supersecret@newblog.test/feed"),
        (7110, "http://[::1]/feed"),
        (7120, "file:///etc/passwd"),
    ):
        await dp.feed_update(bot, callback_update(update_id, "ui:src:add", message_id=5001))
        await dp.feed_update(bot, text_update(update_id + 1, url, message_id=8000 + update_id))
        if url.startswith("file://"):
            reply = _last_send(session)
            assert "باید با http" in reply.text
            assert "supersecret" not in reply.text
        else:
            edit = _last_edit(session)
            assert "آدرس رد شد" in edit.text
            assert "ذخیره یا فعال نشد" in edit.text
            assert "supersecret" not in edit.text
        assert cfg.read_text(encoding="utf-8") == before

    async def private_dns(host: str, port: int) -> list[str]:
        return ["10.0.0.5"]

    monkeypatch.setattr("app.sources._resolve_host_ips", private_dns)
    await dp.feed_update(bot, callback_update(7130, "ui:src:add", message_id=5001))
    await dp.feed_update(bot, text_update(7131, "https://private-dns.test/feed", message_id=8101))
    blocked = _last_edit(session)
    assert "آدرس رد شد" in blocked.text and "ذخیره یا فعال نشد" in blocked.text
    assert cfg.read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_add_url_preview_fetch_failure_disables_enable_offer(source_harness):
    h = source_harness
    session, dp, bot, cfg = h["session"], h["dp"], h["bot"], h["cfg"]
    before = cfg.read_text(encoding="utf-8")
    h["state"]["probe_ok"] = True
    h["state"]["fetch_ok"] = False

    token, preview = await _create_preview(h, 7200, "https://fetchfail.test/feed")
    assert "فعال‌سازی ممکن نیست" in preview.text
    callbacks = _callbacks(preview.reply_markup)
    assert not any(c.startswith("ui:src:penable:") for c in callbacks)
    assert any(c.startswith("ui:src:psave:") for c in callbacks)
    assert h["state"]["fetch_calls"] == 1
    assert cfg.read_text(encoding="utf-8") == before

    # Even a forged/replayed callback cannot enable a preview whose real fetch failed.
    await dp.feed_update(bot, callback_update(7205, f"ui:src:penable:{token}", message_id=5001))
    assert "هنوز تست موفق" in (_answers(session)[-1].text or "")
    assert cfg.read_text(encoding="utf-8") == before
    assert h["state"]["fetch_calls"] == 1


@pytest.mark.asyncio
async def test_source_detail_and_preview_use_settings_timezone_and_redact_secrets(source_harness):
    h = source_harness
    session, dp, bot, repo, manager, cfg = (
        h["session"], h["dp"], h["bot"], h["repo"], h["manager"], h["cfg"]
    )
    secret = h["settings"].bot_token
    ok_ts = 1_700_000_000
    repo.record_source_success("techcrunch_ai", 4, now=ok_ts)
    repo.record_source_failure(
        "techcrunch_ai", f"failed {secret} https://err.test/feed?token=STOREDSECRET", now=ok_ts + 60
    )

    # Apply a custom live timezone through the external-source refresh path so the
    # bot closure receives the new Settings object.
    manager.settings = dataclasses.replace(manager.settings, timezone="America/New_York")
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    entry = next(s for s in raw["sources"]["list"] if s["id"] == "techcrunch_ai")
    entry["notes"] = "timezone test"
    cfg.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    os.utime(cfg, ns=(cfg.stat().st_atime_ns, cfg.stat().st_mtime_ns + 1_000_000))

    await dp.feed_update(bot, callback_update(7300, "ui:src:view:techcrunch_ai", message_id=5001))
    detail = _last_edit(session)
    expected_local = format_local(ok_ts, "America/New_York")
    tehran_local = format_local(ok_ts, "Asia/Tehran")
    assert expected_local != tehran_local
    assert expected_local in detail.text
    assert tehran_local not in detail.text
    assert secret not in detail.text
    assert "STOREDSECRET" not in detail.text
    assert "REDACTED" in detail.text

    # The preview view also formats latest_at with the live timezone.
    token, preview = await _create_preview(h, 7310, "https://tz.test/feed")
    expected_preview = format_local(1800000000, "America/New_York")
    assert expected_preview in preview.text
