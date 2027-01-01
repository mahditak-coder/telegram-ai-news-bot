from __future__ import annotations

import dataclasses
import hashlib
import os
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
import yaml

from app.config import (
    SOURCE_CATEGORIES,
    SOURCE_TYPES,
    SUPPORTED_FETCH_METHODS,
    _parse_source_entry,
    is_unverified_source,
    load_settings,
    source_authority,
    source_method_supported,
    source_type_rank,
)
from app.db import Database
from app.dedup import normalize_url
from app.repository import Repository
from app.source_manager import (
    SourceManager,
    SourceValidationError,
    entry_from_source,
    normalize_entry,
)
import app.source_manager as source_manager_mod
from app.sources import FeedError, FeedItem, SourceProbe
from app.timeutil import now_ts
from conftest import ROOT, TEST_ENV, insert_item


SEED_IDS = (
    "techcrunch_ai", "verge_ai", "arstechnica_ai", "wired_ai", "the_decoder",
    "marktechpost", "mittr_ai", "github_trending", "hackernews", "producthunt",
    "huggingface_blog", "havoptic",
    "openai_codex", "claude_code", "cursor_changelog", "gemini_cli", "opencode",
    "copilot_changelog", "cline", "aider_releases", "lovable_blog", "bolt_blog",
    "replit_changelog", "v0_changelog", "flutterflow_blog", "unity_blog",
    "unreal_feed", "godot_blog", "comfyui_releases", "elevenlabs_blog", "runway_blog",
)

ADAPTER_NEEDED = (
    "bolt_blog", "replit_changelog", "v0_changelog", "flutterflow_blog",
    "elevenlabs_changelog", "runway_blog", "unreal_feed", "windsurf_changelog",
    "anthropic_news",
)


def _copy_config(tmp_path) -> tuple[Path, object]:
    cfg = tmp_path / "config.yaml"
    shutil.copyfile(ROOT / "config.yaml", cfg)
    s = load_settings(base_dir=ROOT, env=TEST_ENV)
    s = dataclasses.replace(
        s,
        config_path=cfg,
        db_path=tmp_path / "test.sqlite3",
        log_dir=tmp_path / "logs",
        prompts_dir=ROOT / "prompts",
        request_timeout_seconds=3.0,
    )
    return cfg, s


@pytest.fixture
def manager_env(tmp_path, repo):
    cfg, s = _copy_config(tmp_path)
    manager = SourceManager.from_settings(s, repo=repo)
    manager.reload_settings(sync_repo=True)
    return manager, cfg, repo


def _entry(**overrides):
    data = {
        "id": "new_feed",
        "name": "New Feed",
        "url": "https://feeds.example.test/rss.xml",
        "category": "world",
        "language": "en",
        "weight": 0.8,
        "source_type": "specialist",
        "editorial_priority": 3,
        "fetch_method": "rss",
        "interval_minutes": 30,
    }
    data.update(overrides)
    return data


# ---------------------------------------------------------------------------
# config taxonomy / catalog
# ---------------------------------------------------------------------------
def test_catalog_size_taxonomy_uniqueness_and_seed_coverage(settings):
    sources = list(settings.sources)
    assert 60 <= len(sources) <= 80
    ids = [s.id for s in sources]
    assert len(ids) == len(set(ids))

    urls = [normalize_url(s.url) for s in sources]
    assert len(urls) == len(set(urls)), "duplicate source URLs in catalog"

    for src in sources:
        assert src.category in SOURCE_CATEGORIES, src.id
        assert src.source_type in SOURCE_TYPES, src.id
        assert src.fetch_method in SUPPORTED_FETCH_METHODS or not src.effectively_enabled(), src.id
        assert 0.0 <= src.weight <= 1.0, src.id
        assert 1 <= src.editorial_priority <= 5, src.id
        assert 0 <= src.interval_minutes <= 1440, src.id
        assert 0.0 <= src.timeout_seconds <= 120.0, src.id
        assert src.url.startswith(("http://", "https://")), src.id
        # Unsupported adapters must never be active and must have a reason.
        if src.fetch_method not in SUPPORTED_FETCH_METHODS:
            assert src.enabled is False, src.id
            assert not src.effectively_enabled(), src.id
            assert src.disabled_reason, src.id

    assert all(seed in ids for seed in SEED_IDS)
    by_id = {s.id: s for s in sources}
    for sid in ADAPTER_NEEDED:
        assert by_id[sid].enabled is False and not by_id[sid].effectively_enabled(), sid
        assert by_id[sid].disabled_reason, sid
    # Aider's Atom feed is supported but stale, so it is deliberately inactive.
    assert by_id["aider_releases"].method_supported() is True
    assert by_id["aider_releases"].effectively_enabled() is False
    # Official release sources are enabled and use real adapters.
    for sid in ("openai_codex", "claude_code", "cursor_changelog", "gemini_cli", "opencode", "cline"):
        assert by_id[sid].effectively_enabled(), sid
        assert by_id[sid].source_type == "release"
    assert by_id["github_trending"].fetch_method == "html"
    assert by_id["hf_daily_papers"].fetch_method == "json_api"
    assert any(s.fetch_method == "github_releases" and s.effectively_enabled() for s in sources)
    assert any(s.fetch_method == "atom" and s.effectively_enabled() for s in sources)
    assert any(s.fetch_method == "rss" and s.effectively_enabled() for s in sources)
    # General Iranian feeds keep keyword filters.
    for sid in ("irna", "isna"):
        assert by_id[sid].include_keywords, sid
    # No global daily cap config remains.
    assert not hasattr(settings, "daily_cap")
    assert not hasattr(settings, "urgent_breaks_cap")


@pytest.mark.parametrize("method", SUPPORTED_FETCH_METHODS)
def test_supported_methods_parse_and_enable(method):
    parsed = _parse_source_entry({
        "id": f"s_{method}", "name": "S", "url": "https://example.test/x",
        "fetch_method": method, "enabled": True,
    })
    assert parsed is not None
    assert parsed.fetch_method == method
    assert parsed.method_supported()
    assert parsed.effectively_enabled()


def test_unsupported_method_is_forced_inactive_with_reason():
    parsed = _parse_source_entry({
        "id": "js_only", "name": "JS Only", "url": "https://example.test/x",
        "fetch_method": "html_custom", "enabled": True,
    })
    assert parsed is not None
    assert parsed.enabled is False
    assert parsed.method_supported() is False
    assert parsed.disabled_reason
    assert parsed.effectively_enabled() is False
    assert not source_method_supported("browser_js")


def test_source_authority_and_unverified_rules():
    assert source_type_rank("official") > source_type_rank("release")
    assert source_type_rank("release") > source_type_rank("specialist")
    assert source_type_rank("specialist") > source_type_rank("media")
    assert source_type_rank("media") > source_type_rank("community")
    assert source_type_rank("media") > source_type_rank("aggregator")
    # Official always outranks media even with lower editorial numbers/weight.
    assert source_authority("official", 3, 0.7) > source_authority("media", 5, 0.99)
    assert source_authority("release", 4, 0.8) > source_authority("specialist", 5, 0.99)
    # Community is always unverified regardless of weight.
    assert is_unverified_source("community", 0.99, 0.5) is True
    assert is_unverified_source("aggregator", 0.4, 0.5) is True
    assert is_unverified_source("official", 0.49, 0.5) is True
    assert is_unverified_source("media", 0.5, 0.5) is False
    assert is_unverified_source("official", 0.9, 0.5) is False


def test_normalize_entry_validation_and_clamping():
    with pytest.raises(SourceValidationError):
        normalize_entry(_entry(category="invalid"))
    with pytest.raises(SourceValidationError):
        normalize_entry(_entry(source_type="invalid"))
    with pytest.raises(SourceValidationError):
        normalize_entry(_entry(url="ftp://example.test/feed"))
    with pytest.raises(SourceValidationError):
        normalize_entry(_entry(name="  "))
    with pytest.raises(SourceValidationError):
        normalize_entry(_entry(enabled=True, fetch_method="html_custom"))
    with pytest.raises(SourceValidationError):
        normalize_entry(_entry(options=["not", "a", "mapping"]))

    out = normalize_entry(_entry(
        weight=5, editorial_priority=9, interval_minutes=-3, timeout_seconds=500,
        topics="ai, dev", include_keywords="openai, ai", exclude_keywords="ads",
    ))
    assert out["weight"] == 1.0
    assert out["editorial_priority"] == 5
    assert out["interval_minutes"] == 0
    assert out["timeout_seconds"] == 120.0
    assert out["topics"] == ["ai", "dev"]
    assert out["include_keywords"] == ["openai", "ai"]
    assert out["exclude_keywords"] == ["ads"]
    assert out["enabled"] is False
    assert "disabled_reason" not in out

    unsupported = normalize_entry(_entry(fetch_method="html_custom"))
    assert unsupported["enabled"] is False
    assert unsupported["disabled_reason"]


# ---------------------------------------------------------------------------
# manager queries / preview safety
# ---------------------------------------------------------------------------
def test_manager_list_filters_search_and_health_summary(manager_env):
    manager, _cfg, _repo = manager_env
    summary = manager.health_summary()
    assert summary["total"] == len(manager.settings.sources)
    assert summary["active"] == sum(1 for s in manager.settings.sources if s.effectively_enabled())
    assert summary["inactive"] == summary["total"] - summary["active"]

    active = manager.list_sources(status_filter="active")
    inactive = manager.list_sources(status_filter="inactive")
    assert len(active) == summary["active"]
    assert len(inactive) == summary["inactive"]
    assert all(r["effectively_enabled"] for r in active)
    assert all(not r["effectively_enabled"] for r in inactive)
    assert manager.list_sources(status_filter="problem") == []

    iran = manager.list_sources(category="iran")
    assert iran and all(r["category"] == "iran" for r in iran)
    releases = manager.list_sources(source_type="release")
    assert releases and all(r["source_type"] == "release" for r in releases)
    found = manager.list_sources(search="دیجیاتو")
    assert [r["id"] for r in found] == ["digiato"]
    found_url = manager.list_sources(search="techcrunch.com")
    assert "techcrunch_ai" in [r["id"] for r in found_url]


@pytest.mark.asyncio
async def test_preview_add_blocks_ssrf_and_duplicates_without_writing(manager_env):
    manager, cfg, _repo = manager_env
    before = cfg.read_text(encoding="utf-8")

    for bad_url in (
        "http://127.0.0.1/feed",
        "http://[::1]/feed",
        "http://169.254.169.254/latest/meta-data",
        "http://localhost/feed",
        "https://user:pass@example.test/feed",
        "file:///etc/passwd",
    ):
        preview = await manager.preview_add(bad_url)
        assert preview["blocked"] is True, bad_url
        assert preview["can_save"] is False and preview["can_enable"] is False, bad_url
        assert preview["proposal"] is None, bad_url

    existing_url = "https://techcrunch.com/category/artificial-intelligence/feed/"
    preview = await manager.preview_add(existing_url)
    assert preview["blocked"] is False
    assert preview.get("duplicate_of") == "techcrunch_ai"
    assert preview["can_save"] is False and preview["can_enable"] is False
    assert cfg.read_text(encoding="utf-8") == before


@pytest.mark.asyncio
async def test_preview_add_redirect_to_private_ip_is_blocked(manager_env):
    manager, cfg, _repo = manager_env
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://127.0.0.1/internal"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        preview = await manager.preview_add("https://public-feed.test/feed", client=client)
    finally:
        await client.aclose()
    assert seen == ["https://public-feed.test/feed"]
    assert preview["blocked"] is True
    assert preview["can_save"] is False and preview["can_enable"] is False
    assert preview["probe"]["stage"] == "security"
    assert "blocked" in preview["probe"]["error"] or "رد" in preview["probe"]["error"]


# ---------------------------------------------------------------------------
# add / update / enable / remove persistence
# ---------------------------------------------------------------------------
def test_add_source_never_auto_enables_and_writes_valid_config(manager_env):
    manager, cfg, repo = manager_env
    before_count = len(manager.settings.sources)

    added = manager.add_source(_entry())
    assert added.id == "new_feed"
    assert added.enabled is False
    assert added.effectively_enabled() is False
    assert len(manager.settings.sources) == before_count + 1

    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    saved = next(s for s in raw["sources"]["list"] if s["id"] == "new_feed")
    assert saved["enabled"] is False
    assert "disabled_reason" not in saved
    assert saved["source_type"] == "specialist" and saved["editorial_priority"] == 3
    assert saved["fetch_method"] == "rss" and saved["interval_minutes"] == 30

    row = repo.db.query_one("SELECT * FROM sources WHERE id='new_feed'")
    assert row["in_config"] == 1 and row["enabled"] == 0
    assert row["source_type"] == "specialist" and row["editorial_priority"] == 3
    assert row["fetch_method"] == "rss" and row["removed_at"] is None

    # A second add cannot bypass enable without a test or reuse the same URL/id.
    with pytest.raises(SourceValidationError):
        manager.add_source(_entry(id="x", url="https://feeds.example.test/rss.xml"))
    with pytest.raises(SourceValidationError):
        manager.add_source(_entry(id="new_feed", url="https://other.example.test/rss.xml"))
    with pytest.raises(SourceValidationError):
        manager.add_source(_entry(id="enable_no_test", url="https://n.example.test/rss.xml"),
                           enable=True, tested_ok=False)
    assert manager.get("enable_no_test") is None
    with pytest.raises(SourceValidationError):
        manager.add_source(_entry(id="unsupported", url="https://u.example.test/changelog",
                                  fetch_method="html_custom"), enable=True, tested_ok=True)
    assert manager.get("unsupported") is None

    # Unsupported method can be stored only disabled with a persisted reason.
    stored = manager.add_source(_entry(
        id="unsupported_disabled", url="https://u.example.test/changelog",
        fetch_method="html_custom",
    ))
    assert stored.enabled is False and stored.disabled_reason
    raw2 = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    saved2 = next(s for s in raw2["sources"]["list"] if s["id"] == "unsupported_disabled")
    assert saved2["enabled"] is False and saved2["disabled_reason"]


def test_add_then_enable_with_passed_test_preserves_file_mode(manager_env):
    manager, cfg, _repo = manager_env
    os.chmod(cfg, 0o640)
    manager.add_source(_entry())
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o640

    with pytest.raises(SourceValidationError):
        manager.set_enabled("new_feed", True, tested_ok=False)
    assert manager.get("new_feed").enabled is False
    with pytest.raises(SourceValidationError):
        manager.update_source("new_feed", enable=True, tested_ok=False)
    assert manager.get("new_feed").enabled is False
    # Smuggling enabled:true through changes must not bypass the tested rule.
    with pytest.raises(SourceValidationError):
        manager.update_source("new_feed", changes={"enabled": True})
    assert manager.get("new_feed").enabled is False

    enabled = manager.set_enabled("new_feed", True, tested_ok=True)
    assert enabled.enabled is True and enabled.effectively_enabled() is True
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o640
    # No temp files left next to config.
    assert not [p for p in cfg.parent.iterdir() if p.name.startswith(".config.")]


def test_update_source_metadata_keeps_enabled_but_fetch_change_disables(manager_env):
    manager, cfg, _repo = manager_env

    # Metadata-only edit of an active source keeps it enabled.
    updated = manager.update_source(
        "techcrunch_ai", category="research", weight=0.9, editorial_priority=4
    )
    assert updated.category == "research"
    assert updated.weight == 0.9 and updated.editorial_priority == 4
    assert updated.enabled is True and updated.effectively_enabled() is True

    # Changing fetch parameters without a fresh successful test disables it.
    changed = manager.update_source("techcrunch_ai", url="https://techcrunch.com/new-feed/")
    assert changed.url == "https://techcrunch.com/new-feed/"
    assert changed.enabled is False and changed.effectively_enabled() is False

    # Re-enable with tested_ok, then verify id changes / duplicate URLs / bad input reject.
    manager.set_enabled("techcrunch_ai", True, tested_ok=True)
    with pytest.raises(SourceValidationError):
        manager.update_source("techcrunch_ai", changes={"id": "renamed"})
    with pytest.raises(SourceValidationError):
        manager.update_source("techcrunch_ai", url="https://www.theverge.com/rss/ai-artificial-intelligence/index.xml")
    with pytest.raises(SourceValidationError):
        manager.update_source("missing_source", category="world")
    with pytest.raises(SourceValidationError):
        manager.update_source("techcrunch_ai", category="bogus")
    assert manager.get("techcrunch_ai").category == "research"

    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    active_entry = next(s for s in raw["sources"]["list"] if s["id"] == "techcrunch_ai")
    assert active_entry["enabled"] is True
    assert active_entry["url"] == "https://techcrunch.com/new-feed/"


def test_update_unsupported_method_cannot_be_enabled(manager_env):
    manager, _cfg, _repo = manager_env
    # Aidar's Atom method is supported, so enabling after a passed test should work.
    updated = manager.update_source("aider_releases", enable=True, tested_ok=True)
    assert updated.enabled is True
    manager.set_enabled("aider_releases", False)

    # An unsupported source stays disabled even if enable is requested.
    with pytest.raises(SourceValidationError):
        manager.update_source("bolt_blog", enable=True, tested_ok=True)
    assert manager.get("bolt_blog").enabled is False


def test_remove_source_preserves_db_history_and_old_rows(manager_env):
    manager, cfg, repo = manager_env
    added = manager.add_source(_entry())
    now = now_ts()
    repo.record_source_success(added.id, 7, now=now)
    item_id = insert_item(
        repo, url="https://feeds.example.test/story", source_id=added.id,
        source_name=added.name, source_weight=added.weight,
        source_type=added.source_type, source_priority=added.editorial_priority,
    )
    repo.add_item_source(
        item_id, source_id=added.id, source_name=added.name,
        url="https://feeds.example.test/story", title="story", weight=added.weight,
        source_type=added.source_type, source_priority=added.editorial_priority,
    )

    assert manager.remove_source(added.id) is True
    assert manager.get(added.id) is None
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert all(s["id"] != added.id for s in raw["sources"]["list"])

    row = repo.db.query_one("SELECT * FROM sources WHERE id=?", (added.id,))
    assert row is not None
    assert row["in_config"] == 0 and row["enabled"] == 0
    assert row["removed_at"] is not None
    assert row["last_ok_at"] == now and row["last_entry_count"] == 7
    assert repo.get_item(item_id)["source_id"] == added.id
    assert repo.item_sources(item_id)[0]["source_id"] == added.id

    # Removing again reports False; re-adding the URL later revives the mirrored row.
    assert manager.remove_source(added.id) is False
    readded = manager.add_source(_entry())
    assert readded.id == added.id and readded.enabled is False
    row2 = repo.db.query_one("SELECT * FROM sources WHERE id=?", (added.id,))
    assert row2["in_config"] == 1 and row2["removed_at"] is None


def test_refresh_if_changed_reloads_external_edit_and_keeps_good_state_on_corrupt_yaml(manager_env):
    manager, cfg, _repo = manager_env
    assert manager.refresh_if_changed() is False

    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    entry = next(s for s in raw["sources"]["list"] if s["id"] == "techcrunch_ai")
    entry["weight"] = 0.42
    # Bump mtime explicitly (fast test filesystems may share timestamps).
    cfg.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    os.utime(cfg, ns=(cfg.stat().st_atime_ns, cfg.stat().st_mtime_ns + 1_000_000))
    assert manager.refresh_if_changed() is True
    assert manager.get("techcrunch_ai").weight == 0.42

    good_settings = manager.settings
    cfg.write_text("sources: [this is: invalid yaml", encoding="utf-8")
    os.utime(cfg, ns=(cfg.stat().st_atime_ns, cfg.stat().st_mtime_ns + 2_000_000))
    assert manager.refresh_if_changed() is False
    assert manager.settings is good_settings
    assert manager.get("techcrunch_ai") is not None


def test_direct_manager_api_rejects_unsafe_urls_without_touching_config(manager_env):
    manager, cfg, _repo = manager_env
    before = cfg.read_bytes()
    before_mtime = cfg.stat().st_mtime_ns
    bad_urls = (
        "file:///etc/passwd",
        "ftp://public.test/feed",
        "http://localhost/feed",
        "http://127.0.0.1/feed",
        "http://10.0.0.5/feed",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/feed",
        "https://user:pass@public.test/feed",
    )
    for i, url in enumerate(bad_urls):
        with pytest.raises(SourceValidationError, match="آدرس"):
            normalize_entry(_entry(id=f"norm_{i}", url=url))
        with pytest.raises(SourceValidationError, match="آدرس"):
            manager.add_source(_entry(id=f"add_{i}", url=url))
        with pytest.raises(SourceValidationError, match="آدرس"):
            manager.update_source("techcrunch_ai", url=url)
        with pytest.raises(SourceValidationError, match="آدرس"):
            manager.save_entries([_entry(id=f"save_{i}", url=url)])
        # Failed validation must never partially rewrite config or bump mtime.
        assert cfg.read_bytes() == before
        assert cfg.stat().st_mtime_ns == before_mtime


def test_save_entries_validates_whole_list_and_keeps_history(manager_env):
    manager, _cfg, repo = manager_env
    with pytest.raises(SourceValidationError):
        manager.save_entries([
            _entry(id="dup", url="https://a.example.test/rss"),
            _entry(id="dup", url="https://b.example.test/rss"),
        ])
    settings = manager.save_entries([
        _entry(id="only_one", url="https://only.example.test/rss", enabled=False),
    ])
    assert [s.id for s in settings.sources] == ["only_one"]
    # Previously configured sources stay in DB as removed history, never deleted.
    removed = repo.db.query_one("SELECT in_config, removed_at FROM sources WHERE id='techcrunch_ai'")
    assert removed is not None and removed["in_config"] == 0 and removed["removed_at"] is not None


def test_save_entries_rejects_duplicate_urls_and_noop_updates_do_not_rewrite(manager_env):
    manager, cfg, repo = manager_env
    before_bytes = cfg.read_bytes()
    before_mtime = cfg.stat().st_mtime_ns

    with pytest.raises(SourceValidationError, match="آدرس تکراری"):
        manager.save_entries([
            _entry(id="url_a", url="https://same.example.test/rss"),
            _entry(id="url_b", url="https://same.example.test/rss/"),
        ])
    assert cfg.read_bytes() == before_bytes
    assert cfg.stat().st_mtime_ns == before_mtime

    # A metadata update that changes nothing must not rewrite config or bump DB timestamps.
    src = manager.get("techcrunch_ai")
    assert src is not None
    db_before = repo.db.query_one("SELECT updated_at FROM sources WHERE id='techcrunch_ai'")["updated_at"]
    unchanged = manager.update_source("techcrunch_ai", weight=src.weight)
    assert unchanged.weight == src.weight
    assert cfg.read_bytes() == before_bytes
    assert cfg.stat().st_mtime_ns == before_mtime
    assert repo.db.query_one("SELECT updated_at FROM sources WHERE id='techcrunch_ai'")["updated_at"] == db_before

    # Saving the exact same catalog (serialized entries) is also a no-op.
    same_entries = [entry_from_source(s) for s in manager.settings.sources]
    manager.save_entries(same_entries)
    assert cfg.read_bytes() == before_bytes
    assert cfg.stat().st_mtime_ns == before_mtime

    # An enabled:true smuggled through `changes` cannot bypass the passed fetch test.
    added = manager.add_source(_entry(id="smuggle_feed", url="https://smuggle.example.test/rss"))
    assert added.enabled is False
    after_add_bytes = cfg.read_bytes()
    after_add_mtime = cfg.stat().st_mtime_ns
    with pytest.raises(SourceValidationError, match="فعال‌سازی"):
        manager.update_source("smuggle_feed", changes={"enabled": True})
    assert cfg.read_bytes() == after_add_bytes
    assert cfg.stat().st_mtime_ns == after_add_mtime
    assert manager.get("smuggle_feed").enabled is False


def test_config_lock_serializes_concurrent_process_writers(manager_env):
    _manager, cfg, _repo = manager_env
    os.chmod(cfg, 0o640)
    ready_a = cfg.parent / "ready_a"
    ready_b = cfg.parent / "ready_b"
    script = r"""
import sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from app.config import load_settings
from app.source_manager import SourceManager

root, cfg_path, prefix, ready_self, ready_other = sys.argv[1:6]
env = {
    "TELEGRAM_BOT_TOKEN": "123456:TEST-SECRET-TOKEN",
    "ADMIN_USER_ID": "123456",
    "CHANNEL_ID": "@testchannel",
    "OPENAI_COMPATIBLE_BASE_URL": "https://llm.test/v1",
    "OPENAI_COMPATIBLE_API_KEY": "sk-test-secret-key-123456",
    "OPENAI_COMPATIBLE_MODELS": "test-model-1",
    "TIMEZONE": "Asia/Tehran",
}
settings = load_settings(base_dir=root, env=env, config_file=cfg_path)
manager = SourceManager.from_settings(settings)
Path(ready_self).write_text("1")
deadline = time.time() + 10
while not Path(ready_other).exists():
    if time.time() > deadline:
        raise SystemExit("barrier timeout")
    time.sleep(0.01)
for i in range(6):
    manager.add_source({
        "id": f"{prefix}_{i}",
        "name": f"{prefix} {i}",
        "url": f"https://{prefix}-{i}.example.test/rss",
        "category": "world",
        "language": "en",
        "weight": 0.7,
        "source_type": "media",
        "editorial_priority": 2,
        "fetch_method": "rss",
    })
"""
    root = str(Path(__file__).resolve().parents[1])
    common = [sys.executable, "-c", script, root, str(cfg)]
    procs = [
        subprocess.Popen([*common, "pA", str(ready_a), str(ready_b)]),
        subprocess.Popen([*common, "pB", str(ready_b), str(ready_a)]),
    ]
    try:
        for proc in procs:
            assert proc.wait(timeout=30) == 0
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()

    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    ids = {s["id"] for s in raw["sources"]["list"]}
    for prefix in ("pa", "pb"):
        for i in range(6):
            assert f"{prefix}_{i}" in ids
    # Both processes' six additions are present, config parses, permissions are kept,
    # and no temp files remain.
    assert stat.S_IMODE(cfg.stat().st_mode) == 0o640
    leftover = [p.name for p in cfg.parent.iterdir() if p.name.startswith(".config.")]
    assert leftover == []
    lock_path = cfg.with_name(cfg.name + ".lock")
    assert lock_path.exists()
    assert stat.S_IMODE(lock_path.stat().st_mode) == 0o600


def test_db_sync_failure_rolls_back_config_and_sanitizes_errors(manager_env, monkeypatch):
    manager, cfg, repo = manager_env
    original_sync = repo.sync_sources
    before_bytes = cfg.read_bytes()
    before_settings = manager.settings
    secret = manager.settings.bot_token

    def failing_sync(*args, **kwargs):
        raise RuntimeError(f"disk full https://sync.test/feed?token=SYNCSECRET {secret}")

    monkeypatch.setattr(repo, "sync_sources", failing_sync)
    with pytest.raises(SourceValidationError) as excinfo:
        manager.add_source(_entry(id="rolled_back", url="https://rolledback.example.test/rss"))
    message = str(excinfo.value)
    assert "بازگردانی شد" in message
    assert secret not in message and "SYNCSECRET" not in message
    assert cfg.read_bytes() == before_bytes
    assert manager.settings is before_settings
    assert manager.get("rolled_back") is None
    assert manager._pending_sync is False
    assert repo.db.query_one("SELECT 1 FROM sources WHERE id='rolled_back'") is None
    assert not [p for p in cfg.parent.iterdir() if p.name.startswith(".config.")]

    # Once the DB is writable again, a fresh write succeeds and stays in sync.
    monkeypatch.setattr(repo, "sync_sources", original_sync)
    assert manager.refresh_if_changed() is False
    created = manager.add_source(_entry(id="after_recovery", url="https://recovered.example.test/rss"))
    assert created.id == "after_recovery"
    assert repo.db.query_one("SELECT in_config FROM sources WHERE id='after_recovery'")["in_config"] == 1


def test_failed_commit_rollback_preserves_preexisting_pending_sync(manager_env, monkeypatch):
    manager, cfg, repo = manager_env
    before_bytes = cfg.read_bytes()
    manager._pending_sync = True

    def failing_sync(*args, **kwargs):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(repo, "sync_sources", failing_sync)
    with pytest.raises(SourceValidationError):
        manager.add_source(_entry(id="still_pending", url="https://stillpending.example.test/rss"))
    assert manager._pending_sync is True
    assert cfg.read_bytes() == before_bytes
    assert manager.get("still_pending") is None


def test_readonly_refresh_does_not_create_lock_file(tmp_path, manager_env):
    manager, cfg, _repo = manager_env
    db_path = tmp_path / "ro_refresh.sqlite3"
    writable = Database(db_path)
    writable.close()
    ro_db = Database(db_path, readonly=True)
    try:
        ro_settings = dataclasses.replace(
            manager.settings, config_path=tmp_path / "ro-refresh.yaml", db_path=db_path,
        )
        ro_cfg = ro_settings.config_path
        ro_cfg.write_bytes(cfg.read_bytes())
        ro_manager = SourceManager.from_settings(ro_settings, repo=Repository(ro_db))
        raw = yaml.safe_load(ro_cfg.read_text(encoding="utf-8"))
        entry = next(s for s in raw["sources"]["list"] if s["id"] == "techcrunch_ai")
        entry["notes"] = "edited externally in read-only scenario"
        ro_cfg.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
        os.utime(ro_cfg, ns=(ro_cfg.stat().st_atime_ns, ro_cfg.stat().st_mtime_ns + 1_000_000))
        lock_path = ro_cfg.with_name(ro_cfg.name + ".lock")
        assert not lock_path.exists()
        assert ro_manager.refresh_if_changed() is True
        assert not lock_path.exists()
        assert ro_manager.get("techcrunch_ai").notes == "edited externally in read-only scenario"
    finally:
        ro_db.close()


def test_db_sync_and_rollback_failure_marks_pending_sync_and_retries(manager_env, monkeypatch):
    manager, cfg, repo = manager_env
    original_sync = repo.sync_sources
    original_restore = source_manager_mod._atomic_restore_config
    secret = manager.settings.bot_token

    def failing_sync(*args, **kwargs):
        raise RuntimeError(f"db locked https://sync.test/?api_key=LOCKSECRET {secret}")

    def failing_restore(*args, **kwargs):
        raise OSError("rollback exploded")

    monkeypatch.setattr(repo, "sync_sources", failing_sync)
    monkeypatch.setattr(source_manager_mod, "_atomic_restore_config", failing_restore)
    with pytest.raises(SourceValidationError) as excinfo:
        manager.add_source(_entry(id="pending_feed", url="https://pending.example.test/rss"))
    message = str(excinfo.value)
    assert "تلاش مجدد" in message
    assert secret not in message and "LOCKSECRET" not in message
    assert manager._pending_sync is True
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    assert any(s["id"] == "pending_feed" for s in raw["sources"]["list"])

    # Disk has the new config and retrying sync reconciles the DB mirror.
    monkeypatch.setattr(repo, "sync_sources", original_sync)
    monkeypatch.setattr(source_manager_mod, "_atomic_restore_config", original_restore)
    assert manager.retry_pending_sync() is True
    assert manager._pending_sync is False
    row = repo.db.query_one("SELECT in_config FROM sources WHERE id='pending_feed'")
    assert row is not None and row["in_config"] == 1
    assert manager.retry_pending_sync() is False


def test_deferred_sync_retries_on_refresh_and_readonly_manager_skips_sync(tmp_path, manager_env, monkeypatch):
    manager, cfg, repo = manager_env
    original_sync = repo.sync_sources

    # Failure during read-path reload is deferred, never crashes refresh.
    raw = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    entry = next(s for s in raw["sources"]["list"] if s["id"] == "techcrunch_ai")
    entry["notes"] = "external edit notes"

    calls = {"n": 0}

    def fail_once(*args, **kwargs):
        calls["n"] += 1
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(repo, "sync_sources", fail_once)
    cfg.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")
    os.utime(cfg, ns=(cfg.stat().st_atime_ns, cfg.stat().st_mtime_ns + 1_000_000))
    assert manager.refresh_if_changed() is True
    assert manager.get("techcrunch_ai").notes == "external edit notes"
    assert manager._pending_sync is True

    # Even with DB health errors, list_sources remains available for the UI.
    def broken_health():
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(repo, "source_health", broken_health)
    rows = manager.list_sources()
    assert len(rows) == len(manager.settings.sources)

    monkeypatch.setattr(repo, "sync_sources", original_sync)
    assert manager.refresh_if_changed() is False  # mtime matches, but pending sync retried
    assert manager._pending_sync is False
    row = repo.db.query_one("SELECT notes FROM sources WHERE id='techcrunch_ai'")
    assert row["notes"] == "external edit notes"

    # A readonly DB repository never attempts mirror writes during config writes.
    db_path = tmp_path / "readonly.sqlite3"
    writable = Database(db_path)
    writable.close()
    ro_db = Database(db_path, readonly=True)
    try:
        ro_repo = Repository(ro_db)
        ro_cfg = tmp_path / "ro-config.yaml"
        ro_cfg.write_bytes(cfg.read_bytes())
        ro_settings = dataclasses.replace(
            manager.settings, config_path=ro_cfg, db_path=db_path,
        )
        ro_manager = SourceManager.from_settings(ro_settings, repo=ro_repo)
        before_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()
        created = ro_manager.add_source(
            _entry(id="ro_source", url="https://readonly.example.test/rss")
        )
        assert created.id == "ro_source"
        assert ro_manager._pending_sync is False
        assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before_hash
        assert ro_manager.reload_settings(sync_repo=True).sources
    finally:
        ro_db.close()


@pytest.mark.asyncio
async def test_preview_add_can_enable_requires_real_fetch_success(manager_env, monkeypatch):
    manager, cfg, _repo = manager_env
    before_bytes = cfg.read_bytes()
    state = {"fetch_ok": False, "fetch_calls": 0, "probe_calls": 0}

    async def fake_probe(client, url, *, timeout=25.0):
        state["probe_calls"] += 1
        return SourceProbe(
            url=url, ok=True, stage="detect", status_code=200,
            content_type="application/rss+xml", fetch_method="rss",
            adapter_supported=True, suggested_name="New Feed", feed_title="New Feed",
            items_count=2,
            sample_items=[{"title": "A", "url": "https://newblog.test/a", "published_at": 1}],
            latest_at=1, suggested_options={},
        )

    async def fake_fetch(client, source, *, timeout=25.0, max_summary_chars=1400, now=None):
        state["fetch_calls"] += 1
        if not state["fetch_ok"]:
            raise FeedError("HTTP 503")
        item = FeedItem(
            title="A", url="https://newblog.test/a", canonical_url="https://newblog.test/a",
            title_norm="a", summary="s", published_at=1, image_url=None, language="en",
        )
        return [item], 1

    monkeypatch.setattr(source_manager_mod, "probe_source", fake_probe)
    monkeypatch.setattr(source_manager_mod, "fetch_feed", fake_fetch)
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as client:
        failed = await manager.preview_add("https://newblog.test/feed", client=client)
        assert failed["probe"]["ok"] is True
        assert failed["can_enable"] is False
        assert failed["can_save"] is True
        assert failed["fetch_test"]["ok"] is False
        assert "HTTP 503" in failed["fetch_test"]["error"]
        assert "HTTP 503" in failed["error"]
        assert cfg.read_bytes() == before_bytes

        state["fetch_ok"] = True
        ok = await manager.preview_add("https://newblog.test/feed", client=client)
        assert ok["can_enable"] is True
        assert ok["fetch_test"]["ok"] is True
        assert ok["fetch_test"]["items"] == 1
    assert state["fetch_calls"] == 2
    assert state["probe_calls"] == 2
    assert cfg.read_bytes() == before_bytes
