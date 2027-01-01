from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
from pathlib import Path

import pytest
import yaml

from app import source_cli, source_manager
from app.sources import FeedError, FeedItem, SourceProbe
from conftest import ROOT, TEST_ENV, make_legacy_v2_db


@pytest.fixture
def cli_env(tmp_path):
    cfg = tmp_path / "config.yaml"
    shutil.copyfile(ROOT / "config.yaml", cfg)
    env_lines = [f"{k}={v}" for k, v in TEST_ENV.items()]
    (tmp_path / ".env").write_text("\n".join(env_lines) + "\n", encoding="utf-8")

    class Env:
        pass

    env = Env()
    env.dir = tmp_path
    env.cfg = cfg
    env.db = tmp_path / "data" / "bot.sqlite3"
    env.env_file = tmp_path / ".env"
    return env


def _run(capsys, args: list[str]) -> tuple[int, str, str]:
    code = source_cli.main(args)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


async def _fake_probe_ok(client, url, *, timeout=25.0):
    return SourceProbe(
        url=url, ok=True, stage="detect", status_code=200, content_type="application/rss+xml",
        fetch_method="rss", adapter_supported=True, suggested_name="New Feed",
        feed_title="New Feed", items_count=3,
        sample_items=[{"title": "Item 1", "url": "https://newblog.test/1", "published_at": 1800000000}],
        latest_at=1800000000, suggested_options={},
    )


async def _fake_fetch_ok(client, source, *, timeout=25.0, max_summary_chars=1400, now=None):
    item = FeedItem(
        title="OpenAI ships a new model", url="https://news.test/a",
        canonical_url="https://news.test/a", title_norm="openai ships a new model",
        summary="summary", published_at=1800000000, image_url=None, language="en",
    )
    return [item], 1


# ---------------------------------------------------------------------------
# read commands
# ---------------------------------------------------------------------------
def test_cli_global_flags_before_and_after_subcommand_and_json_output(cli_env, capsys):
    for args in (
        ["--config", str(cli_env.cfg), "list", "--status", "active", "--json"],
        ["list", "--status", "active", "--json", "--config", str(cli_env.cfg)],
    ):
        code, out, err = _run(capsys, args)
        assert code == 0, err
        data = json.loads(out)
        assert isinstance(data, list) and len(data) > 50
        assert all(row["effectively_enabled"] for row in data)
        assert all({"id", "name", "category", "source_type", "fetch_method",
                    "weight", "editorial_priority"} <= set(row) for row in data)

    code, out, err = _run(capsys, ["health", "--json", "--config", str(cli_env.cfg)])
    assert code == 0, err
    data = json.loads(out)
    s = data["summary"]
    assert s["total"] == s["active"] + s["inactive"]
    assert s["total"] == 79
    assert s["active"] == 69 and s["inactive"] == 10
    assert len(data["sources"]) == 79

    code, out, err = _run(capsys, ["list", "--category", "iran", "--json", "--config", str(cli_env.cfg)])
    assert code == 0
    rows = json.loads(out)
    assert rows and all(r["category"] == "iran" for r in rows)


def test_cli_disable_enable_requires_passing_test_and_remove_keeps_db_history(
    cli_env, monkeypatch, capsys
):
    code, out, _err = _run(capsys, ["disable", "techcrunch_ai", "--json", "--config", str(cli_env.cfg)])
    assert code == 0
    assert json.loads(out)["enabled"] is False
    raw = yaml.safe_load(cli_env.cfg.read_text(encoding="utf-8"))
    entry = next(s for s in raw["sources"]["list"] if s["id"] == "techcrunch_ai")
    assert entry["enabled"] is False

    async def failing_fetch(*args, **kwargs):
        raise FeedError("HTTP 503")

    monkeypatch.setattr(source_manager, "fetch_feed", failing_fetch)
    code, _out, err = _run(capsys, ["enable", "techcrunch_ai", "--config", str(cli_env.cfg)])
    assert code == 2
    assert "تست دریافت ناموفق" in err
    raw = yaml.safe_load(cli_env.cfg.read_text(encoding="utf-8"))
    assert next(s for s in raw["sources"]["list"] if s["id"] == "techcrunch_ai")["enabled"] is False

    monkeypatch.setattr(source_manager, "fetch_feed", _fake_fetch_ok)
    code, out, err = _run(capsys, ["test", "techcrunch_ai", "--json", "--config", str(cli_env.cfg)])
    assert code == 0, err
    result = json.loads(out)
    assert result["ok"] is True and result["items"] == 1

    code, out, err = _run(capsys, ["enable", "techcrunch_ai", "--json", "--config", str(cli_env.cfg)])
    assert code == 0, err
    assert json.loads(out)["enabled"] is True

    # Unsupported methods can never be enabled.
    code, _out, err = _run(capsys, ["enable", "bolt_blog", "--config", str(cli_env.cfg)])
    assert code == 2

    # Remove deletes from config but preserves the DB mirror row as history.
    code, out, err = _run(capsys, ["remove", "techcrunch_ai", "--json", "--config", str(cli_env.cfg)])
    assert code == 0, err
    assert json.loads(out)["ok"] is True
    raw = yaml.safe_load(cli_env.cfg.read_text(encoding="utf-8"))
    assert all(s["id"] != "techcrunch_ai" for s in raw["sources"]["list"])
    conn = sqlite3.connect(cli_env.db)
    try:
        row = conn.execute(
            "SELECT in_config, enabled, removed_at FROM sources WHERE id='techcrunch_ai'"
        ).fetchone()
    finally:
        conn.close()
    assert row is not None and row[0] == 0 and row[1] == 0 and row[2] is not None

    code, out, _err = _run(capsys, ["remove", "techcrunch_ai", "--config", str(cli_env.cfg)])
    assert code == 1


# ---------------------------------------------------------------------------
# probe / preview / add flow
# ---------------------------------------------------------------------------
def test_cli_preview_detects_blocked_and_duplicate(cli_env, monkeypatch, capsys):
    before = cli_env.cfg.read_bytes()

    code, out, _err = _run(capsys, ["preview", "http://127.0.0.1/feed", "--json", "--config", str(cli_env.cfg)])
    assert code == 1
    data = json.loads(out)
    assert data["blocked"] is True and data["proposal"] is None
    assert data["can_save"] is False and data["can_enable"] is False

    code, out, _err = _run(capsys, [
        "preview", "https://techcrunch.com/category/artificial-intelligence/feed/",
        "--json", "--config", str(cli_env.cfg),
    ])
    assert code == 2
    data = json.loads(out)
    assert data["duplicate_of"] == "techcrunch_ai" and data["proposal"] is None
    assert cli_env.cfg.read_bytes() == before

    monkeypatch.setattr(source_manager, "probe_source", _fake_probe_ok)
    monkeypatch.setattr(source_manager, "fetch_feed", _fake_fetch_ok)
    code, out, err = _run(capsys, ["preview", "https://newblog.test/feed", "--json", "--config", str(cli_env.cfg)])
    assert code == 0, err
    data = json.loads(out)
    assert data["blocked"] is False and data["can_enable"] is True
    assert data["fetch_test"]["ok"] is True and data["fetch_test"]["items"] == 1
    assert data["proposal"]["url"] == "https://newblog.test/feed"
    assert data["proposal"]["enabled"] is False
    assert data["proposal"]["fetch_method"] == "rss"
    assert cli_env.cfg.read_bytes() == before

    code, out, err = _run(capsys, ["detect", "https://newblog.test/feed", "--json", "--config", str(cli_env.cfg)])
    assert code == 0, err
    data = json.loads(out)
    assert data["ok"] is True and data["fetch_method"] == "rss"

    async def blocked_probe(client, url, *, timeout=25.0):
        return SourceProbe(url=url, ok=False, stage="security", error="آدرس رد شد: blocked")

    monkeypatch.setattr(source_manager, "probe_source", blocked_probe)
    code, out, _err = _run(capsys, ["verify", "https://newblog.test/x", "--json", "--config", str(cli_env.cfg)])
    assert code == 1
    assert json.loads(out)["stage"] == "security"


def test_cli_add_saves_disabled_by_default_and_enable_requires_fetch_test(
    cli_env, monkeypatch, capsys
):
    monkeypatch.setattr(source_manager, "probe_source", _fake_probe_ok)

    code, out, err = _run(capsys, [
        "add", "https://newblog.test/feed", "--json",
        "--name", "New Blog", "--category", "dev", "--source-type", "specialist",
        "--weight", "0.8", "--priority", "4", "--interval", "30",
        "--config", str(cli_env.cfg),
    ])
    assert code == 0, err
    data = json.loads(out)
    assert data["ok"] is True and data["saved"] is True and data["enabled"] is False
    raw = yaml.safe_load(cli_env.cfg.read_text(encoding="utf-8"))
    saved = next(s for s in raw["sources"]["list"] if s["url"] == "https://newblog.test/feed")
    assert saved["enabled"] is False
    assert saved["name"] == "New Blog" and saved["category"] == "dev"
    assert saved["source_type"] == "specialist" and saved["weight"] == 0.8
    assert saved["editorial_priority"] == 4 and saved["interval_minutes"] == 30

    # Re-adding the same URL is rejected as duplicate.
    code, out, _err = _run(capsys, ["add", "https://newblog.test/feed", "--json", "--config", str(cli_env.cfg)])
    assert code == 2
    assert json.loads(out)["duplicate_of"] == saved["id"]

    # --enable with a failing fetch test must not save the source.
    async def failing_fetch(*args, **kwargs):
        raise FeedError("HTTP 500")

    monkeypatch.setattr(source_manager, "fetch_feed", failing_fetch)
    code, _out, err = _run(capsys, [
        "add", "https://another.test/feed", "--enable", "--config", str(cli_env.cfg),
    ])
    assert code == 2
    assert "تست دریافت ناموفق" in err
    raw = yaml.safe_load(cli_env.cfg.read_text(encoding="utf-8"))
    assert all(s["url"] != "https://another.test/feed" for s in raw["sources"]["list"])

    # --enable with a passing fetch test saves and enables it.
    monkeypatch.setattr(source_manager, "fetch_feed", _fake_fetch_ok)
    code, out, err = _run(capsys, [
        "add", "https://another.test/feed", "--enable", "--json", "--config", str(cli_env.cfg),
    ])
    assert code == 0, err
    assert json.loads(out)["enabled"] is True

    # Update metadata and then update with --enable runs a fresh test.
    code, out, err = _run(capsys, [
        "update", saved["id"], "--category", "research", "--weight", "0.9",
        "--json", "--config", str(cli_env.cfg),
    ])
    assert code == 0, err
    data = json.loads(out)
    assert data["category"] == "research" and data["weight"] == 0.9
    assert data["enabled"] is False  # metadata? no: still disabled from add

    code, out, err = _run(capsys, [
        "update", saved["id"], "--enable", "--json", "--config", str(cli_env.cfg),
    ])
    assert code == 0, err
    assert json.loads(out)["enabled"] is True


# ---------------------------------------------------------------------------
# read-only invariants, SSRF/URL validation and redaction
# ---------------------------------------------------------------------------
def test_read_only_cli_commands_never_create_migrate_or_modify_state(cli_env, capsys):
    db_path = make_legacy_v2_db(
        cli_env.db,
        source_rows=[{
            "id": "techcrunch_ai", "name": "TechCrunch AI",
            "url": "https://techcrunch.com/category/artificial-intelligence/feed/",
            "last_ok_at": 1_700_000_100, "last_error_at": 1_700_000_000,
            "last_error": "failed https://err.test/feed?token=DBTOKEN",
            "consecutive_failures": 1,
        }],
    )
    before_cfg = cli_env.cfg.read_bytes()
    before_cfg_mtime = cli_env.cfg.stat().st_mtime_ns
    before_db = db_path.read_bytes()
    before_db_hash = hashlib.sha256(before_db).hexdigest()
    before_db_mtime = db_path.stat().st_mtime_ns
    before_files = sorted(p.name for p in cli_env.dir.iterdir())
    before_data_files = sorted(p.name for p in db_path.parent.iterdir())

    commands = [
        (["list", "--json"], 0),
        (["health", "--json"], 0),
        (["list", "--status", "active", "--json"], 0),
        (["verify", "http://127.0.0.1/feed", "--json"], 1),
        (["detect", "http://127.0.0.1/feed", "--json"], 1),
        (["preview", "http://127.0.0.1/feed", "--json"], 1),
        (["propose", "http://127.0.0.1/feed", "--json"], 1),
    ]
    for args, expected in commands:
        code, out, err = _run(capsys, [*args, "--config", str(cli_env.cfg)])
        assert code == expected, (args, out, err)
        # Query tokens from legacy DB/errors are redacted in CLI output.
        assert "DBTOKEN" not in out and "DBTOKEN" not in err, args
        assert cli_env.cfg.read_bytes() == before_cfg, args
        assert cli_env.cfg.stat().st_mtime_ns == before_cfg_mtime, args
        assert db_path.read_bytes() == before_db, args
        assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before_db_hash, args
        assert db_path.stat().st_mtime_ns == before_db_mtime, args
        assert sorted(p.name for p in cli_env.dir.iterdir()) == before_files, args
        assert sorted(p.name for p in db_path.parent.iterdir()) == before_data_files, args
        assert not [p for p in cli_env.dir.iterdir() if p.name.startswith(".config.")]

    # The legacy database was never migrated by any read-only command.
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 2
        item_cols = {r[1] for r in conn.execute("PRAGMA table_info(items)")}
        assert "next_attempt_at" not in item_cols
        assert conn.execute(
            "SELECT last_ok_at FROM sources WHERE id='techcrunch_ai'"
        ).fetchone()[0] == 1_700_000_100
    finally:
        conn.close()


def test_read_only_cli_without_db_never_creates_db_or_data_dir(cli_env, capsys):
    assert not cli_env.db.exists()
    assert not cli_env.db.parent.exists()
    before_cfg = cli_env.cfg.read_bytes()

    for args, expected in (
        (["list", "--json"], 0),
        (["health", "--json"], 0),
        (["preview", "http://127.0.0.1/feed", "--json"], 1),
    ):
        code, out, err = _run(capsys, [*args, "--config", str(cli_env.cfg)])
        assert code == expected, (args, out, err)
        assert not cli_env.db.exists()
        assert not cli_env.db.parent.exists()
        assert cli_env.cfg.read_bytes() == before_cfg

    health_code, health_out, _ = _run(
        capsys, ["health", "--json", "--config", str(cli_env.cfg)]
    )
    assert health_code == 0
    summary = json.loads(health_out)["summary"]
    assert summary["total"] == 79 and summary["active"] == 69


def test_cli_update_url_rejects_private_dns_and_keeps_config_bytes(cli_env, monkeypatch, capsys):
    before = cli_env.cfg.read_bytes()
    before_mtime = cli_env.cfg.stat().st_mtime_ns

    code, out, err = _run(capsys, [
        "update", "techcrunch_ai", "--url", "http://127.0.0.1/feed",
        "--json", "--config", str(cli_env.cfg),
    ])
    assert code == 2
    data = json.loads(out)
    assert data["ok"] is False and "امنیت" in data["error"]
    assert cli_env.cfg.read_bytes() == before
    assert cli_env.cfg.stat().st_mtime_ns == before_mtime

    async def private_dns(host: str, port: int) -> list[str]:
        return ["10.0.0.5"]

    monkeypatch.setattr("app.sources._resolve_host_ips", private_dns)
    code, out, err = _run(capsys, [
        "update", "techcrunch_ai", "--url", "https://private-dns.test/feed",
        "--json", "--config", str(cli_env.cfg),
    ])
    assert code == 2
    assert json.loads(out)["ok"] is False
    assert cli_env.cfg.read_bytes() == before
    assert not [p for p in cli_env.cfg.parent.iterdir() if p.name.startswith(".config.")]


def test_cli_redacts_url_query_tokens_in_output_and_errors(cli_env, monkeypatch, capsys):
    raw = yaml.safe_load(cli_env.cfg.read_text(encoding="utf-8"))
    entry = next(s for s in raw["sources"]["list"] if s["id"] == "techcrunch_ai")
    entry["url"] = "https://techcrunch.com/feed?token=CONFIGTOKEN"
    cli_env.cfg.write_text(yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8")

    code, out, err = _run(capsys, ["list", "--json", "--config", str(cli_env.cfg)])
    assert code == 0, err
    assert "CONFIGTOKEN" not in out
    assert "REDACTED" in out

    code, out, err = _run(capsys, ["list", "--config", str(cli_env.cfg)])
    assert code == 0, err
    assert "CONFIGTOKEN" not in out and "REDACTED" in out

    async def leaky_validate(self, url: str) -> str:
        raise source_manager.SourceValidationError(
            "failed https://err.test/feed?api_key=URLSECRET token=INLINESECRET"
        )

    monkeypatch.setattr(source_manager.SourceManager, "validate_url_security", leaky_validate)
    code, out, err = _run(capsys, [
        "update", "techcrunch_ai", "--url", "https://new.test/feed?api_key=ARGTOKEN",
        "--json", "--config", str(cli_env.cfg),
    ])
    assert code == 2
    combined = out + err
    assert "URLSECRET" not in combined
    assert "INLINESECRET" not in combined
    assert "ARGTOKEN" not in combined
    assert "REDACTED" in combined
