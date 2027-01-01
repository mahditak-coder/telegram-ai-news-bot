from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings  # noqa: E402
from app.db import SCHEMA, Database  # noqa: E402
from app.dedup import normalize_title, normalize_url  # noqa: E402
from app.repository import ItemDraft, Repository  # noqa: E402

TEST_ENV = {
    "TELEGRAM_BOT_TOKEN": "123456:TEST-SECRET-TOKEN",
    "ADMIN_USER_ID": "123456",
    "CHANNEL_ID": "@testchannel",
    "OPENAI_COMPATIBLE_BASE_URL": "https://llm.test/v1",
    "OPENAI_COMPATIBLE_API_KEY": "sk-test-secret-key-123456",
    "OPENAI_COMPATIBLE_MODELS": "test-model-1,test-model-2",
    "TIMEZONE": "Asia/Tehran",
}


@pytest.fixture(autouse=True)
def _mock_public_dns(monkeypatch):
    """Tests use fake hostnames (news.test, ...); resolve them to a public test IP."""
    async def fake_resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr("app.sources._resolve_host_ips", fake_resolve)


@pytest.fixture
def settings(tmp_path):
    s = load_settings(base_dir=ROOT, env=TEST_ENV)
    return dataclasses.replace(
        s,
        db_path=tmp_path / "test.sqlite3",
        log_dir=tmp_path / "logs",
        prompts_dir=ROOT / "prompts",
        card_delay_seconds=0.0,
    )


@pytest.fixture
def repo():
    db = Database(":memory:")
    r = Repository(db)
    yield r
    db.close()


def make_draft(**overrides) -> ItemDraft:
    now = overrides.pop("now", 1_800_000_000)
    url = overrides.pop("url", "https://example.com/news/1")
    title = overrides.pop("title", "OpenAI launches a new model for developers")
    defaults = dict(
        source_id="techcrunch",
        source_name="TechCrunch",
        source_weight=0.9,
        url=url,
        canonical_url=normalize_url(url),
        title=title,
        title_norm=normalize_title(title),
        summary="A short summary of the news.",
        language="en",
        category="world",
        image_url=None,
        published_at=now - 600,
        fetched_at=now,
        unverified=False,
    )
    defaults.update(overrides)
    return ItemDraft(**defaults)


def insert_item(repo: Repository, **overrides) -> int:
    draft = make_draft(**overrides)
    item_id = repo.insert_item(draft, now=draft.fetched_at)
    assert item_id is not None
    return item_id


def make_legacy_v2_db(path: Path, *, source_rows: list[dict] | None = None,
                      item_rows: list[dict] | None = None) -> Path:
    """Create a genuine legacy v2 SQLite database (no v3/v4 columns) on disk."""
    import sqlite3

    schema = SCHEMA
    for fragment in (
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
        "    next_attempt_at INTEGER,\n",
        "    image_prompt TEXT,\n",
        "    auto_review_version INTEGER,\n",
        "    auto_review_verdict TEXT,\n",
        "    auto_review_reason TEXT,\n",
        "    auto_review_attempts INTEGER NOT NULL DEFAULT 0,\n",
        "    auto_review_next_at INTEGER,\n",
        "    auto_review_at INTEGER,\n",
    ):
        schema = schema.replace(fragment, "")
    schema = schema.replace("    updated_at INTEGER NOT NULL,\n);", "    updated_at INTEGER NOT NULL\n);")
    assert "next_attempt_at" not in schema.replace("review_next_attempt_at", "")
    assert "image_prompt" not in schema
    assert "auto_review_" not in schema
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(schema)
        conn.execute("PRAGMA user_version = 2")
        for row in source_rows or []:
            values = {
                "id": "legacy_source", "name": "Legacy Source",
                "url": "https://legacy.test/feed", "weight": 0.8,
                "category": "world", "language": "en", "enabled": 1,
                "updated_at": 1_700_000_000,
                **row,
            }
            cols = ", ".join(values)
            marks = ", ".join("?" for _ in values)
            conn.execute(f"INSERT INTO sources({cols}) VALUES({marks})", tuple(values.values()))
        for row in item_rows or []:
            values = {
                "source_id": "legacy_source", "source_name": "Legacy Source",
                "source_weight": 0.8, "url": "https://legacy.test/news/1",
                "canonical_url": "https://legacy.test/news/1",
                "title": "Legacy title", "title_norm": "legacy title",
                "summary": "Summary", "language": "en", "category": "world",
                "published_at": 1_700_000_000, "fetched_at": 1_700_000_000,
                "created_at": 1_700_000_000, "updated_at": 1_700_000_000,
                **row,
            }
            cols = ", ".join(values)
            marks = ", ".join("?" for _ in values)
            conn.execute(f"INSERT INTO items({cols}) VALUES({marks})", tuple(values.values()))
        conn.commit()
    finally:
        conn.close()
    return path
