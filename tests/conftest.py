from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import load_settings  # noqa: E402
from app.db import Database  # noqa: E402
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
