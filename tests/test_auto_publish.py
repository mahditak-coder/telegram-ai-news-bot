from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import SendMessage

from app.auto_publish import (
    AUTO_REVIEW_MAX_ATTEMPTS,
    AUTO_REVIEW_RETRY_BASE_SECONDS,
    AUTO_REVIEW_RETRY_MAX_SECONDS,
    AutoPublisher,
    AutoReviewDecision,
    AutoReviewReport,
    build_auto_review_messages,
    find_text_duplicate,
    load_auto_review_prompt,
    validate_auto_review,
    validate_minor_edit,
)
from app.config import ConfigError, load_settings
from app.db import Database
from app.llm import AllModelsFailed, LLMClient, LLMTarget
from app.publisher import PublishResult, Publisher
from app.repository import Repository, Status
from app.review import review_keyboard
from conftest import TEST_ENV, insert_item, make_legacy_v2_db
from test_doctor_sources import FakeBot as DoctorFakeBot, FakeLLM as DoctorFakeLLM
from test_queue_fairness_and_settings import _base_config, _env, _write_config

ADMIN_ID = 123456
BASE = 1_800_000_000

SAMPLE_TITLE = "🤖 اوپن‌ای‌آی مدل تازه‌ای معرفی کرد"
SAMPLE_BODY = (
    "شرکت اوپن‌ای‌آی روز سه‌شنبه از یک مدل زبانی تازه برای برنامه‌نویسان رونمایی کرد "
    "و گفت این مدل روی فهم کد و پاسخ‌های کوتاه تمرکز دارد. 🚀\n\n"
    "به گفتهٔ این شرکت، مدل تازه در آزمون‌های داخلی سریع‌تر از نسخهٔ قبلی عمل می‌کند "
    "و می‌تواند متن‌های بلند را با دقت بیشتری خلاصه کند. برنامه‌نویسان می‌توانند از "
    "رابط API آن استفاده کنند.\n\n"
    "اوپن‌ای‌آی اعلام کرد که این مدل به‌تدریج برای مشتریان تجاری در ۳۰ کشور فعال "
    "می‌شود و قیمت آن هنوز منتشر نشده است. کارشناسان این تغییر را گامی مهم در رقابت "
    "شرکت‌های فناوری می‌دانند."
)

DEPLOY_SAMPLE = {
    "decision": "publish",
    "reason": "متن سالم و بدون تکرار است",
    "corrected_title": "",
    "corrected_body": "",
    "duplicate_of": None,
}


def publish_decision(reason: str = "متن سالم است") -> dict[str, Any]:
    return {**DEPLOY_SAMPLE, "reason": reason}


def hold_decision(reason: str = "نیاز به بررسی انسانی") -> dict[str, Any]:
    return {
        "decision": "hold",
        "reason": reason,
        "corrected_title": "",
        "corrected_body": "",
        "duplicate_of": None,
    }


def duplicate_decision(duplicate_of: int, reason: str = "همان رویداد قبلی") -> dict[str, Any]:
    return {
        "decision": "duplicate",
        "reason": reason,
        "corrected_title": "",
        "corrected_body": "",
        "duplicate_of": duplicate_of,
    }


def edit_decision(
    title: str | None = None, body: str | None = None, reason: str = "اصلاح نگارشی جزئی"
) -> dict[str, Any]:
    return {
        "decision": "edit",
        "reason": reason,
        "corrected_title": title if title is not None else SAMPLE_TITLE + "!",
        "corrected_body": body
        if body is not None
        else SAMPLE_BODY.replace("تمرکز دارد. 🚀", "تمرکز دارد! 🚀").replace(
            "به‌تدریج", "به تدریج"
        ),
        "duplicate_of": None,
    }


class FakeReviewLLM:
    def __init__(self, outcomes: list[object] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.calls: list[dict[str, Any]] = []

    async def generate_json(
        self,
        messages,
        *,
        purpose="rewrite",
        validator=None,
        max_tokens=None,
        context="",
    ):
        self.calls.append({
            "messages": messages,
            "purpose": purpose,
            "max_tokens": max_tokens,
            "context": context,
        })
        if not self.outcomes:
            raise AssertionError("unexpected auto-review LLM call")
        outcome = self.outcomes.pop(0)
        if callable(outcome) and not isinstance(outcome, dict):
            outcome = outcome()
        if isinstance(outcome, BaseException):
            raise outcome
        parsed = validator(outcome) if validator is not None else outcome
        return parsed, SimpleNamespace(
            text="{}", provider_id="fake", model="fake-model"
        )


class FakeBot:
    def __init__(self) -> None:
        self.edits: list[dict[str, Any]] = []

    async def edit_message_text(self, **kwargs):
        self.edits.append(kwargs)
        return SimpleNamespace(message_id=kwargs.get("message_id"))


class FakeSender:
    def __init__(self, outcomes: list[object] | None = None) -> None:
        self.outcomes = list(outcomes or [])
        self.calls = 0
        self.items: list[int] = []
        self.deliveries: list[Any] = []

    async def __call__(self, item, delivery) -> int:
        self.calls += 1
        self.items.append(int(item["id"]))
        self.deliveries.append(delivery)
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, BaseException):
            raise outcome
        return 5000 + self.calls


def fake_bad_request() -> TelegramBadRequest:
    return TelegramBadRequest(
        method=SendMessage(chat_id=123, text="x"),
        message="Bad Request: chat not found",
    )


def make_item(
    repo: Repository,
    n: int,
    *,
    title_fa: str = SAMPLE_TITLE,
    body_fa: str = SAMPLE_BODY,
    source_title: str | None = None,
    url: str | None = None,
    message_id: int | None = None,
    chat_id: int = ADMIN_ID,
    mark_sent: bool = True,
    now: int = BASE,
) -> int:
    item_id = insert_item(
        repo,
        url=url or f"https://example.com/auto-review-{n}",
        title=source_title or f"OpenAI launches model story number {n}",
        summary=f"Summary for story {n}",
        published_at=now - 300,
        fetched_at=now,
    )
    assert repo.set_score(
        item_id, 8.0, False, min_score=1.0, now=now
    ) == Status.SCORED.value
    assert repo.transition(item_id, Status.REWRITTEN.value, now=now) is True
    assert repo.save_rewrite(
        item_id, title_fa, body_fa, origin="rewrite", now=now
    ) == 1
    if mark_sent:
        assert repo.mark_review_sent(
            item_id, chat_id, message_id if message_id is not None else 1000 + n, now=now
        )
    return item_id


def make_published(
    repo: Repository,
    n: int,
    *,
    title_fa: str,
    body_fa: str = SAMPLE_BODY,
    source_title: str | None = None,
    published_at: int = BASE - 100,
) -> int:
    item_id = make_item(
        repo,
        n,
        title_fa=title_fa,
        body_fa=body_fa,
        source_title=source_title,
        mark_sent=False,
    )
    repo.update_fields(
        item_id,
        {
            "status": Status.PUBLISHED.value,
            "channel_published_at": published_at,
            "channel_message_id": 9000 + n,
        },
        now=published_at,
    )
    return item_id


def build_auto_publisher(
    repo: Repository,
    settings,
    llm,
    *,
    sender: FakeSender | None = None,
    bot: FakeBot | None = None,
) -> tuple[AutoPublisher, FakeSender, FakeBot]:
    sender = sender or FakeSender()
    bot = bot or FakeBot()
    publisher = Publisher(repo, settings, send_post=sender)
    auto = AutoPublisher(repo, settings, bot, llm, publisher)
    return auto, sender, bot


def events(repo: Repository, kind: str | None = None) -> list[dict[str, Any]]:
    rows = repo.db.query_all("SELECT kind, detail FROM events_log ORDER BY id ASC")
    result = [dict(r) for r in rows]
    if kind is not None:
        return [row for row in result if row["kind"] == kind]
    return result


def edit_buttons(edit_call: dict[str, Any]) -> list[tuple[str, str]]:
    markup = edit_call.get("reply_markup")
    if markup is None:
        return []
    return [
        (button.text, button.callback_data)
        for row in markup.inline_keyboard
        for button in row
    ]


# ---------------------------------------------------------------------------
# strict decision validation and minor-edit guard
# ---------------------------------------------------------------------------
def test_validate_auto_review_accepts_only_strict_shapes():
    parsed = validate_auto_review({
        "decision": " PUBLISH ",
        "reason": "  متن   سالم است  ",
        "corrected_title": "",
        "corrected_body": "",
        "duplicate_of": None,
    })
    assert parsed == AutoReviewDecision(
        decision="publish", reason="متن سالم است"
    )

    parsed_edit = validate_auto_review(edit_decision())
    assert parsed_edit.decision == "edit"
    assert parsed_edit.corrected_title and parsed_edit.corrected_body

    parsed_dup = validate_auto_review(duplicate_decision("42"))
    assert parsed_dup.decision == "duplicate" and parsed_dup.duplicate_of == 42

    invalid_payloads = [
        None,
        [],
        "publish",
        {"decision": "publish"},
        {"decision": "publish", "reason": "   "},
        {"decision": "publish", "reason": 3},
        {"decision": 1, "reason": "x"},
        {"decision": "approve", "reason": "x"},
        {"decision": "publish", "reason": "x", "extra": True},
        {"decision": "publish", "reason": "x", "corrected_title": "t"},
        {"decision": "publish", "reason": "x", "corrected_body": "b"},
        {"decision": "publish", "reason": "x", "duplicate_of": 1},
        {"decision": "publish", "reason": "x", "corrected_title": 5},
        {"decision": "hold", "reason": "x", "duplicate_of": 1},
        {"decision": "hold", "reason": "x", "corrected_title": "t"},
        {"decision": "edit", "reason": "x", "corrected_title": "", "corrected_body": "b"},
        {"decision": "edit", "reason": "x", "corrected_title": "t", "corrected_body": ""},
        {"decision": "edit", "reason": "x", "corrected_title": "t", "corrected_body": "b",
         "duplicate_of": 1},
        {"decision": "edit", "reason": "x", "corrected_title": 1, "corrected_body": "b"},
        {"decision": "duplicate", "reason": "x"},
        {"decision": "duplicate", "reason": "x", "duplicate_of": None},
        {"decision": "duplicate", "reason": "x", "duplicate_of": True},
        {"decision": "duplicate", "reason": "x", "duplicate_of": 0},
        {"decision": "duplicate", "reason": "x", "duplicate_of": -4},
        {"decision": "duplicate", "reason": "x", "duplicate_of": 1.5},
        {"decision": "duplicate", "reason": "x", "duplicate_of": "abc"},
        {"decision": "duplicate", "reason": "x", "duplicate_of": 1, "corrected_title": "t"},
        {"decision": "duplicate", "reason": "x", "duplicate_of": 1, "corrected_body": "b"},
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValueError):
            validate_auto_review(payload)


def test_validate_minor_edit_allows_tiny_fixes_and_rejects_factual_changes():
    item = {"title_fa": SAMPLE_TITLE, "body_fa": SAMPLE_BODY}
    out = validate_minor_edit(
        item, validate_auto_review(edit_decision())
    )
    assert out.title == SAMPLE_TITLE + "!"
    assert "به تدریج" in out.body

    # Non-minor/factual changes are rejected before publishing.
    bad_bodies = [
        edit_decision(body=SAMPLE_BODY.replace("۳۰", "۴۰")),
        edit_decision(body=SAMPLE_BODY.replace("API", "SDK")),
        edit_decision(body=SAMPLE_BODY.replace("🚀", "🔥")),
        edit_decision(body=SAMPLE_BODY.replace("🚀", "")),
        edit_decision(
            body=(
                "در خبری دیگر، یک تیم پژوهشی در دانشگاهی اروپایی روش تازه‌ای برای ذخیرهٔ "
                "انرژی پیشنهاد کرده است. 🚀\n\n"
                "این گروه می‌گوید باتری آزمایشی آن‌ها می‌تواند گرمای محیط را جذب کند و در "
                "شب دوباره آزاد سازد. نتایج اولیه در یک مجلهٔ علمی منتشر شده و هنوز توسط "
                "پژوهشگران دیگر بررسی نشده است. برنامه‌نویسان می‌توانند از رابط API آن "
                "استفاده کنند.\n\n"
                "به گفتهٔ یکی از اعضای تیم، نمونهٔ آزمایشگاهی در ۳۰ آزمایش مختلف پایدار "
                "مانده است. محققان امیدوارند نسخهٔ صنعتی این فناوری تا چند سال دیگر آماده "
                "شود."
            )
        ),
    ]
    for payload in bad_bodies:
        with pytest.raises(ValueError):
            validate_minor_edit(item, validate_auto_review(payload))

    with pytest.raises(ValueError):
        validate_minor_edit(
            item, AutoReviewDecision(decision="publish", reason="x")
        )
    with pytest.raises(ValueError):
        validate_minor_edit(
            {"title_fa": "", "body_fa": ""}, validate_auto_review(edit_decision())
        )

    # URL changes are rejected too (with everything else identical).
    url_body = SAMPLE_BODY.replace(
        "بیشتری خلاصه کند.", "بیشتری خلاصه کند. https://example.com/source"
    )
    url_item = {"title_fa": SAMPLE_TITLE, "body_fa": url_body}
    fixed_url_title = SAMPLE_TITLE + "!"
    with pytest.raises(ValueError):
        validate_minor_edit(
            url_item,
            AutoReviewDecision(
                "edit",
                "x",
                fixed_url_title,
                url_body.replace("https://example.com/source", "https://evil.test/x"),
            ),
        )


def test_find_text_duplicate_split_messages_and_prompt_loading(tmp_path):
    item = {
        "id": 10,
        "status": Status.PENDING_REVIEW.value,
        "title": "OpenAI launches new model",
        "title_fa": "اوپن‌ای‌آی مدل تازه‌ای معرفی کرد",
        "body_fa": "متن",
        "summary": "summary",
        "canonical_url": "https://example.com/a",
    }
    candidates = [
        {
            "id": 1, "status": "published", "title": "Old story", "title_fa": "خبر قدیمی",
            "summary": "old", "canonical_url": "https://example.com/old",
        },
        {
            "id": 2, "status": "pending_review", "title": "Other",
            "title_fa": "خبر دیگر", "canonical_url": "https://example.com/b",
        },
        {
            "id": 3, "status": "published", "title": "URL match",
            "title_fa": "چیز نامرتبط", "canonical_url": "https://example.com/a",
        },
    ]
    dup, kind = find_text_duplicate(item, candidates, 0.82)
    assert dup is not None and int(dup["id"]) == 3 and kind == "url"

    by_title = [
        {
            "id": 4, "status": "published", "title": "Different source",
            "title_fa": "اوپن‌ای‌آی مدل تازه‌ای معرفی کرد",
            "canonical_url": "https://example.com/other",
        },
    ]
    dup2, kind2 = find_text_duplicate(
        {**item, "canonical_url": "https://example.com/no-match"}, by_title, 0.82
    )
    assert dup2 is not None and int(dup2["id"]) == 4 and kind2.startswith("similar:")

    messages = build_auto_review_messages(
        item, candidates, "SYSTEM PROMPT"
    )
    assert messages[0] == {"role": "system", "content": "SYSTEM PROMPT"}
    assert "<<<دادهٔ ناظر>>>" in messages[1]["content"]
    assert "canonical_url" not in messages[1]["content"]
    assert '"already_published": [{"id": 1' in messages[1]["content"]
    assert '"other_open_cards": [{"id": 2' in messages[1]["content"]

    prompt = load_auto_review_prompt(tmp_path / "missing")
    assert "JSON" in prompt and "publish" in prompt
    real_prompt = load_auto_review_prompt(Path(__file__).resolve().parents[1] / "prompts")
    assert "corrected_title" in real_prompt and "duplicate_of" in real_prompt


def test_auto_review_purpose_uses_rewrite_max_tokens():
    target = LLMTarget(
        provider_id="p",
        model="m",
        base_url="https://llm.test/v1",
        api_key="sk-test-secret",
        scoring_max_tokens=111,
        rewrite_max_tokens=777,
        probe_max_tokens=222,
    )
    client = LLMClient([target])
    assert client._max_tokens(target, "scoring", None) == 111
    assert client._max_tokens(target, "rewrite", None) == 777
    assert client._max_tokens(target, "auto_review", None) == 777
    assert client._max_tokens(target, "probe", None) == 222


# ---------------------------------------------------------------------------
# config, schema migration, doctor
# ---------------------------------------------------------------------------
def test_auto_publish_config_defaults_clamps_and_validates(tmp_path, settings):
    cfg = _write_config(tmp_path, _base_config())
    defaults = load_settings(base_dir=tmp_path, config_file=cfg, env=_env())
    assert defaults.auto_publish_enabled is True
    assert defaults.auto_publish_interval_minutes == 15
    assert defaults.auto_publish_max_per_cycle == 5

    data = _base_config()
    data["auto_publish"] = {
        "enabled": "off",
        "interval_minutes": 0,
        "max_per_cycle": 999,
    }
    cfg2 = _write_config(tmp_path, data)
    clamped = load_settings(base_dir=tmp_path, config_file=cfg2, env=_env())
    assert clamped.auto_publish_enabled is False
    assert clamped.auto_publish_interval_minutes == 1
    assert clamped.auto_publish_max_per_cycle == 50
    clamped.validate()

    data["auto_publish"] = {
        "enabled": "yes",
        "interval_minutes": 99999,
        "max_per_cycle": -5,
    }
    cfg3 = _write_config(tmp_path, data)
    other = load_settings(base_dir=tmp_path, config_file=cfg3, env=_env())
    assert other.auto_publish_enabled is True
    assert other.auto_publish_interval_minutes == 1440
    assert other.auto_publish_max_per_cycle == 1
    other.validate()

    for override in (
        {"auto_publish_enabled": "yes"},
        {"auto_publish_enabled": 1},
        {"auto_publish_interval_minutes": 0},
        {"auto_publish_interval_minutes": 1441},
        {"auto_publish_interval_minutes": "15"},
        {"auto_publish_max_per_cycle": 0},
        {"auto_publish_max_per_cycle": 51},
    ):
        with pytest.raises(ConfigError):
            dataclasses.replace(settings, **override).validate()


def test_schema_v6_migration_is_additive_and_preserves_existing_rows(tmp_path):
    db_path = make_legacy_v2_db(
        tmp_path / "data" / "legacy.sqlite3",
        source_rows=[{"id": "legacy_source", "url": "https://legacy.test/feed"}],
        item_rows=[
            {
                "url": "https://legacy.test/news/1",
                "canonical_url": "https://legacy.test/news/1",
                "status": "published",
                "title_fa": "عنوان منتشرشدهٔ قدیمی",
                "body_fa": "متن منتشرشدهٔ قدیمی",
                "version": 2,
                "channel_message_id": 321,
                "channel_published_at": 1_700_000_500,
            },
            {
                "url": "https://legacy.test/news/2",
                "canonical_url": "https://legacy.test/news/2",
                "status": "pending_review",
                "title_fa": "عنوان در انتظار",
                "body_fa": "متن در انتظار",
                "version": 3,
            },
        ],
    )
    db = Database(db_path)
    try:
        assert int(db.query_one("PRAGMA user_version")[0]) == 6
        item_cols = {str(r[1]) for r in db.query_all("PRAGMA table_info(items)")}
        assert {
            "auto_review_version", "auto_review_verdict", "auto_review_reason",
            "auto_review_attempts", "auto_review_next_at", "auto_review_at",
        } <= item_cols
        published = db.query_one(
            "SELECT * FROM items WHERE url = 'https://legacy.test/news/1'"
        )
        assert published["status"] == "published"
        assert published["title_fa"] == "عنوان منتشرشدهٔ قدیمی"
        assert published["body_fa"] == "متن منتشرشدهٔ قدیمی"
        assert published["version"] == 2
        assert published["channel_message_id"] == 321
        assert published["channel_published_at"] == 1_700_000_500
        assert published["auto_review_attempts"] == 0
        assert published["auto_review_version"] is None
        assert published["auto_review_verdict"] is None
        assert published["auto_review_next_at"] is None
        pending = db.query_one(
            "SELECT * FROM items WHERE url = 'https://legacy.test/news/2'"
        )
        assert pending["status"] == "pending_review"
        assert pending["version"] == 3
        assert pending["auto_review_version"] is None
    finally:
        db.close()


@pytest.mark.asyncio
async def test_doctor_reports_auto_publish_enabled_and_disabled(repo, settings):
    from app.doctor import run_doctor

    enabled_settings = dataclasses.replace(
        settings,
        sources=(),
        auto_publish_enabled=True,
        auto_publish_interval_minutes=15,
        auto_publish_max_per_cycle=5,
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(500))
    ) as client:
        results = await run_doctor(
            enabled_settings,
            repo=repo,
            bot=DoctorFakeBot(),
            llm=DoctorFakeLLM(),
            client=client,
        )
    by_key = {r.key: r for r in results}
    assert by_key["auto_publish"].ok is True
    assert getattr(by_key["auto_publish"], "skipped", False) is False
    assert "15" in by_key["auto_publish"].detail
    assert "5" in by_key["auto_publish"].detail
    assert "بدون سقف روزانه" in by_key["auto_publish"].detail

    disabled = dataclasses.replace(enabled_settings, auto_publish_enabled=False)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(500))
    ) as client:
        results2 = await run_doctor(
            disabled,
            repo=repo,
            bot=DoctorFakeBot(),
            llm=DoctorFakeLLM(),
            client=client,
        )
    by_key2 = {r.key: r for r in results2}
    assert by_key2["auto_publish"].ok is True
    assert getattr(by_key2["auto_publish"], "skipped", False) is True
    assert "غیرفعال" in by_key2["auto_publish"].detail


# ---------------------------------------------------------------------------
# repository state, guards, candidate selection
# ---------------------------------------------------------------------------
def test_auto_review_repository_state_guards_backoff_and_clearing(repo):
    item_id = make_item(repo, 1, message_id=201)
    assert repo.record_auto_review(
        item_id, 1, "held", "milestone", now=BASE,
        expected_statuses=(Status.PENDING_REVIEW.value,),
    ) is True
    row = repo.get_item(item_id)
    assert row["auto_review_version"] == 1
    assert row["auto_review_verdict"] == "held"
    assert row["auto_review_reason"] == "milestone"
    assert row["auto_review_at"] == BASE
    assert repo.record_auto_review(item_id, 2, "held", "wrong version") is False
    assert repo.record_auto_review(item_id, 1, "held", "wrong status",
                                 expected_statuses=(Status.PUBLISHED.value,)) is False

    # reset_for_test clears all auto-review state and re-arms the item.
    assert repo.reset_for_test(item_id, now=BASE) is True
    fresh = repo.get_item(item_id)
    assert fresh["status"] == Status.FRESH.value
    assert fresh["auto_review_version"] is None
    assert fresh["auto_review_verdict"] is None
    assert fresh["auto_review_reason"] is None
    assert fresh["auto_review_attempts"] == 0
    assert fresh["auto_review_next_at"] is None
    assert fresh["auto_review_at"] is None

    guarded = make_item(repo, 20, message_id=220)
    assert repo.record_auto_review(
        guarded, 1, "held", "guard", now=BASE,
        expected_statuses=(Status.PENDING_REVIEW.value,),
    ) is True
    assert repo.approve(guarded, 1) is True
    assert repo.record_auto_review(
        guarded, 1, "published", "late",
        expected_statuses=(Status.PENDING_REVIEW.value,),
    ) is False
    assert repo.get_item(guarded)["auto_review_verdict"] == "held"

    # Backoff: 300s then 600s then hold on attempt 3.
    item2 = make_item(repo, 2, message_id=202)
    attempts, verdict = repo.record_auto_review_error(
        item2, 1, "first error", max_attempts=AUTO_REVIEW_MAX_ATTEMPTS,
        base_seconds=AUTO_REVIEW_RETRY_BASE_SECONDS,
        max_seconds=AUTO_REVIEW_RETRY_MAX_SECONDS, now=BASE,
    )
    assert (attempts, verdict) == (1, "error")
    assert repo.get_item(item2)["auto_review_next_at"] == BASE + 300
    attempts, verdict = repo.record_auto_review_error(
        item2, 1, "second error", max_attempts=3, base_seconds=300, max_seconds=1800,
        now=BASE + 300,
    )
    assert (attempts, verdict) == (2, "error")
    assert repo.get_item(item2)["auto_review_next_at"] == BASE + 300 + 600
    attempts, verdict = repo.record_auto_review_error(
        item2, 1, "third error", max_attempts=3, base_seconds=300, max_seconds=1800,
        now=BASE + 900,
    )
    assert (attempts, verdict) == (3, "held")
    held = repo.get_item(item2)
    assert held["auto_review_verdict"] == "held"
    assert held["auto_review_attempts"] == 3
    assert held["auto_review_next_at"] is None

    # Stale version/status errors never mutate anything.
    assert repo.record_auto_review_error(
        item2, 99, "stale", now=BASE + 1000
    ) == (0, "stale")
    assert repo.approve(item2, 1) is True
    assert repo.record_auto_review_error(
        item2, 1, "stale status", now=BASE + 1000
    ) == (0, "stale")

    # max_seconds clamps the exponential delay.
    item3 = make_item(repo, 3, message_id=203)
    repo.record_auto_review_error(
        item3, 1, "e1", max_attempts=5, base_seconds=400, max_seconds=500, now=BASE
    )
    assert repo.get_item(item3)["auto_review_next_at"] == BASE + 400
    repo.record_auto_review_error(
        item3, 1, "e2", max_attempts=5, base_seconds=400, max_seconds=500,
        now=BASE + 400,
    )
    assert repo.get_item(item3)["auto_review_next_at"] == BASE + 400 + 500


def test_edit_paths_clear_auto_review_state_and_reject_guard(repo):
    item_id = make_item(repo, 1, message_id=201)

    def stamp() -> None:
        assert repo.record_auto_review(
            item_id, int(repo.get_item(item_id)["version"]), "held", "stamp", now=BASE
        ) is True
        assert repo.record_auto_review_error(
            item_id, int(repo.get_item(item_id)["version"]), "err", now=BASE
        )[0] == 1
        assert repo.get_item(item_id)["auto_review_attempts"] == 1

    # save_rewrite (even without a version bump) clears stale auto-review state.
    stamp()
    assert repo.save_rewrite(
        item_id, "عنوان بازنویسی تازه", SAMPLE_BODY, origin="rewrite",
        new_version=False, expected_version=1, now=BASE + 1,
    ) == 1
    row = repo.get_item(item_id)
    assert row["auto_review_version"] is None
    assert row["auto_review_verdict"] is None
    assert row["auto_review_reason"] is None
    assert row["auto_review_attempts"] == 0
    assert row["auto_review_next_at"] is None
    assert row["auto_review_at"] is None

    # apply_auto_edit is optimistically locked and records origin=auto_edit.
    stamp()
    assert repo.apply_auto_edit(
        item_id, 99, SAMPLE_TITLE, SAMPLE_BODY, now=BASE + 2
    ) is None
    v2 = repo.apply_auto_edit(
        item_id, 1, SAMPLE_TITLE + "!", SAMPLE_BODY, now=BASE + 2
    )
    assert v2 == 2
    row = repo.get_item(item_id)
    assert row["version"] == 2 and row["title_fa"] == SAMPLE_TITLE + "!"
    assert row["status"] == Status.PENDING_REVIEW.value
    assert row["auto_review_version"] is None
    assert row["auto_review_attempts"] == 0
    version_row = repo.db.query_one(
        "SELECT origin, title_fa FROM item_versions WHERE item_id=? AND version=?",
        (item_id, 2),
    )
    assert version_row["origin"] == "auto_edit"
    assert version_row["title_fa"] == SAMPLE_TITLE + "!"

    # apply_admin_edit clears auto-review state too.
    stamp()
    ok, v3, reason = repo.apply_admin_edit(
        item_id, 2, SAMPLE_BODY + "\n\nپاراگراف چهارم آزمایشی.", now=BASE + 3
    )
    assert (ok, v3, reason) == (True, 3, "ok")
    row = repo.get_item(item_id)
    assert row["auto_review_version"] is None
    assert row["auto_review_verdict"] is None
    assert row["auto_review_attempts"] == 0

    # Reject with expected_status guard cannot beat an approve/edit race.
    assert repo.reject_item(
        item_id, 3, "auto_duplicate", cooldown_until=BASE + 86400, now=BASE + 4,
        expected_status=Status.PENDING_REVIEW.value,
    ) is True
    assert repo.get_item(item_id)["status"] == Status.REJECTED.value

    item2 = make_item(repo, 2, message_id=202)
    assert repo.approve(item2, 1) is True
    assert repo.reject_item(
        item2, 1, "auto_duplicate", cooldown_until=BASE + 86400, now=BASE + 4,
        expected_status=Status.PENDING_REVIEW.value,
    ) is False
    assert repo.get_item(item2)["status"] == Status.APPROVED.value
    assert repo.reject_item(
        item2, 1, "rejected_by_admin", cooldown_until=BASE + 86400, now=BASE + 4,
        expected_status=Status.APPROVED.value,
    ) is True

    # apply_auto_edit refuses editing/published items.
    item3 = make_item(repo, 3, message_id=203)
    assert repo.start_editing(item3, 1, ADMIN_ID, now=BASE + 5)[0] is True
    assert repo.apply_auto_edit(
        item3, 1, SAMPLE_TITLE, SAMPLE_BODY, now=BASE + 6
    ) is None
    assert repo.get_item(item3)["status"] == Status.EDITING.value


def test_list_auto_review_candidates_filters_and_prioritizes_old_cards(repo):
    delivered = make_item(repo, 1, message_id=101)
    no_card = make_item(repo, 2, mark_sent=False)
    editing = make_item(repo, 3, message_id=103)
    assert repo.start_editing(editing, 1, ADMIN_ID, now=BASE + 10)[0] is True
    held = make_item(repo, 4, message_id=104)
    assert repo.record_auto_review(
        held, 1, "held", "needs admin", now=BASE
    ) is True
    error_future = make_item(repo, 5, message_id=105)
    attempts, verdict = repo.record_auto_review_error(
        error_future, 1, "temporary", now=BASE
    )
    assert (attempts, verdict) == (1, "error")
    error_due = make_item(repo, 6, message_id=106)
    attempts, verdict = repo.record_auto_review_error(
        error_due, 1, "temporary", now=BASE - 300
    )
    assert (attempts, verdict) == (1, "error")

    # Old pending card that existed before activation (version 3, no auto fields).
    old = make_item(repo, 7, message_id=107)
    assert repo.save_rewrite(
        old, SAMPLE_TITLE, SAMPLE_BODY + "\n\nنسخهٔ دوم.", origin="rewrite_again",
        new_version=True, expected_version=1, now=BASE,
    ) == 2
    assert repo.save_rewrite(
        old, SAMPLE_TITLE, SAMPLE_BODY + "\n\nنسخهٔ سوم.", origin="rewrite_again",
        new_version=True, expected_version=2, now=BASE,
    ) == 3
    assert repo.get_item(old)["version"] == 3

    candidates = repo.list_auto_review_candidates(limit=10, now=BASE + 1)
    ids = [int(c["id"]) for c in candidates]
    assert ids == [delivered, error_due, old]
    assert no_card not in ids and editing not in ids and held not in ids
    assert error_future not in ids

    # Error candidate becomes due exactly at next_at; limit is respected.
    candidates_later = repo.list_auto_review_candidates(
        limit=10, now=BASE + 300
    )
    assert [int(c["id"]) for c in candidates_later] == [
        delivered, error_future, error_due, old
    ]
    assert [
        int(c["id"])
        for c in repo.list_auto_review_candidates(limit=1, now=BASE + 300)
    ] == [delivered]
    assert repo.list_auto_review_candidates(limit=0, now=BASE + 300)[0]["id"] == delivered

    # Duplicate context includes older open cards + recent published, never newer open cards.
    published = make_published(repo, 20, title_fa="خبر منتشرشده")
    older_pending = make_item(repo, 21, title_fa="خبر قدیمی‌تر", message_id=121)
    newer_pending = make_item(repo, 22, title_fa="خبر تازه‌تر", message_id=122)
    newer_context = repo.auto_review_duplicate_candidates(newer_pending)
    newer_ids = {int(c["id"]) for c in newer_context}
    assert published in newer_ids and older_pending in newer_ids
    assert newer_pending not in newer_ids
    older_ids = {
        int(c["id"])
        for c in repo.auto_review_duplicate_candidates(older_pending)
    }
    assert published in older_ids
    assert newer_pending not in older_ids


# ---------------------------------------------------------------------------
# AutoPublisher integration
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_auto_review_publishes_clean_card_and_updates_card_and_events(
    repo, settings
):
    item_id = make_item(repo, 1, message_id=501)
    llm = FakeReviewLLM([publish_decision("متن سالم و دقیق است")])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    report = await auto.run_cycle(now=BASE)
    assert report == AutoReviewReport(
        checked=1, published=1, edited=0, duplicates=0, held=0, errors=0,
        publish_failed=0,
    )
    item = repo.get_item(item_id)
    assert item["status"] == Status.PUBLISHED.value
    assert item["channel_message_id"] == 5001
    assert item["version"] == 1
    assert item["auto_review_version"] == 1
    assert item["auto_review_verdict"] == "published"
    assert item["auto_review_reason"] == "متن سالم و دقیق است"
    assert item["auto_review_at"] == BASE
    assert repo.get_publish_log(item_id)["state"] == "sent"
    assert sender.calls == 1 and sender.items == [item_id]

    assert llm.calls[0]["purpose"] == "auto_review"
    assert "current_post" in llm.calls[0]["messages"][1]["content"]
    assert len(bot.edits) == 1
    edit = bot.edits[0]
    assert edit["chat_id"] == ADMIN_ID and edit["message_id"] == 501
    assert "🤖 ناظر خودکار" in edit["text"]
    assert "در کانال منتشر شد" in edit["text"]
    assert edit["reply_markup"] is None

    pub_events = events(repo, "auto_publish")
    assert len(pub_events) == 1
    assert f"item={item_id}" in pub_events[0]["detail"]
    assert "message_id=5001" in pub_events[0]["detail"]
    assert "edited=0" in pub_events[0]["detail"]

    # A published item is never selected again and no second post is sent.
    second = await auto.run_cycle(now=BASE + 60)
    assert second.checked == 0
    assert len(llm.calls) == 1 and sender.calls == 1


@pytest.mark.asyncio
async def test_auto_review_minor_edit_publishes_new_version(repo, settings):
    item_id = make_item(repo, 1, message_id=502)
    llm = FakeReviewLLM([edit_decision()])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    report = await auto.run_cycle(now=BASE)
    assert report.checked == 1 and report.edited == 1 and report.published == 1
    item = repo.get_item(item_id)
    assert item["status"] == Status.PUBLISHED.value
    assert item["version"] == 2
    assert item["title_fa"] == SAMPLE_TITLE + "!"
    assert "به تدریج" in item["body_fa"]
    assert item["auto_review_version"] == 2
    assert item["auto_review_verdict"] == "edited"
    assert item["auto_review_reason"] == "اصلاح نگارشی جزئی"
    version_row = repo.db.query_one(
        "SELECT origin FROM item_versions WHERE item_id=? AND version=2", (item_id,)
    )
    assert version_row["origin"] == "auto_edit"
    assert sender.calls == 1
    assert "اوپن‌ای‌آی مدل تازه‌ای معرفی کرد!" in sender.deliveries[0].plain

    edit = bot.edits[-1]
    assert "🤖 ناظر خودکار: متن ویرایش و در کانال منتشر شد" in edit["text"]
    assert "شناسهٔ پیام: 5001" in " ".join(edit["text"].split()) or "5001" in edit["text"]
    assert edit["reply_markup"] is None

    kinds = [e["kind"] for e in events(repo)]
    assert "auto_edit" in kinds and "auto_publish" in kinds
    pub_detail = events(repo, "auto_publish")[0]["detail"]
    assert f"version=2" in pub_detail and "edited=1" in pub_detail
    audit_edit = events(repo, "auto_edit")[0]
    assert f"item={item_id}" in audit_edit["detail"]
    assert "version=2" in audit_edit["detail"]


@pytest.mark.asyncio
async def test_auto_review_nonminor_edit_holds_with_admin_keyboard(repo, settings):
    item_id = make_item(repo, 1, message_id=503)
    bad = edit_decision(body=SAMPLE_BODY.replace("۳۰", "۴۰"))
    llm = FakeReviewLLM([bad])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    report = await auto.run_cycle(now=BASE)
    assert report.held == 1 and report.published == 0
    item = repo.get_item(item_id)
    assert item["status"] == Status.PENDING_REVIEW.value
    assert item["version"] == 1
    assert item["title_fa"] == SAMPLE_TITLE
    assert item["auto_review_verdict"] == "held"
    assert "جزئی/معتبر نبود" in item["auto_review_reason"]
    assert sender.calls == 0 and repo.get_publish_log(item_id) is None
    assert len(bot.edits) == 1
    edit = bot.edits[0]
    assert "🔎 ناظر خودکار: نیاز به بررسی ادمین" in edit["text"]
    callbacks = [data for _, data in edit_buttons(edit)]
    assert f"rv:approve:{item_id}:1" in callbacks
    assert "auto_hold" in [e["kind"] for e in events(repo)]

    # Held version is not re-reviewed until the admin creates a new version.
    second = await auto.run_cycle(now=BASE + 600)
    assert second.checked == 0
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_auto_review_llm_hold_skips_same_version_until_new_version(
    repo, settings
):
    item_id = make_item(repo, 1, message_id=504)
    llm = FakeReviewLLM([hold_decision("مشکوک به تناقض"), publish_decision()])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    report = await auto.run_cycle(now=BASE)
    assert report.held == 1 and report.published == 0
    item = repo.get_item(item_id)
    assert item["status"] == Status.PENDING_REVIEW.value
    assert item["auto_review_verdict"] == "held"
    assert item["auto_review_reason"] == "مشکوک به تناقض"
    assert sender.calls == 0
    assert "🔎 ناظر خودکار: نیاز به بررسی ادمین" in bot.edits[-1]["text"]
    callbacks = [data for _, data in edit_buttons(bot.edits[-1])]
    assert f"rv:approve:{item_id}:1" in callbacks

    again = await auto.run_cycle(now=BASE + 300)
    assert again.checked == 0 and len(llm.calls) == 1

    # Admin edit bumps the version; next cycle reviews and publishes the new version.
    ok, new_version, _ = repo.apply_admin_edit(
        item_id, 1, SAMPLE_BODY + "\n\nپاراگراف چهارم کوتاه.", now=BASE + 301
    )
    assert ok and new_version == 2
    assert repo.get_item(item_id)["auto_review_verdict"] is None

    final = await auto.run_cycle(now=BASE + 302)
    assert final.checked == 1 and final.published == 1
    fresh = repo.get_item(item_id)
    assert fresh["status"] == Status.PUBLISHED.value
    assert fresh["version"] == 2
    assert fresh["auto_review_version"] == 2
    assert fresh["auto_review_verdict"] == "published"
    assert sender.calls == 1
    assert len(llm.calls) == 2


@pytest.mark.asyncio
async def test_auto_review_deterministic_duplicate_rejects_without_llm(
    repo, settings
):
    published = make_published(
        repo, 1, title_fa="اوپن‌ای‌آی مدل تازه‌ای معرفی کرد"
    )
    current = make_item(
        repo, 2, title_fa="اوپن‌ای‌آی مدل تازه‌ای معرفی کرد!", message_id=505
    )
    llm = FakeReviewLLM([])  # must not be called
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    report = await auto.run_cycle(now=BASE)
    assert report.checked == 1 and report.duplicates == 1
    assert report.published == 0 and report.errors == 0
    item = repo.get_item(current)
    assert item["status"] == Status.REJECTED.value
    assert item["reject_reason"] == "auto_duplicate"
    assert item["auto_review_version"] == 1
    assert item["auto_review_verdict"] == "duplicate"
    assert f"#{published}" in item["auto_review_reason"]
    assert "شباهت عنوان" in item["auto_review_reason"]
    assert sender.calls == 0 and llm.calls == []
    assert repo.get_publish_log(current) is None

    seen_rows = repo.db.query_all(
        "SELECT key, reason, expires_at FROM seen WHERE item_id = ?", (current,)
    )
    assert seen_rows and all(row["reason"] == "auto_duplicate" for row in seen_rows)
    assert all(row["expires_at"] == BASE + 7 * 86400 for row in seen_rows)
    assert len(seen_rows) >= 2

    assert len(bot.edits) == 1
    edit = bot.edits[0]
    assert "🤖 ناظر خودکار: تکراری تشخیص داده شد" in edit["text"]
    assert f"#{published}" in edit["text"]
    assert edit["reply_markup"] is None

    dup_event = events(repo, "auto_duplicate")[0]
    assert f"item={current}" in dup_event["detail"]
    assert f"duplicate_of={published}" in dup_event["detail"]
    # The published card is untouched.
    assert repo.get_item(published)["status"] == Status.PUBLISHED.value


@pytest.mark.asyncio
async def test_auto_review_older_card_wins_against_newer_queued_duplicate(
    repo, settings
):
    older = make_item(
        repo, 1, title_fa="اوپن‌ای‌آی مدل تازه‌ای معرفی کرد",
        source_title="OpenAI introduces a new language model for developers",
        message_id=506,
    )
    newer = make_item(
        repo, 2, title_fa="اوپن‌ای‌آی مدل تازه‌ای معرفی کرد",
        source_title="New language model introduced by OpenAI",
        message_id=507,
    )
    llm = FakeReviewLLM([publish_decision()])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    report = await auto.run_cycle(now=BASE)
    assert report.checked == 2 and report.published == 1 and report.duplicates == 1
    assert len(llm.calls) == 1
    assert repo.get_item(older)["status"] == Status.PUBLISHED.value
    assert sender.calls == 1 and sender.items == [older]
    latest = repo.get_item(newer)
    assert latest["status"] == Status.REJECTED.value
    assert latest["reject_reason"] == "auto_duplicate"
    assert f"#{older}" in latest["auto_review_reason"]
    assert len(bot.edits) == 2


@pytest.mark.asyncio
async def test_auto_review_llm_duplicate_requires_real_candidate_reference(
    repo, settings
):
    published = make_published(
        repo, 1, title_fa="خبر کاملاً متفاوت دربارهٔ بازار خودرو و انرژی",
        source_title="Car market and energy news",
    )
    current = make_item(
        repo, 2, title_fa="اوپن‌ای‌آی مدل تازه‌ای معرفی کرد",
        source_title="OpenAI launches new model", message_id=508,
    )
    llm = FakeReviewLLM([duplicate_decision(published)])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    report = await auto.run_cycle(now=BASE)
    assert report.duplicates == 1 and report.held == 0
    item = repo.get_item(current)
    assert item["status"] == Status.REJECTED.value
    assert item["reject_reason"] == "auto_duplicate"
    assert item["auto_review_verdict"] == "duplicate"
    assert f"#{published}" in item["auto_review_reason"]
    assert sender.calls == 0
    assert "تکراری تشخیص داده شد" in bot.edits[-1]["text"]
    assert events(repo, "auto_duplicate")[0]["detail"].count(
        f"duplicate_of={published}"
    ) == 1

    # A reference to an item outside the supplied candidate list is not trusted.
    current2 = make_item(repo, 3, message_id=509)
    llm.outcomes.append(duplicate_decision(999999))
    report2 = await auto.run_cycle(now=BASE + 5)
    assert report2.held == 1 and report2.duplicates == 0
    item2 = repo.get_item(current2)
    assert item2["status"] == Status.PENDING_REVIEW.value
    assert item2["auto_review_verdict"] == "held"
    assert "ارجاع معتبر" in item2["auto_review_reason"]
    assert "🔎 ناظر خودکار: نیاز به بررسی ادمین" in bot.edits[-1]["text"]
    callbacks = [data for _, data in edit_buttons(bot.edits[-1])]
    assert f"rv:approve:{current2}:1" in callbacks


@pytest.mark.asyncio
async def test_auto_review_errors_backoff_then_hold_and_never_double_count(
    repo, settings
):
    item_id = make_item(repo, 1, message_id=510)
    llm = FakeReviewLLM([
        ValueError("invalid output: bad json"),
        AllModelsFailed("all targets failed: timeout"),
        ValueError("invalid output: unclear verdict"),
    ])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    first = await auto.run_cycle(now=BASE)
    assert first.errors == 1 and first.held == 0 and first.published == 0
    row = repo.get_item(item_id)
    assert row["auto_review_version"] == 1
    assert row["auto_review_verdict"] == "error"
    assert row["auto_review_attempts"] == 1
    assert row["auto_review_next_at"] == BASE + 300
    assert row["auto_review_reason"] == "ValueError: invalid output: bad json"
    assert sender.calls == 0 and bot.edits == []
    first_event = events(repo, "auto_review_error")[-1]["detail"]
    assert "attempts=1" in first_event and "verdict=error" in first_event

    # Before next_at the error item is not retried.
    early = await auto.run_cycle(now=BASE + 299)
    assert early.checked == 0 and len(llm.calls) == 1

    second = await auto.run_cycle(now=BASE + 300)
    assert second.errors == 1 and second.held == 0
    row = repo.get_item(item_id)
    assert row["auto_review_attempts"] == 2
    assert row["auto_review_verdict"] == "error"
    assert row["auto_review_next_at"] == BASE + 300 + 600

    early2 = await auto.run_cycle(now=BASE + 899)
    assert early2.checked == 0 and len(llm.calls) == 2

    third = await auto.run_cycle(now=BASE + 900)
    assert third.errors == 1 and third.held == 1 and third.published == 0
    row = repo.get_item(item_id)
    assert row["status"] == Status.PENDING_REVIEW.value
    assert row["auto_review_version"] == 1
    assert row["auto_review_verdict"] == "held"
    assert row["auto_review_attempts"] == 3
    assert row["auto_review_next_at"] is None
    assert sender.calls == 0
    assert len(bot.edits) == 1
    assert "⚠️ ناظر خودکار نتوانست این خبر را بررسی کند" in bot.edits[0]["text"]
    callbacks = [data for _, data in edit_buttons(bot.edits[0])]
    assert f"rv:approve:{item_id}:1" in callbacks
    last_event = events(repo, "auto_review_error")[-1]["detail"]
    assert "attempts=3" in last_event and "verdict=held" in last_event

    # Held version is not retried at all.
    later = await auto.run_cycle(now=BASE + 100_000)
    assert later.checked == 0 and len(llm.calls) == 3 and sender.calls == 0


@pytest.mark.asyncio
async def test_auto_review_error_handler_failure_is_not_retried_or_double_counted(
    repo, settings, monkeypatch
):
    make_item(repo, 1, message_id=511)
    llm = FakeReviewLLM([AllModelsFailed("llm down")])
    auto, sender, _bot = build_auto_publisher(repo, settings, llm)
    handled: list[tuple[int, int]] = []

    async def broken_handler(item_id, version, detail, now, report):
        handled.append((item_id, version))
        raise RuntimeError("sqlite temporarily locked")

    monkeypatch.setattr(auto, "_handle_review_error", broken_handler)
    report = await auto.run_cycle(now=BASE)
    assert report.errors == 1
    assert len(handled) == 1  # the outer cycle handler must not run a second time
    assert len(llm.calls) == 1 and sender.calls == 0


@pytest.mark.asyncio
async def test_auto_review_definite_and_ambiguous_publish_failures_never_auto_retry(
    repo, settings
):
    item_failed = make_item(repo, 1, message_id=512)
    llm = FakeReviewLLM([publish_decision("اول"), publish_decision("دوم")])
    auto, sender, bot = build_auto_publisher(
        repo, settings, llm, sender=FakeSender([fake_bad_request()])
    )

    report = await auto.run_cycle(now=BASE)
    assert report.publish_failed == 1 and report.published == 0
    failed = repo.get_item(item_failed)
    assert failed["status"] == Status.FAILED.value
    assert failed["auto_review_version"] == 1
    assert failed["auto_review_verdict"] == "failed"
    assert repo.get_publish_log(item_failed)["state"] == "failed_confirmed"
    assert "🤖 ناظر خودکار: انتشار ناموفق بود" in bot.edits[-1]["text"]
    callbacks = [data for _, data in edit_buttons(bot.edits[-1])]
    assert f"rv:retry:{item_failed}:1" in callbacks
    fail_event = events(repo, "auto_publish_failed")[-1]["detail"]
    assert "state=failed" in fail_event and f"item={item_failed}" in fail_event
    assert sender.calls == 1

    # Failed item is not selected again automatically; no auto-retry.
    again = await auto.run_cycle(now=BASE + 60)
    assert again.checked == 0 and sender.calls == 1 and len(llm.calls) == 1

    # Ambiguous failure is marked unconfirmed and has no retry button.
    item_ambiguous = make_item(repo, 2, message_id=513)
    auto2, sender2, bot2 = build_auto_publisher(
        repo, settings, llm, sender=FakeSender([TimeoutError("network timeout")])
    )
    report2 = await auto2.run_cycle(now=BASE + 120)
    assert report2.publish_failed == 1 and report2.published == 0
    ambiguous = repo.get_item(item_ambiguous)
    assert ambiguous["status"] == Status.FAILED.value
    assert ambiguous["auto_review_version"] == 1
    assert ambiguous["auto_review_verdict"] == "unconfirmed"
    assert repo.get_publish_log(item_ambiguous)["state"] == "unknown"
    assert "🤖 ناظر خودکار: وضعیت انتشار نامشخص است" in bot2.edits[-1]["text"]
    assert bot2.edits[-1]["reply_markup"] is None
    ambiguous_event = events(repo, "auto_publish_failed")[-1]["detail"]
    assert "state=unconfirmed" in ambiguous_event
    assert sender2.calls == 1

    again2 = await auto2.run_cycle(now=BASE + 600)
    assert again2.checked == 0 and sender2.calls == 1 and len(llm.calls) == 2


@pytest.mark.asyncio
async def test_auto_review_unknown_previous_publish_and_refused_claims(
    repo, settings
):
    # An existing unknown publish log makes the claim ambiguous: never retry, stay unconfirmed.
    item_unknown = make_item(repo, 1, message_id=514)
    repo.db.execute(
        "INSERT INTO publish_log(item_id, version, state, channel_id, claimed_at, error) "
        "VALUES(?, ?, 'unknown', ?, ?, ?)",
        (item_unknown, 1, settings.channel_id, BASE - 100, "previous unknown publish"),
    )
    llm = FakeReviewLLM([publish_decision()])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)
    report = await auto.run_cycle(now=BASE)
    assert report.publish_failed == 1 and report.published == 0
    item = repo.get_item(item_unknown)
    assert item["status"] == Status.APPROVED.value
    assert item["auto_review_version"] == 1
    assert item["auto_review_verdict"] == "unconfirmed"
    assert "ambiguous_previous_publish" in item["auto_review_reason"]
    assert sender.calls == 0
    assert "🤖 ناظر خودکار: وضعیت انتشار نامشخص است" in bot.edits[-1]["text"]
    assert "دوباره تلاش نکنید" in bot.edits[-1]["text"]
    assert bot.edits[-1]["reply_markup"] is None
    assert "reason=ambiguous_previous_publish" in events(
        repo, "auto_publish_failed"
    )[-1]["detail"]

    # A non-retryable publish_log state yields a refused outcome without retry keyboard.
    item_refused = make_item(
        repo, 2,
        title_fa="🤖 گوگل ابزار تازه‌ای برای توسعه‌دهندگان معرفی کرد",
        source_title="Google launches a new developer tool",
        message_id=515,
    )
    repo.db.execute(
        "INSERT INTO publish_log(item_id, version, state, channel_id, claimed_at) "
        "VALUES(?, ?, 'mystery', ?, ?)",
        (item_refused, 1, settings.channel_id, BASE - 100),
    )
    llm.outcomes.append(publish_decision("دوم"))
    report2 = await auto.run_cycle(now=BASE + 10)
    assert report2.publish_failed == 1 and report2.published == 0
    refused = repo.get_item(item_refused)
    assert refused["status"] == Status.APPROVED.value
    assert refused["auto_review_version"] == 1
    assert refused["auto_review_verdict"] == "refused"
    assert "bad_publish_state" in refused["auto_review_reason"]
    assert sender.calls == 0
    assert "🤖 ناظر خودکار: انتشار انجام نشد (bad_publish_state)" in bot.edits[-1]["text"]
    assert bot.edits[-1]["reply_markup"] is None
    assert "state=refused" in events(repo, "auto_publish_failed")[-1]["detail"]

    # Neither refused/approved nor unconfirmed items are re-reviewed automatically.
    final = await auto.run_cycle(now=BASE + 100)
    assert final.checked == 0 and sender.calls == 0 and len(llm.calls) == 2


@pytest.mark.asyncio
async def test_auto_review_ignores_result_after_admin_change_and_guards_card(
    repo, settings
):
    item_id = make_item(repo, 1, message_id=516)
    bot = FakeBot()
    sender = FakeSender()

    class RacingLLM(FakeReviewLLM):
        async def generate_json(self, messages, *, purpose="auto_review",
                                validator=None, max_tokens=None, context=""):
            self.calls.append({"purpose": purpose})
            ok, version, _ = repo.apply_admin_edit(
                item_id, 1, SAMPLE_BODY + "\n\nپاراگراف تازهٔ ادمین.", now=BASE + 1
            )
            assert ok and version == 2
            parsed = validator(publish_decision("قدیمی")) if validator else publish_decision()
            return parsed, SimpleNamespace(text="{}", provider_id="fake", model="fake")

    llm = RacingLLM([])
    auto = AutoPublisher(
        repo, settings, bot, llm, Publisher(repo, settings, send_post=sender)
    )
    report = await auto.run_cycle(now=BASE)
    assert report.checked == 1 and report.published == 0
    item = repo.get_item(item_id)
    assert item["status"] == Status.PENDING_REVIEW.value
    assert item["version"] == 2
    assert "ادمین" in item["body_fa"]
    assert item["auto_review_version"] is None
    assert sender.calls == 0
    assert bot.edits == []
    assert events(repo, "auto_review_skipped")[-1]["detail"].endswith(
        "detail=concurrent_change"
    )

    # Direct stale card refresh is also refused by version/status guards.
    await auto._refresh_card(
        item_id, "HEADER", None,
        expected_version=1, expected_statuses=(Status.PENDING_REVIEW.value,)
    )
    await auto._refresh_card(
        item_id, "HEADER", None,
        expected_version=2, expected_statuses=(Status.PUBLISHED.value,)
    )
    assert bot.edits == []
    await auto._refresh_card(
        item_id, "HEADER", None,
        expected_version=2, expected_statuses=(Status.PENDING_REVIEW.value,)
    )
    assert len(bot.edits) == 1 and "HEADER" in bot.edits[0]["text"]

    # The new admin version is eligible for the next cycle.
    fresh_llm = FakeReviewLLM([publish_decision()])
    auto.llm = fresh_llm
    report2 = await auto.run_cycle(now=BASE + 10)
    assert report2.checked == 1 and report2.published == 1
    published = repo.get_item(item_id)
    assert published["status"] == Status.PUBLISHED.value
    assert published["version"] == 2
    assert sender.calls == 1


@pytest.mark.asyncio
async def test_auto_review_approve_refused_and_winner_owns_card(repo, settings):
    item_id = make_item(repo, 1, message_id=517)
    llm = FakeReviewLLM([])
    auto, sender, bot = build_auto_publisher(repo, settings, llm)

    # Another handler already rejected the item: approve is refused and nothing is overwritten.
    assert repo.reject_item(
        item_id, 1, "rejected_by_admin", cooldown_until=BASE + 86400, now=BASE
    ) is True
    await auto._publish(
        item_id, 1, "reason", BASE, AutoReviewReport(), edited=False
    )
    assert sender.calls == 0 and bot.edits == []
    skipped = events(repo, "auto_publish_skipped")[-1]["detail"]
    assert "detail=approve_refused" in skipped and "status=rejected" in skipped
    assert repo.get_item(item_id)["status"] == Status.REJECTED.value

    # If a concurrent winner publishes while our claim is refused, its card is left untouched.
    item2 = make_item(repo, 2, message_id=518)
    auto2, sender2, bot2 = build_auto_publisher(repo, settings, FakeReviewLLM([]))

    async def losing_publish(item_id_arg, version_arg):
        repo.update_fields(item_id_arg, {"status": Status.REJECTED.value}, now=BASE + 7)
        return PublishResult(status="rejected", detail="already_published")

    async def fake_publish(item_id_arg, version_arg):
        return await losing_publish(item_id_arg, version_arg)

    auto2.publisher.publish_approved = fake_publish  # type: ignore[method-assign]
    await auto2._publish(
        item2, 1, "reason", BASE + 5, AutoReviewReport(), edited=False
    )
    assert bot2.edits == []
    skipped2 = events(repo, "auto_publish_skipped")[-1]["detail"]
    assert "status=rejected" in skipped2 or "plog=" in skipped2
    assert repo.get_item(item2)["status"] == Status.REJECTED.value


@pytest.mark.asyncio
async def test_auto_review_pause_disabled_max_per_cycle_and_no_daily_cap(
    repo, settings
):
    titles = (
        (
            "🤖 اوپن‌ای‌آی مدل زبانی تازه‌ای معرفی کرد",
            "OpenAI unveils a new language model",
        ),
        (
            "🚀 ناسا تصاویر مدار جدید مریخ را منتشر کرد",
            "NASA releases fresh Mars orbiter images",
        ),
        (
            "💡 پژوهشگران باتری خورشیدی ارزان‌تری ساختند",
            "Researchers build a cheaper solar battery",
        ),
    )
    ids = [
        make_item(
            repo, n,
            title_fa=titles[n - 1][0],
            source_title=titles[n - 1][1],
            message_id=600 + n,
        )
        for n in range(1, 4)
    ]
    limited_settings = dataclasses.replace(settings, auto_publish_max_per_cycle=2)
    llm = FakeReviewLLM([publish_decision("اول"), publish_decision("دوم"),
                         publish_decision("سوم")])
    auto, sender, _bot = build_auto_publisher(repo, limited_settings, llm)

    repo.set_paused(True)
    paused_report = await auto.run_cycle(now=BASE)
    assert paused_report.checked == 0 and llm.calls == [] and sender.calls == 0
    repo.set_paused(False)

    disabled = dataclasses.replace(settings, auto_publish_enabled=False)
    disabled_auto, disabled_sender, _ = build_auto_publisher(
        repo, disabled, FakeReviewLLM([])
    )
    disabled_report = await disabled_auto.run_cycle(now=BASE)
    assert disabled_report.checked == 0 and disabled_sender.calls == 0

    first = await auto.run_cycle(now=BASE)
    assert first.checked == 2 and first.published == 2
    assert len(llm.calls) == 2 and sender.calls == 2
    assert repo.get_item(ids[0])["status"] == Status.PUBLISHED.value
    assert repo.get_item(ids[1])["status"] == Status.PUBLISHED.value
    assert repo.get_item(ids[2])["status"] == Status.PENDING_REVIEW.value

    second = await auto.run_cycle(now=BASE + 60)
    assert second.checked == 1 and second.published == 1
    assert len(llm.calls) == 3 and sender.calls == 3
    assert all(repo.get_item(i)["status"] == Status.PUBLISHED.value for i in ids)

    # No daily cap: a subsequent cycle on the same day continues auto-publishing.
    extra = make_item(
        repo, 4,
        title_fa="🤖 سرویس ابری تازه‌ای برای شرکت‌ها عرضه شد",
        source_title="A new cloud service launches for companies",
        message_id=604,
    )
    llm.outcomes.append(publish_decision("چهارم"))
    third = await auto.run_cycle(now=BASE + 120)
    assert third.checked == 1 and third.published == 1
    assert repo.get_item(extra)["status"] == Status.PUBLISHED.value
    assert sender.calls == 4


@pytest.mark.asyncio
async def test_auto_review_sanitizes_secrets_in_storage_cards_events_and_logs(
    repo, settings, caplog
):
    token = TEST_ENV["TELEGRAM_BOT_TOKEN"]
    api_key = TEST_ENV["OPENAI_COMPATIBLE_API_KEY"]
    secret_repo = Repository(repo.db, secrets=settings.secrets())
    hold_item = make_item(secret_repo, 1, message_id=610)
    error_item = make_item(
        secret_repo, 2,
        title_fa="🤖 شرکت خودروسازی از باتری تازه رونمایی کرد",
        source_title="Carmaker unveils a new battery",
        message_id=611,
    )
    hold_reason = (
        f"بررسی {token} {api_key} https://example.com/a?token=CARDLEAK"
    )
    error_text = (
        f"AllModelsFailed: boom {token} {api_key} https://example.com/b?token=ERRLEAK"
    )
    llm = FakeReviewLLM([hold_decision(hold_reason), AllModelsFailed(error_text)])
    auto, sender, bot = build_auto_publisher(secret_repo, settings, llm)

    with caplog.at_level(logging.WARNING):
        report = await auto.run_cycle(now=BASE)
    assert report.held == 1 and report.errors == 1 and sender.calls == 0

    stored_hold = secret_repo.get_item(hold_item)
    stored_error = secret_repo.get_item(error_item)
    dumped = " ".join(
        str(stored_hold.get(k) or "") for k in (
            "auto_review_reason", "title_fa", "body_fa",
        )
    ) + " " + " ".join(
        str(stored_error.get(k) or "") for k in (
            "auto_review_reason", "title_fa", "body_fa",
        )
    )
    event_text = " ".join(str(e["detail"]) for e in events(secret_repo))
    card_text = " ".join(str(edit["text"]) for edit in bot.edits)
    for stream in (dumped, event_text, card_text, caplog.text):
        for secret in (token, api_key, "CARDLEAK", "ERRLEAK"):
            assert secret not in stream
    assert "***REDACTED***" in stored_hold["auto_review_reason"]
    assert "***REDACTED***" in stored_error["auto_review_reason"]
    assert "***REDACTED***" in card_text
    assert len(bot.edits) == 1
    assert "🔎 ناظر خودکار: نیاز به بررسی ادمین" in bot.edits[0]["text"]
