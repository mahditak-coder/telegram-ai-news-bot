from __future__ import annotations

import dataclasses

import httpx
import pytest
import yaml

import app.main as main_mod
import app.pipeline as pipeline_mod
from app.config import (
    ConfigError,
    ImageGenConfig,
    ProviderConfig,
    SourceConfig,
    load_settings,
)
from app.doctor import exit_code, run_doctor
from app.pipeline import Processor
from app.repository import QUEUE_AGING_SECONDS, Status
from conftest import TEST_ENV, insert_item
from test_doctor_sources import FakeBot, FakeLLM
from test_pipeline import FakeLLM as PipelineFakeLLM


def _base_config() -> dict:
    return {
        "app": {
            "timezone": "UTC",
            "log_level": "LOUD",
            "log_max_bytes": 1,
            "log_backup_count": 0,
        },
        "llm": {
            "retry_base_seconds": 200,
            "retry_max_seconds": 1,
            "chain": [
                {
                    "id": "subq",
                    "enabled": True,
                    "base_url_env": "OPENAI_COMPATIBLE_BASE_URL",
                    "api_key_env": "OPENAI_COMPATIBLE_API_KEY",
                    "models_env": "OPENAI_COMPATIBLE_MODELS",
                    "retries_per_model": 99,
                    "timeout_seconds": 0,
                    "scoring_max_tokens": 0,
                    "rewrite_max_tokens": 999999,
                    "probe_max_tokens": 0,
                }
            ],
        },
        "collection": {
            "interval_minutes": 0,
            "concurrency": 999,
            "request_timeout_seconds": 9999,
            "max_age_hours": 0,
            "max_summary_chars": -5,
            "user_agent": "   ",
        },
        "processing": {
            "interval_minutes": 0,
            "score_batch_size": 0,
            "score_batches_per_cycle": 0,
            "rewrite_per_cycle": 0,
            "stale_after_hours": 0,
            "min_score": 999,
            "max_attempts": 0,
        },
        "dedup": {
            "title_similarity_threshold": 5,
            "compare_window_hours": 0,
            "rejected_cooldown_days": 9999,
        },
        "review": {
            "card_delay_seconds": 999,
            "retry_base_seconds": 9999,
            "retry_max_seconds": 1,
            "text_limit": 10,
            "photo_caption_limit": 5000,
        },
        "health": {
            "daily_report_time": "06:00",
            "feeds_ok_ratio_warn": 5,
        },
        "images": {
            "max_bytes": 999_999_999,
            "download_timeout_seconds": 0,
            "og_image": {
                "max_bytes": 999_999_999,
                "min_score": 99,
                "timeout_seconds": 0,
                "enabled": True,
            },
            "generated": {
                "enabled": True,
                "base_url": "",
                "api_key_env": "MISSING_IMAGE_API_KEY",
                "model": "",
                "timeout_seconds": 0,
            },
        },
        "maintenance": {
            "retention_days": 0,
            "interval_hours": 0,
        },
        "sources": {
            "unverified_below": 5,
            "list": [],
        },
    }


def _write_config(tmp_path, data: dict):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return cfg


def _env() -> dict[str, str]:
    return {**TEST_ENV, "TIMEZONE": "UTC"}


def test_load_settings_clamps_untrusted_tuning_and_normalizes_bad_values(tmp_path):
    cfg = _write_config(tmp_path, _base_config())
    s = load_settings(base_dir=tmp_path, config_file=cfg, env=_env())

    # Validation policy: numeric tuning values are parsed/clamped, never crash startup.
    assert s.timezone == "UTC"
    assert s.log_level == "INFO"
    assert s.log_max_bytes == 1024
    assert s.log_backup_count == 1
    assert s.interval_minutes == 1
    assert s.collect_concurrency == 20
    assert s.request_timeout_seconds == 120.0
    assert s.max_age_hours == 1.0
    assert s.max_summary_chars == 50
    assert s.user_agent.strip()
    assert s.process_interval_minutes == 1
    assert s.score_batch_size == 1
    assert s.score_batches_per_cycle == 1
    assert s.rewrite_per_cycle == 1
    assert s.stale_after_hours == 0.1
    assert s.min_score == 10.0
    assert s.max_attempts == 1
    assert s.card_delay_seconds == 60.0
    assert s.review_retry_base_seconds == 3600.0
    assert s.review_retry_max_seconds == 3600.0
    assert s.text_limit == 100
    assert s.photo_caption_limit == 1024
    assert s.title_similarity_threshold == 1.0
    assert s.compare_window_hours == 1.0
    assert s.rejected_cooldown_days == 365.0
    assert s.feeds_ok_ratio_warn == 1.0
    assert s.unverified_below == 1.0
    assert s.maintenance_retention_days == 1.0
    assert s.maintenance_interval_hours == 1.0
    assert s.image_max_bytes == 5_000_000
    assert s.image_download_timeout_seconds == 1.0
    assert s.image_og_max_bytes == 10_000_000
    assert s.image_og_min_score == 10.0
    assert s.image_og_timeout_seconds == 1.0
    assert s.llm_retry_base_seconds == 200.0
    assert s.llm_retry_max_seconds == 200.0
    assert len(s.chain) == 1
    provider = s.chain[0]
    assert provider.retries_per_model == 10
    assert provider.timeout_seconds == 1.0
    assert provider.scoring_max_tokens == 1
    assert provider.rewrite_max_tokens == 100_000
    assert provider.probe_max_tokens == 1
    # Missing image-service credentials force the optional generator off safely.
    assert s.image_gen.enabled is False
    assert s.image_gen.disabled_reason
    assert s.image_gen.size == "1280x720"
    assert not hasattr(s.image_gen, "label")

    # Clamped settings are accepted by validate(); the scheduler never sees bad numbers.
    s.validate()


def test_image_generation_config_loads_16_9_and_hides_api_key(tmp_path):
    data = _base_config()
    data["images"]["generated"] = {
        "enabled": True,
        "base_url_env": "IMAGE_API_BASE_URL",
        "api_key_env": "IMAGE_API_KEY",
        "model_env": "IMAGE_API_MODEL",
        "size": "1280x720",
        "timeout_seconds": 120,
    }
    cfg = _write_config(tmp_path, data)
    env = {
        **_env(),
        "IMAGE_API_BASE_URL": "https://images.test/v1",
        "IMAGE_API_KEY": "img-super-secret-key-123456",
        "IMAGE_API_MODEL": "img-model",
    }
    s = load_settings(base_dir=tmp_path, config_file=cfg, env=env)
    s.validate()
    assert s.image_gen.enabled is True
    assert s.image_gen.provider == "openai"
    assert s.image_gen.base_url == "https://images.test/v1"
    assert s.image_gen.model == "img-model"
    assert s.image_gen.size == "1280x720"
    assert "img-super-secret-key-123456" not in repr(s)
    assert "img-super-secret-key-123456" in s.secrets()


def test_image_generation_config_supports_cloudflare_provider_and_rejects_unknown(tmp_path):
    data = _base_config()
    data["images"]["generated"] = {
        "enabled": True,
        "provider": "openai",
        "provider_env": "IMAGE_API_PROVIDER",
        "base_url_env": "IMAGE_API_BASE_URL",
        "api_key_env": "IMAGE_API_KEY",
        "model_env": "IMAGE_API_MODEL",
        "size": "1280x720",
        "timeout_seconds": 120,
    }
    cfg = _write_config(tmp_path, data)
    env = {
        **_env(),
        "IMAGE_API_PROVIDER": "cloudflare",
        "IMAGE_API_BASE_URL": "https://api.cloudflare.com/client/v4/accounts/acc123/ai/run",
        "IMAGE_API_KEY": "cf-super-secret-token-123456",
        "IMAGE_API_MODEL": "@cf/leonardo/lucid-origin",
    }
    s = load_settings(base_dir=tmp_path, config_file=cfg, env=env)
    s.validate()
    assert s.image_gen.enabled is True
    assert s.image_gen.provider == "cloudflare"
    assert s.image_gen.model == "@cf/leonardo/lucid-origin"
    assert "cf-super-secret-token-123456" not in repr(s)
    assert "cf-super-secret-token-123456" in s.secrets()

    bad = dataclasses.replace(
        s, image_gen=dataclasses.replace(s.image_gen, provider="unknown-provider")
    )
    with pytest.raises(ConfigError, match="provider"):
        bad.validate()


def test_invalid_timezone_rejected_and_malformed_daily_report_time_blocked_by_validate(tmp_path):
    cfg = _write_config(tmp_path, _base_config())
    bad_tz_env = {**_env(), "TIMEZONE": "Mars/Olympus"}
    with pytest.raises(ConfigError, match="Invalid timezone"):
        load_settings(base_dir=tmp_path, config_file=cfg, env=bad_tz_env)

    data = _base_config()
    data["health"]["daily_report_time"] = "25:99"
    cfg2 = _write_config(tmp_path, data)
    loaded = load_settings(base_dir=tmp_path, config_file=cfg2, env=_env())
    assert loaded.daily_report_time == "25:99"  # loader stays safe; validation rejects
    with pytest.raises(ConfigError, match="daily_report_time"):
        loaded.validate()


def test_validate_rejects_out_of_range_and_malformed_settings(settings):
    provider = settings.chain[0]
    invalid_fields = [
        {"timezone": "Not/A_Zone"},
        {"interval_minutes": 0},
        {"interval_minutes": True},
        {"interval_minutes": "12"},
        {"collect_concurrency": 0},
        {"request_timeout_seconds": 0},
        {"max_age_hours": 9999},
        {"max_summary_chars": 10},
        {"user_agent": "   "},
        {"log_level": "VERBOSE"},
        {"log_max_bytes": 100},
        {"log_backup_count": 0},
        {"process_interval_minutes": 0},
        {"score_batch_size": 0},
        {"score_batches_per_cycle": 0},
        {"rewrite_per_cycle": 0},
        {"stale_after_hours": 0},
        {"min_score": 11},
        {"max_attempts": 0},
        {"card_delay_seconds": 999},
        {"review_retry_base_seconds": 1000, "review_retry_max_seconds": 10},
        {"llm_retry_base_seconds": 10, "llm_retry_max_seconds": 1},
        {"text_limit": 5000},
        {"text_limit": "4096"},
        {"photo_caption_limit": 2000},
        {"image_max_bytes": 9_000_000},
        {"image_og_max_bytes": 20_000_000},
        {"image_og_min_score": 99},
        {"image_download_timeout_seconds": 0},
        {"image_gen": ImageGenConfig(enabled=True, base_url="", api_key="", model="")},
        {
            "image_gen": ImageGenConfig(
                enabled=True, base_url="ftp://images.test/v1", api_key="img-key-123456", model="m"
            )
        },
        {
            "image_gen": ImageGenConfig(
                enabled=True, base_url="https://images.test/v1",
                api_key="img-key-123456", model="m", size="square",
            )
        },
        {"daily_report_time": "25:00"},
        {"daily_report_time": "06:60"},
        {"daily_report_time": "6:0"},
        {"daily_report_time": "not-a-time"},
        {"title_similarity_threshold": 2},
        {"unverified_below": 2},
        {"feeds_ok_ratio_warn": 2},
        {"maintenance_retention_days": 0},
        {"maintenance_interval_hours": 0},
        {"channel_handle": "not a valid handle"},
        {"channel_handle": ""},
        {"chain": (dataclasses.replace(provider, api_key=""),)},
        {"chain": (dataclasses.replace(provider, base_url=""),)},
        {"chain": (dataclasses.replace(provider, base_url="file:///tmp/x"),)},
        {"chain": (dataclasses.replace(provider, models=()),)},
        {
            "sources": (
                SourceConfig(
                    id="unsupported", name="Unsupported", url="https://x.test/feed",
                    fetch_method="html_custom", enabled=True,
                ),
            )
        },
    ]
    for change in invalid_fields:
        bad = dataclasses.replace(settings, **change)
        with pytest.raises(ConfigError):
            bad.validate()


def test_channel_handle_defaults_normalizes_and_validates(tmp_path):
    cfg = _write_config(tmp_path, _base_config())
    s = load_settings(base_dir=tmp_path, config_file=cfg, env=_env())
    assert s.channel_handle == "@DigiVerc"
    s.validate()

    data = _base_config()
    data["app"]["channel_handle"] = "  My_Channel  "
    cfg2 = _write_config(tmp_path, data)
    s2 = load_settings(base_dir=tmp_path, config_file=cfg2, env=_env())
    assert s2.channel_handle == "@My_Channel"
    s2.validate()

    data["app"]["channel_handle"] = "bad handle"
    cfg3 = _write_config(tmp_path, data)
    s3 = load_settings(base_dir=tmp_path, config_file=cfg3, env=_env())
    with pytest.raises(ConfigError, match="channel_handle"):
        s3.validate()


@pytest.mark.asyncio
async def test_run_bot_validates_before_creating_db_or_logs(settings):
    bad = dataclasses.replace(settings, daily_report_time="25:00")
    with pytest.raises(ConfigError, match="daily_report_time"):
        await main_mod.run_bot(bad)
    assert not settings.db_path.exists()
    assert not settings.log_dir.exists()


@pytest.mark.asyncio
async def test_doctor_reports_invalid_config_as_failed_check(repo, settings):
    bad = dataclasses.replace(settings, daily_report_time="25:00", sources=())
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))) as client:
        results = await run_doctor(bad, repo=repo, bot=FakeBot(), llm=FakeLLM(), client=client)
    by_key = {r.key: r for r in results}
    assert by_key["config"].ok is False
    assert "پیکربندی نامعتبر" in by_key["config"].detail
    assert "daily_report_time" in by_key["config"].detail
    assert exit_code(results) == 1


def test_unscored_queue_aging_prevents_starvation_under_continuous_fresh_inflow(repo):
    base = 1_800_000_000
    old_id = insert_item(
        repo, url="https://example.com/old-unscored", title="Old AI story waiting in queue",
        published_at=base - 7200, fetched_at=base - 7200,
    )
    fresh_ids = []
    for i in range(5):
        fresh_ids.append(insert_item(
            repo, url=f"https://example.com/fresh-{i}", title=f"Fresh AI story number {i}",
            published_at=base - i, fetched_at=base,
        ))
    assert repo.get_item(old_id)["updated_at"] == base - 7200
    # The old item is in the aged bucket and precedes every fresh item even with limit=1.
    rows = repo.get_unscored(1, now=base)
    assert [r["id"] for r in rows] == [old_id]
    # Simulate continuous fresh inflow over subsequent cycles: aged item still wins.
    for step in range(1, 6):
        insert_item(
            repo, url=f"https://example.com/inflow-{step}",
            title=f"Continuous inflow AI story {step}",
            published_at=base + step, fetched_at=base + step,
        )
        picked = repo.get_unscored(1, now=base + step)
        assert picked[0]["id"] == old_id
    # All items remain in the queue; aging is a priority bucket, not a cutoff/drop.
    queued = [r["id"] for r in repo.get_unscored(20, now=base)]
    assert old_id in queued and fresh_ids[0] in queued
    assert QUEUE_AGING_SECONDS == 3600


def test_rewrite_queue_aging_keeps_urgent_first_and_prevents_starvation(repo):
    base = 1_800_000_000
    old_id = insert_item(
        repo, url="https://example.com/old-scored", title="Old scored AI story",
        published_at=base - 7200, fetched_at=base - 7200,
    )
    repo.set_score(old_id, 5.0, False, min_score=4.0, now=base - 7200)
    fresh_id = insert_item(
        repo, url="https://example.com/fresh-high", title="Fresh high score AI story",
        published_at=base, fetched_at=base,
    )
    repo.set_score(fresh_id, 9.5, False, min_score=4.0, now=base)
    urgent_id = insert_item(
        repo, url="https://example.com/fresh-urgent", title="Fresh urgent AI story",
        published_at=base, fetched_at=base,
    )
    repo.set_score(urgent_id, 5.0, True, min_score=4.0, now=base)

    ordered = [r["id"] for r in repo.get_rewrite_candidates(10, now=base)]
    assert ordered[:3] == [urgent_id, old_id, fresh_id]

    # Continuous fresh high-score inflow never outranks the aged item (but urgent stays first).
    for step in range(1, 4):
        new_id = insert_item(
            repo, url=f"https://example.com/score-{step}",
            title=f"New high score AI story {step}",
            published_at=base + step, fetched_at=base + step,
        )
        repo.set_score(new_id, 9.9, False, min_score=4.0, now=base + step)
    ordered2 = [r["id"] for r in repo.get_rewrite_candidates(10, now=base + 3)]
    assert ordered2[0] == urgent_id
    assert ordered2[1] == old_id
    assert QUEUE_AGING_SECONDS == 3600


def test_attempt_failure_backoff_skips_cycles_and_resets_cleanly(repo):
    base = 1_800_000_000
    item_id = insert_item(
        repo, url="https://example.com/backoff", title="Backoff AI story",
        published_at=base, fetched_at=base,
    )
    status = repo.record_attempt_failure(
        item_id, "temporary error", max_attempts=3, now=base,
        base_seconds=3.0, max_seconds=10.0,
    )
    assert status == Status.FRESH.value
    row = repo.get_item(item_id)
    assert row["attempts"] == 1
    assert row["next_attempt_at"] == base + 3
    assert repo.get_unscored(10, now=base) == []
    assert repo.get_unscored(10, now=base + 2) == []
    assert [r["id"] for r in repo.get_unscored(10, now=base + 3)] == [item_id]

    status = repo.record_attempt_failure(
        item_id, "temporary error 2", max_attempts=3, now=base + 3,
        base_seconds=3.0, max_seconds=10.0,
    )
    assert status == Status.FRESH.value
    row = repo.get_item(item_id)
    assert row["attempts"] == 2
    assert row["next_attempt_at"] == base + 3 + 6
    assert repo.get_unscored(10, now=base + 8) == []
    assert [r["id"] for r in repo.get_unscored(10, now=base + 9)] == [item_id]

    # Delay is capped by max_seconds and the last allowed attempt fails permanently.
    status = repo.record_attempt_failure(
        item_id, "permanent error", max_attempts=3, now=base + 9,
        base_seconds=3.0, max_seconds=10.0,
    )
    assert status == Status.FAILED.value
    row = repo.get_item(item_id)
    assert row["attempts"] == 3
    assert row["next_attempt_at"] is None
    assert repo.get_unscored(10, now=base + 100_000) == []

    # A successful score clears any pending retry schedule.
    retry_item = insert_item(
        repo, url="https://example.com/retry-ok", title="Retry then score AI story",
        published_at=base, fetched_at=base,
    )
    repo.record_attempt_failure(
        retry_item, "temporary", max_attempts=4, now=base,
        base_seconds=30.0, max_seconds=120.0,
    )
    assert repo.get_item(retry_item)["next_attempt_at"] == base + 30
    assert repo.set_score(retry_item, 8.0, False, min_score=4.0, now=base + 1) == Status.SCORED.value
    assert repo.get_item(retry_item)["next_attempt_at"] is None

    # reset_for_test clears attempts/backoff error for a manually re-armed failed item.
    reset_item = insert_item(
        repo, url="https://example.com/reset", title="Reset after failure AI story",
        published_at=base, fetched_at=base,
    )
    repo.record_attempt_failure(
        reset_item, "fatal", max_attempts=1, now=base,
        base_seconds=3.0, max_seconds=10.0,
    )
    assert repo.get_item(reset_item)["status"] == Status.FAILED.value
    assert repo.reset_for_test(reset_item, now=base + 5) is True
    reset_row = repo.get_item(reset_item)
    assert reset_row["status"] == Status.FRESH.value
    assert reset_row["attempts"] == 0
    assert reset_row["next_attempt_at"] is None
    assert reset_row["last_error"] is None


@pytest.mark.asyncio
async def test_processor_backs_off_failed_scoring_and_retries_later(repo, settings, monkeypatch):
    t = 1_800_000_000
    repo.set_setting("installed_at", str(t - 86400))
    item_id = insert_item(
        repo, url="https://example.com/score-backoff", title="Scoring failure AI story",
        published_at=t - 60, fetched_at=t,
    )
    test_settings = dataclasses.replace(
        settings, max_attempts=4, llm_retry_base_seconds=10.0,
        llm_retry_max_seconds=60.0, rewrite_per_cycle=1,
    )
    llm = PipelineFakeLLM(fail_scoring=True)
    monkeypatch.setattr(pipeline_mod, "now_ts", lambda: t)
    processor = Processor(repo, test_settings, llm, client=None, notify_review=None)  # type: ignore[arg-type]

    report1 = await processor.process_cycle()
    assert report1.llm_errors == 1
    assert llm.calls.count("scoring") == 1
    row = repo.get_item(item_id)
    assert row["attempts"] == 1 and row["status"] == Status.FRESH.value
    assert row["next_attempt_at"] == t + 10

    # Second cycle inside the backoff window does not spend another LLM request.
    report2 = await processor.process_cycle()
    assert report2.llm_errors == 0
    assert llm.calls.count("scoring") == 1
    assert repo.get_item(item_id)["attempts"] == 1

    # Once due, the item retries and succeeds; scoring clears next_attempt_at.
    t += 10
    llm.fail_scoring = False
    report3 = await processor.process_cycle()
    assert report3.scored == 1
    assert llm.calls.count("scoring") == 2
    row = repo.get_item(item_id)
    assert row["status"] in (Status.SCORED.value, Status.PENDING_REVIEW.value)
    assert row["next_attempt_at"] is None


@pytest.mark.asyncio
async def test_processor_rewrite_failure_backoff_rotates_to_other_candidates(repo, settings, monkeypatch):
    t = 1_800_000_000
    repo.set_setting("installed_at", str(t - 86400))
    ids = []
    for i in range(3):
        item_id = insert_item(
            repo, url=f"https://example.com/rewrite-{i}", title=f"Rewrite backoff AI story {i}",
            published_at=t - 100 - i, fetched_at=t,
        )
        assert repo.set_score(item_id, 9.0 - i, False, min_score=4.0, now=t) == Status.SCORED.value
        ids.append(item_id)
    test_settings = dataclasses.replace(
        settings, rewrite_per_cycle=1, max_attempts=4,
        llm_retry_base_seconds=10.0, llm_retry_max_seconds=60.0,
    )
    llm = PipelineFakeLLM(fail_rewrite=True)
    monkeypatch.setattr(pipeline_mod, "now_ts", lambda: t)
    processor = Processor(repo, test_settings, llm, client=None, notify_review=None)  # type: ignore[arg-type]

    report1 = await processor.process_cycle()
    assert report1.rewritten == 0
    assert llm.calls.count("rewrite") == 1
    first_attempts = {i: repo.get_item(i)["attempts"] for i in ids}
    assert sorted(first_attempts.values()) == [0, 0, 1]
    attempted_first = next(i for i, n in first_attempts.items() if n == 1)
    assert repo.get_item(attempted_first)["next_attempt_at"] == t + 10

    # Next cycle must not retry the backed-off item; it selects another candidate.
    report2 = await processor.process_cycle()
    assert report2.rewritten == 0
    assert llm.calls.count("rewrite") == 2
    second_attempts = {i: repo.get_item(i)["attempts"] for i in ids}
    assert second_attempts[attempted_first] == 1
    attempted_second = next(i for i, n in second_attempts.items() if n == 1 and i != attempted_first)
    assert attempted_second != attempted_first

    # Advancing past backoff allows recovery; the highest-priority item succeeds.
    t += 10
    llm.fail_rewrite = False
    report3 = await processor.process_cycle()
    assert report3.rewritten == 1
    assert repo.get_item(attempted_first)["status"] == Status.PENDING_REVIEW.value
