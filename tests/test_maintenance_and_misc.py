from __future__ import annotations

import base64
import dataclasses
import json
import logging
import os
import sqlite3
import struct
import subprocess
import tarfile

import httpx
import pytest

from app.config import SourceConfig, load_settings
from app.health import ping_healthcheck
from app.image_preview import run_preview
from app.images import (
    IMAGE_SAFETY_SUFFIX,
    IMAGE_STYLE_PREFIX,
    extract_og_image,
    fetch_og_image,
    generate_image,
    image_dimensions,
    is_sensitive_item,
    prepare_image,
    validate_generated_image,
    validate_scene_payload,
    write_image_prompt,
)
from app.llm import AllModelsFailed, LLMResult, LLMTarget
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
        self.calls: list[dict] = []

    def set_image(self, item_id, *, data, mime, source, ai=False, prompt=None, now=None):
        self.calls.append({
            "item_id": item_id, "data": data, "mime": mime,
            "source": source, "ai": ai, "prompt": prompt, "now": now,
        })


class FakeSceneLLM:
    def __init__(self, payload=None, *, error: BaseException | None = None) -> None:
        self.payload = payload
        self.error = error
        self.calls: list[dict] = []

    async def generate_json(self, messages, *, purpose="", validator=None, max_tokens=None, context=""):
        self.calls.append({
            "messages": messages, "purpose": purpose, "max_tokens": max_tokens,
            "context": context,
        })
        if self.error is not None:
            raise self.error
        parsed = validator(self.payload) if validator else self.payload
        target = LLMTarget(
            provider_id="fake", model="fake-model",
            base_url="https://fake.test/v1", api_key="x",
        )
        return parsed, LLMResult(
            text=json.dumps(self.payload), provider_id="fake", model="fake-model", target=target,
        )


def _png(width: int = 1280, height: int = 720) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"
        + b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def _jpeg(width: int = 1280, height: int = 720) -> bytes:
    app0 = b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0 = (
        b"\xff\xc0\x00\x11\x08"
        + struct.pack(">HH", height, width)
        + b"\x03\x01\x11\x00\x02\x11\x01\x03\x11\x01"
    )
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def _generated_settings(settings, **overrides):
    image_gen = dataclasses.replace(
        settings.image_gen,
        enabled=True,
        provider="openai",
        base_url="https://images.test/v1",
        api_key="img-secret-key-123456",
        model="img-model",
        size="1280x720",
        disabled_reason="",
    )
    return dataclasses.replace(settings, image_gen=image_gen, **overrides)


def _image_response(png: bytes) -> httpx.Response:
    return httpx.Response(200, json={"data": [{"b64_json": base64.b64encode(png).decode()}]})


@pytest.mark.asyncio
async def test_prepare_image_never_downloads_feed_or_og_and_clears_legacy_images(settings):
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=_png())

    item = {
        "id": 1,
        "url": "https://news.test/article",
        "score": 9.0,
        "urgent": True,
        "image_url": "https://news.test/pic.jpg",
        "image_bytes": _jpeg(),
        "image_mime": "image/jpeg",
        "image_source": "original",
        "ai_image": 0,
        "title_fa": "خبر مهم",
    }
    repo = FakeImageRepo()
    disabled = dataclasses.replace(
        settings, images_enabled=True, image_og_enabled=True,
        image_gen=dataclasses.replace(settings.image_gen, enabled=False, disabled_reason="off"),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await prepare_image(repo, disabled, item, client) is None

    assert requested == []  # no feed image and no article/og fetch
    assert len(repo.calls) == 1
    call = repo.calls[0]
    assert call["item_id"] == 1
    assert call["data"] is None and call["mime"] is None and call["source"] is None
    assert call["ai"] is False and call["prompt"] is None

    # A row with no legacy image does not touch the DB when generation is disabled.
    repo2 = FakeImageRepo()
    fresh = {**item, "image_bytes": None, "image_mime": None, "image_source": None}
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        assert await prepare_image(repo2, disabled, fresh, client) is None
    assert repo2.calls == [] and requested == []


@pytest.mark.asyncio
async def test_prepare_image_generates_16_9_image_and_persists_prompt(settings):
    png = _png(1280, 720)
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        payload = json.loads(request.content)
        assert str(request.url) == "https://images.test/v1/images/generations"
        assert request.headers["authorization"] == "Bearer img-secret-key-123456"
        assert payload["model"] == "img-model"
        assert payload["size"] == "1280x720"
        assert payload["n"] == 1
        assert "Wide 16:9" in payload["prompt"]
        assert "no text" in payload["prompt"].lower()
        assert "OpenAI" not in payload["prompt"]
        return _image_response(png)

    item = {
        "id": 2,
        "url": "https://news.test/article",
        "image_url": "https://news.test/pic.jpg",  # must never be fetched
        "score": 9.0,
        "urgent": False,
        "image_bytes": None,
        "title_fa": "رباتک تازه‌ای برای خانه معرفی شد",
        "body_fa": "این ربات می‌تواند کارهای ساده را انجام دهد.",
        "category": "world",
    }
    llm = FakeSceneLLM({"skip": False, "scene": "A glowing abstract robotic arm and translucent glass cubes"})
    repo = FakeImageRepo()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await prepare_image(
            repo, _generated_settings(settings), item, client, llm=llm,
        )

    assert result == "generated"
    assert len(requests) == 1  # only the generation POST; no feed/og request
    assert llm.calls and llm.calls[0]["purpose"] == "image_prompt"
    assert len(repo.calls) == 1
    call = repo.calls[0]
    assert call["item_id"] == 2 and call["data"] == png
    assert call["mime"] == "image/png" and call["source"] == "generated"
    assert call["ai"] is True
    assert "A glowing abstract robotic arm" in call["prompt"]
    assert IMAGE_STYLE_PREFIX in call["prompt"]
    assert IMAGE_SAFETY_SUFFIX in call["prompt"]


@pytest.mark.asyncio
async def test_prepare_image_reuses_persisted_generated_image_without_regenerating(settings):
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(str(request.url))
        return _image_response(_png())

    item = {
        "id": 3,
        "image_bytes": _png(),
        "image_mime": "image/png",
        "image_source": "generated",
        "ai_image": 1,
        "title_fa": "خبر تکراری برای تست",
    }
    repo = FakeImageRepo()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        result = await prepare_image(repo, _generated_settings(settings), item, client)

    assert result == "generated"
    assert requests == [] and repo.calls == []


@pytest.mark.asyncio
async def test_prepare_image_failure_logs_and_returns_none_without_source_fallback(settings, caplog):
    png = _png(1280, 720)
    item = {
        "id": 4,
        "url": "https://news.test/article",
        "image_url": "https://news.test/pic.jpg",
        "image_bytes": None,
        "title_fa": "خبر آزمایشی",
        "body_fa": "متن آزمایشی",
    }

    # API failure -> warning logged, text-only result, no DB image write.
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    repo = FakeImageRepo()
    async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as client:
        with caplog.at_level(logging.WARNING):
            result = await prepare_image(
                repo, _generated_settings(settings), item, client, llm=None,
            )
    assert result is None and repo.calls == []
    assert "generated image failed" in caplog.text and "HTTP 500" in caplog.text

    # Square/low-quality output is rejected and logged; still no source fallback.
    def square_handler(request: httpx.Request) -> httpx.Response:
        return _image_response(_png(1024, 1024))

    caplog.clear()
    repo2 = FakeImageRepo()
    async with httpx.AsyncClient(transport=httpx.MockTransport(square_handler)) as client:
        with caplog.at_level(logging.WARNING):
            result2 = await prepare_image(
                repo2, _generated_settings(settings), item, client, llm=None,
            )
    assert result2 is None and repo2.calls == []
    assert "generated image failed" in caplog.text
    assert "landscape" in caplog.text or "aspect ratio" in caplog.text


@pytest.mark.asyncio
async def test_generate_image_url_response_and_response_format_retry(monkeypatch, settings):
    gen = _generated_settings(settings).image_gen
    payloads: list[dict] = []
    png = _png(1280, 720)

    async def fake_download(client, url, *, timeout=30.0, max_bytes=5_000_000):
        assert url == "https://cdn.images.test/out.png"
        assert timeout == gen.timeout_seconds
        return png, "image/png"

    monkeypatch.setattr("app.images.download_image", fake_download)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        payloads.append(payload)
        if "response_format" in payload:
            return httpx.Response(400, json={"error": {"message": "response_format unsupported"}})
        return httpx.Response(200, json={"data": [{"url": "https://cdn.images.test/out.png"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        data, mime = await generate_image(gen, "A safe scene", client=client)
    assert data == png and mime == "image/png"
    assert len(payloads) == 2
    assert payloads[0]["response_format"] == "b64_json"
    assert "response_format" not in payloads[1]
    assert payloads[0]["size"] == "1280x720" and payloads[0]["n"] == 1


@pytest.mark.asyncio
async def test_generate_image_cloudflare_json_and_binary_responses(settings):
    gen = dataclasses.replace(
        _generated_settings(settings).image_gen,
        provider="cloudflare",
        base_url="https://api.cloudflare.com/client/v4/accounts/acc123/ai/run",
        model="@cf/leonardo/lucid-origin",
    )
    jpeg = _jpeg(1280, 720)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        payload = json.loads(request.content)
        assert str(request.url) == (
            "https://api.cloudflare.com/client/v4/accounts/acc123/ai/run/"
            "@cf/leonardo/lucid-origin"
        )
        assert request.headers["authorization"] == "Bearer img-secret-key-123456"
        assert payload == {"prompt": "A safe scene", "width": 1280, "height": 720}
        if calls == 1:
            return httpx.Response(
                200,
                json={
                    "success": True,
                    "errors": [],
                    "result": {"image": base64.b64encode(jpeg).decode()},
                },
            )
        return httpx.Response(
            200, content=jpeg, headers={"content-type": "image/jpeg"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        data, mime = await generate_image(gen, "A safe scene", client=client)
        assert data == jpeg and mime == "image/jpeg"
        assert validate_generated_image(
            data, mime, max_bytes=5_000_000, size="1280x720"
        ) == (1280, 720)
        data2, mime2 = await generate_image(gen, "A safe scene", client=client)
        assert data2 == jpeg and mime2 == "image/jpeg"
    assert calls == 2


@pytest.mark.asyncio
async def test_generate_image_cloudflare_rejects_http_failure_and_invalid_payload(settings):
    gen = dataclasses.replace(
        _generated_settings(settings).image_gen,
        provider="cloudflare",
        base_url="https://api.cloudflare.com/client/v4/accounts/acc123/ai/run",
        model="@cf/leonardo/lucid-origin",
    )
    responses = [
        httpx.Response(403, json={"success": False, "errors": [{"message": "denied"}]}),
        httpx.Response(200, json={"success": False, "errors": [{"message": "model failed"}]}),
        httpx.Response(200, json={"success": True, "result": {}}),
        httpx.Response(200, json={"success": True, "result": {"image": "not-base64"}}),
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return responses.pop(0)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ImageError, match="HTTP 403"):
            await generate_image(gen, "A safe scene", client=client)
        with pytest.raises(ImageError, match="failure"):
            await generate_image(gen, "A safe scene", client=client)
        with pytest.raises(ImageError, match="no image"):
            await generate_image(gen, "A safe scene", client=client)
        with pytest.raises(ImageError, match="base64"):
            await generate_image(gen, "A safe scene", client=client)


def test_validate_generated_image_checks_mime_size_dimensions_and_aspect_ratio():
    assert image_dimensions(_png(1280, 720), "image/png") == (1280, 720)
    assert image_dimensions(_jpeg(1280, 720), "image/jpeg") == (1280, 720)
    assert image_dimensions(_jpeg(1280, 720), "image/png") is None

    assert validate_generated_image(
        _png(1280, 720), "image/png", max_bytes=5_000_000, size="1280x720"
    ) == (1280, 720)
    assert validate_generated_image(
        _jpeg(1280, 720), "image/jpeg", max_bytes=5_000_000, size="1280x720"
    ) == (1280, 720)

    with pytest.raises(ImageError, match="landscape"):
        validate_generated_image(_png(1024, 1024), "image/png", max_bytes=5_000_000, size="1280x720")
    with pytest.raises(ImageError, match="small"):
        validate_generated_image(_png(320, 180), "image/png", max_bytes=5_000_000, size="1280x720")
    with pytest.raises(ImageError, match="aspect ratio"):
        validate_generated_image(_png(1280, 960), "image/png", max_bytes=5_000_000, size="1280x720")
    with pytest.raises(ImageError, match="too large"):
        validate_generated_image(_png(1280, 720), "image/png", max_bytes=10, size="1280x720")
    with pytest.raises(ImageError, match="format"):
        validate_generated_image(b"GIF89a" + b"0" * 40, "image/gif", max_bytes=5_000_000, size="1280x720")
    with pytest.raises(ImageError, match="empty"):
        validate_generated_image(b"", "image/png", max_bytes=5_000_000, size="1280x720")


def test_scene_prompt_validation_rules_and_deterministic_fallback():
    assert validate_scene_payload({"skip": True, "scene": ""}) == {"skip": True, "scene": ""}
    clean = "Glowing abstract neural network wrapped around translucent glass cubes"
    assert validate_scene_payload({"skip": False, "scene": clean}) == {"skip": False, "scene": clean}
    assert validate_scene_payload({"scene": clean}) == {"skip": False, "scene": clean}

    invalid_payloads = [
        None,
        [],
        {"skip": "no", "scene": clean},
        {"skip": False, "scene": ""},
        {"skip": False, "scene": "OpenAI logo on a glowing chip"},
        {"skip": False, "scene": "Three 3D cubes in blue light"},
        {"skip": False, "scene": "A red flag over a city"},
        {"skip": False, "scene": "شبکه عصبی درخشان"},
        {"skip": False, "scene": "https://example.com/image"},
        {"skip": False, "scene": "tiny"},
        {"skip": False, "scene": " ".join(["cube"] * 50)},
    ]
    for payload in invalid_payloads:
        with pytest.raises(ValueError):
            validate_scene_payload(payload)

    assert validate_scene_payload({"skip": False, "scene": clean})
    # Safety suffix covers the required negative rules.
    for term in (
        "no text", "no letters", "no numbers", "no logos", "no brand names",
        "no watermarks", "no UI", "no screenshots", "no real faces",
        "no celebrities", "no politicians", "no flags", "no copyrighted or IP characters",
        "no graphic violence", "no children", "no sexual content", "no discriminatory imagery",
    ):
        assert term in IMAGE_SAFETY_SUFFIX
    assert "16:9" in IMAGE_STYLE_PREFIX


@pytest.mark.asyncio
async def test_write_image_prompt_llm_skip_and_sensitive_fallback_and_llm_fallback():
    item = {
        "id": 1,
        "title_fa": "اوپن‌ای‌آی مدل تازه‌ای معرفی کرد",
        "body_fa": "این مدل سریع‌تر از قبل است.",
        "category": "world",
    }
    fallback = await write_image_prompt(None, item)
    assert fallback.source == "fallback" and fallback.prompt
    assert "OpenAI" not in fallback.prompt
    assert IMAGE_STYLE_PREFIX in fallback.prompt and IMAGE_SAFETY_SUFFIX in fallback.prompt

    skipped = await write_image_prompt(
        FakeSceneLLM({"skip": True, "scene": ""}), item,
    )
    assert skipped.prompt is None and skipped.source == "skipped"

    # Invalid LLM output is rejected by the validator and falls back safely.
    invalid_llm = FakeSceneLLM({"skip": False, "scene": "OpenAI logo in a screenshot"})
    fallback_invalid = await write_image_prompt(invalid_llm, item)
    assert fallback_invalid.source == "fallback" and fallback_invalid.prompt

    failed_llm = FakeSceneLLM(error=AllModelsFailed("down", ["fake: 503"]))
    safe_item = await write_image_prompt(failed_llm, item)
    assert safe_item.source == "fallback" and safe_item.prompt

    sensitive = {
        "id": 2,
        "title_fa": "زلزله‌ای تازه در منطقه رخ داد",
        "body_fa": "گزارش‌ها از کشته شدن چند نفر خبر می‌دهد.",
        "category": "world",
    }
    skipped_sensitive = await write_image_prompt(failed_llm, sensitive)
    assert skipped_sensitive.prompt is None and skipped_sensitive.source == "skipped"
    assert is_sensitive_item(sensitive) is True
    assert is_sensitive_item({"title_fa": "حمله سایبری به یک شرکت"}) is False
    assert is_sensitive_item({"title_fa": "حملهٔ سایبری به یک شرکت"}) is False
    assert is_sensitive_item({"title_fa": "فوتون‌ها در آزمایش تازه رصد شدند"}) is False
    assert is_sensitive_item({"title_fa": "جنگ و درگیری تازه"}) is True
    assert is_sensitive_item({"title_fa": "درگذشت یک چهرهٔ علمی"}) is True


@pytest.mark.asyncio
async def test_image_preview_cli_prompt_only_generate_and_skip(tmp_path, settings):
    png = _png(1280, 720)
    item = {
        "id": 0,
        "title": "رباتک تازه‌ای معرفی شد",
        "summary": "این ربات کارهای ساده را انجام می‌دهد.",
        "category": "world",
    }
    llm = FakeSceneLLM({"skip": False, "scene": "A glowing abstract robotic arm beside glass cubes"})

    # Prompt-only never calls the image service and never needs --out.
    code, message = await run_preview(
        _generated_settings(settings), item, prompt_only=True, llm=llm,
    )
    assert code == 0
    assert "scene_source=llm" in message
    assert IMAGE_STYLE_PREFIX in message and IMAGE_SAFETY_SUFFIX in message

    # Generation writes the validated preview file and never touches the DB.
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://images.test/v1/images/generations"
        return _image_response(png)

    out = tmp_path / "preview.png"
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        code, message = await run_preview(
            _generated_settings(settings), item, out_path=str(out), llm=llm, client=client,
        )
    assert code == 0 and out.read_bytes() == png
    assert "dims=1280x720" in message and "scene_source=llm" in message

    # Without image credentials the preview refuses to generate.
    disabled = dataclasses.replace(
        settings,
        image_gen=dataclasses.replace(settings.image_gen, enabled=False, disabled_reason="off"),
    )
    code, message = await run_preview(
        disabled, item, out_path=str(tmp_path / "nope.png"), llm=llm,
    )
    assert code == 2 and "disabled" in message

    # Sensitive stories are skipped instead of producing an unsafe image.
    sensitive = {
        "id": 0,
        "title_fa": "زلزله‌ای تازه در منطقه رخ داد",
        "body_fa": "گزارش‌ها از کشته شدن چند نفر خبر می‌دهد.",
    }
    failed_llm = FakeSceneLLM(error=AllModelsFailed("down", ["fake: 503"]))
    code, message = await run_preview(
        _generated_settings(settings), sensitive, out_path=str(tmp_path / "skip.png"),
        llm=failed_llm,
    )
    assert code == 3 and "skipped" in message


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
        "    image_prompt TEXT,\n",
        "    auto_review_version INTEGER,\n",
        "    auto_review_verdict TEXT,\n",
        "    auto_review_reason TEXT,\n",
        "    auto_review_attempts INTEGER NOT NULL DEFAULT 0,\n",
        "    auto_review_next_at INTEGER,\n",
        "    auto_review_at INTEGER,\n",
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
        assert int(db.query_one("PRAGMA user_version")[0]) == 6
        item_cols = {str(r[1]) for r in db.query_all("PRAGMA table_info(items)")}
        assert {
            "review_sending_at", "review_next_attempt_at", "review_attempts",
            "source_type", "source_priority", "next_attempt_at", "image_prompt",
            "auto_review_version", "auto_review_verdict", "auto_review_reason",
            "auto_review_attempts", "auto_review_next_at", "auto_review_at",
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
