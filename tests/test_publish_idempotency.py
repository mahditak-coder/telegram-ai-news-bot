from __future__ import annotations

import asyncio
import base64
import dataclasses
import json
import logging
import struct
from types import SimpleNamespace

import httpx
import pytest
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import SendMessage
from aiogram.types import LinkPreviewOptions

from app.publisher import Publisher
from app.repository import Status
from conftest import insert_item


def _png(width: int = 1280, height: int = 720) -> bytes:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", len(ihdr)) + b"IHDR" + ihdr + b"\x00\x00\x00\x00"
        + b"\x00\x00\x00\x00IEND\xaeB`\x82"
    )


def _image_gen_settings(settings):
    return dataclasses.replace(
        settings,
        image_gen=dataclasses.replace(
            settings.image_gen,
            enabled=True,
            base_url="https://images.test/v1",
            api_key="img-key-123456",
            model="img-model",
            size="1280x720",
            disabled_reason="",
        ),
    )


def FakeBadRequest() -> TelegramBadRequest:
    """Definite (non-ambiguous) Telegram failure for tests."""
    return TelegramBadRequest(
        method=SendMessage(chat_id=123, text="x"), message="Bad Request: chat not found"
    )


def make_approved(repo) -> int:
    item_id = insert_item(repo)
    repo.set_score(item_id, 9.0, True, min_score=4.0)
    repo.transition(item_id, Status.REWRITTEN.value)
    repo.save_rewrite(item_id, "عنوان فارسی", "متن فارسی خبر برای انتشار آزمایشی", origin="rewrite")
    assert repo.approve(item_id, 1) is True
    return item_id


class FakeSender:
    def __init__(self, outcomes: list[object] | None = None) -> None:
        self.calls = 0
        self.outcomes = list(outcomes or [])
        self.deliveries = []

    async def __call__(self, item, delivery) -> int:
        self.calls += 1
        self.deliveries.append(delivery)
        outcome = self.outcomes.pop(0) if self.outcomes else None
        if isinstance(outcome, BaseException):
            raise outcome
        return 1000 + self.calls


@pytest.mark.asyncio
async def test_double_approve_and_double_publish_only_sends_once(repo, settings):
    item_id = make_approved(repo)
    assert repo.approve(item_id, 1) is False  # second approve click
    sender = FakeSender()
    publisher = Publisher(repo, settings, send_post=sender)

    r1, r2 = await asyncio.gather(
        publisher.publish_approved(item_id, 1),
        publisher.publish_approved(item_id, 1),
    )
    statuses = sorted([r1.status, r2.status])
    assert statuses == ["published", "rejected"]
    assert sender.calls == 1
    item = repo.get_item(item_id)
    assert item["status"] == Status.PUBLISHED.value
    assert item["channel_message_id"] == 1001
    plog = repo.get_publish_log(item_id)
    assert plog["state"] == "sent"

    # Any later attempt is refused and never calls Telegram again.
    r3 = await publisher.publish_approved(item_id, 1)
    assert r3.status == "rejected" and r3.detail == "already_published"
    assert sender.calls == 1
    assert sender.deliveries[0].mode == "text"  # no image on this item


@pytest.mark.asyncio
async def test_claim_is_atomic_and_unique(repo, settings):
    item_id = make_approved(repo)
    ok, reason = repo.claim_publish(item_id, 1, settings.channel_id)
    assert ok and reason == "ok"
    ok2, reason2 = repo.claim_publish(item_id, 1, settings.channel_id)
    assert not ok2 and reason2 == "already_in_progress"
    assert repo.get_item(item_id)["status"] == Status.PUBLISHING.value


@pytest.mark.asyncio
async def test_definite_failure_can_be_retried_manually(repo, settings):
    item_id = make_approved(repo)
    sender = FakeSender([FakeBadRequest()])
    publisher = Publisher(repo, settings, send_post=sender)

    first = await publisher.publish_approved(item_id, 1)
    assert first.status == "failed"
    assert sender.calls == 1
    item = repo.get_item(item_id)
    assert item["status"] == Status.FAILED.value
    assert repo.get_publish_log(item_id)["state"] == "failed_confirmed"

    second = await publisher.publish_approved(item_id, 1)
    assert second.status == "published"
    assert sender.calls == 2
    assert repo.get_item(item_id)["status"] == Status.PUBLISHED.value

    third = await publisher.publish_approved(item_id, 1)
    assert third.status == "rejected" and third.detail == "already_published"
    assert sender.calls == 2


@pytest.mark.asyncio
async def test_ambiguous_failure_is_never_auto_retried(repo, settings):
    item_id = make_approved(repo)
    sender = FakeSender([TimeoutError("network timeout during send")])
    publisher = Publisher(repo, settings, send_post=sender)

    first = await publisher.publish_approved(item_id, 1)
    assert first.status == "unconfirmed"
    assert sender.calls == 1
    assert repo.get_item(item_id)["status"] == Status.FAILED.value
    assert repo.get_publish_log(item_id)["state"] == "unknown"

    second = await publisher.publish_approved(item_id, 1)
    assert second.status == "rejected" and second.detail == "unknown_previous_publish"
    assert sender.calls == 1  # no duplicate post


@pytest.mark.asyncio
async def test_interrupted_publish_after_restart_is_not_resent(repo, settings):
    item_id = make_approved(repo)
    ok, _ = repo.claim_publish(item_id, 1, settings.channel_id)
    assert ok
    # Simulate crash: process dies while status is 'publishing'; no finish/fail recorded.
    recovered = repo.recover_interrupted_publishes()
    assert recovered == 1
    assert repo.get_item(item_id)["status"] == Status.FAILED.value
    assert repo.get_publish_log(item_id)["state"] == "unknown"

    sender = FakeSender()
    publisher = Publisher(repo, settings, send_post=sender)
    result = await publisher.publish_approved(item_id, 1)
    assert result.status == "rejected"
    assert sender.calls == 0
    # Running recovery again must not touch the already-recovered row.
    assert repo.recover_interrupted_publishes() == 0


@pytest.mark.asyncio
async def test_version_mismatch_blocks_publish(repo, settings):
    item_id = make_approved(repo)
    sender = FakeSender()
    publisher = Publisher(repo, settings, send_post=sender)
    result = await publisher.publish_approved(item_id, 2)  # stale version
    assert result.status == "rejected" and result.detail == "version_conflict"
    assert sender.calls == 0
    assert repo.get_item(item_id)["status"] == Status.APPROVED.value


@pytest.mark.asyncio
async def test_publisher_prefers_generated_photo_when_caption_fits(repo, settings):
    item_id = make_approved(repo)
    repo.set_image(
        item_id, data=b"\xff\xd8\xff" + b"0" * 50, mime="image/jpeg",
        source="generated", ai=True, prompt="test prompt",
    )
    sender = FakeSender()
    publisher = Publisher(repo, settings, send_post=sender)
    result = await publisher.publish_approved(item_id, 1)
    assert result.status == "published"
    assert sender.deliveries[0].mode == "photo"
    assert "تصویر ساخته‌شده با هوش مصنوعی" not in sender.deliveries[0].plain


@pytest.mark.asyncio
async def test_text_publication_disables_link_preview_for_compact_source_link(
    repo, settings
):
    item_id = make_approved(repo)

    class FakeChannelBot:
        def __init__(self) -> None:
            self.messages: list[dict] = []

        async def send_message(self, **kwargs):
            self.messages.append(kwargs)
            return SimpleNamespace(message_id=777)

        async def send_photo(self, **kwargs):
            raise AssertionError("photo send not expected")

    bot = FakeChannelBot()
    publisher = Publisher(repo, settings, bot=bot)
    result = await publisher.publish_approved(item_id, 1)

    assert result.status == "published" and result.message_id == 777
    call = bot.messages[0]
    assert '<a href="https://example.com/news/1">منبع</a>' in call["text"]
    options = call["link_preview_options"]
    assert isinstance(options, LinkPreviewOptions) and options.is_disabled is True


@pytest.mark.asyncio
async def test_source_image_is_discarded_and_never_fetched_at_publish(repo, settings):
    item_id = insert_item(repo, url="https://news.test/approved", image_url="https://news.test/pic.jpg")
    assert repo.set_score(item_id, 9.0, False, min_score=4.0) == Status.SCORED.value
    assert repo.transition(item_id, Status.REWRITTEN.value)
    assert repo.save_rewrite(item_id, "عنوان", "متن کوتاه", origin="rewrite") == 1
    assert repo.approve(item_id, 1) is True
    repo.set_image(
        item_id, data=b"\xff\xd8\xff\xe0legacy", mime="image/jpeg", source="original", ai=False,
    )
    assert repo.get_item(item_id)["image_bytes"]

    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"\xff\xd8\xff\xe0fake-jpeg")

    s = dataclasses.replace(settings, images_enabled=True, image_og_enabled=True)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sender = FakeSender()
        publisher = Publisher(repo, s, send_post=sender, client=client)
        result = await publisher.publish_approved(item_id, 1)

    assert result.status == "published"
    assert requested == []  # never download feed images or og:image
    assert sender.deliveries[0].mode == "text"
    item = repo.get_item(item_id)
    assert item["image_bytes"] is None and item["ai_image"] == 0


@pytest.mark.asyncio
async def test_generated_image_is_created_at_publish_and_reused_on_retry_and_restart(repo, settings):
    item_id = make_approved(repo)
    assert repo.get_item(item_id)["image_bytes"] is None
    png = _png(1280, 720)
    generation_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        generation_requests.append(request)
        payload = json.loads(request.content)
        assert str(request.url) == "https://images.test/v1/images/generations"
        assert payload["size"] == "1280x720"
        assert "Wide 16:9" in payload["prompt"]
        return httpx.Response(
            200, json={"data": [{"b64_json": base64.b64encode(png).decode()}]}
        )

    s = _image_gen_settings(settings)
    sender = FakeSender([FakeBadRequest()])
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        publisher = Publisher(repo, s, send_post=sender, client=client)
        first = await publisher.publish_approved(item_id, 1)
    assert first.status == "failed"
    assert len(generation_requests) == 1
    item = repo.get_item(item_id)
    assert item["status"] == Status.FAILED.value
    assert item["image_bytes"] == png
    assert item["image_source"] == "generated" and item["ai_image"] == 1
    assert "Wide 16:9" in (item["image_prompt"] or "")
    assert sender.deliveries[0].mode == "photo"

    # Retry with a fresh publisher/client (simulating restart): the persisted image
    # is reused and the image service is never called again.
    def fail_if_called(request: httpx.Request) -> httpx.Response:
        generation_requests.append(request)
        return httpx.Response(500, text="must not be called")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client2:
        publisher2 = Publisher(repo, s, send_post=sender, client=client2)
        second = await publisher2.publish_approved(item_id, 1)
    assert second.status == "published"
    assert len(generation_requests) == 1
    assert sender.deliveries[1].mode == "photo"
    assert repo.get_item(item_id)["image_bytes"] == png


@pytest.mark.asyncio
async def test_generated_image_failure_publishes_text_only_and_logs(repo, settings, caplog):
    item_id = make_approved(repo)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="image service down")

    s = _image_gen_settings(settings)
    sender = FakeSender()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        publisher = Publisher(repo, s, send_post=sender, client=client)
        with caplog.at_level(logging.WARNING):
            result = await publisher.publish_approved(item_id, 1)

    assert result.status == "published"
    assert sender.deliveries[0].mode == "text"
    item = repo.get_item(item_id)
    assert item["image_bytes"] is None and item["ai_image"] == 0
    assert "generated image failed" in caplog.text and "HTTP 500" in caplog.text
