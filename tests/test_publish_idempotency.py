from __future__ import annotations

import asyncio
import dataclasses

import httpx
import pytest
from aiogram.exceptions import TelegramBadRequest
from aiogram.methods import SendMessage

from app.publisher import Publisher
from app.repository import Status
from conftest import insert_item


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
async def test_publisher_prefers_photo_when_caption_fits(repo, settings):
    item_id = make_approved(repo)
    repo.set_image(item_id, data=b"\xff\xd8\xff" + b"0" * 50, mime="image/jpeg", source="original")
    sender = FakeSender()
    publisher = Publisher(repo, settings, send_post=sender)
    result = await publisher.publish_approved(item_id, 1)
    assert result.status == "published"
    assert sender.deliveries[0].mode == "photo"


@pytest.mark.asyncio
async def test_image_is_downloaded_only_when_an_approved_item_is_published(repo, settings):
    item_id = insert_item(repo, url="https://news.test/approved", image_url="https://news.test/pic.jpg")
    assert repo.set_score(item_id, 9.0, False, min_score=4.0) == Status.SCORED.value
    assert repo.transition(item_id, Status.REWRITTEN.value)
    assert repo.save_rewrite(item_id, "عنوان", "متن کوتاه", origin="rewrite") == 1
    assert repo.approve(item_id, 1) is True
    assert repo.get_item(item_id)["image_bytes"] is None

    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"\xff\xd8\xff\xe0fake-jpeg")

    s = dataclasses.replace(settings, images_enabled=True, image_og_enabled=False)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        sender = FakeSender()
        publisher = Publisher(repo, s, send_post=sender, client=client)
        result = await publisher.publish_approved(item_id, 1)

    assert result.status == "published"
    assert requested == ["https://news.test/pic.jpg"]
    assert sender.deliveries[0].mode == "photo"
    assert repo.get_item(item_id)["image_bytes"]
