"""Idempotent channel publishing."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import httpx
from aiogram import Bot
from aiogram.exceptions import (
    TelegramAPIError,
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramNotFound,
    TelegramRetryAfter,
    TelegramServerError,
    TelegramUnauthorizedError,
)
from aiogram.types import BufferedInputFile, LinkPreviewOptions

from .config import Settings
from .images import prepare_image
from .post import Delivery, format_post
from .redaction import sanitize_text
from .repository import Repository, Status

log = logging.getLogger(__name__)

SendPostFn = Callable[[dict[str, Any], Delivery], Awaitable[int]]


@dataclass
class PublishResult:
    status: str            # published | failed | unconfirmed | rejected
    message_id: int | None = None
    error: str = ""
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "published"


_DEFINITE_ERRORS = (
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNotFound,
    TelegramRetryAfter,
    TelegramUnauthorizedError,
)


def _is_ambiguous(exc: BaseException) -> bool:
    """True when Telegram may have accepted the post despite the error/crash."""
    if isinstance(exc, _DEFINITE_ERRORS):
        return False
    if isinstance(exc, (TelegramNetworkError, TelegramServerError, asyncio.TimeoutError, httpx.HTTPError, TimeoutError)):
        return True
    # Unknown errors after the request was sent are treated as ambiguous to avoid duplicates.
    return True


def _error_text(exc: BaseException) -> str:
    if isinstance(exc, TelegramRetryAfter):
        return f"محدودیت موقت تلگرام؛ لطفاً {exc.retry_after} ثانیه بعد دوباره تلاش کنید"
    if isinstance(exc, TelegramAPIError):
        return f"خطای تلگرام: {type(exc).__name__}: {str(exc)[:200]}"
    return f"خطای شبکه‌ای/نامشخص هنگام ارسال: {type(exc).__name__}"


class Publisher:
    def __init__(
        self,
        repo: Repository,
        settings: Settings,
        *,
        bot: Bot | None = None,
        send_post: SendPostFn | None = None,
        client: httpx.AsyncClient | None = None,
        llm: Any | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings
        self.bot = bot
        self._send_post = send_post
        self.client = client
        self.llm = llm

    # ------------------------------------------------------------------
    async def _default_send(self, item: dict[str, Any], delivery: Delivery) -> int:
        assert self.bot is not None, "Publisher needs a Bot or send_post function"
        chat_id = self.settings.channel_id
        if delivery.mode == "photo" and item.get("image_bytes"):
            mime = str(item.get("image_mime") or "image/jpeg")
            ext = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}.get(mime, "jpg")
            photo = BufferedInputFile(bytes(item["image_bytes"]), filename=f"news_{item['id']}.{ext}")
            msg = await self.bot.send_photo(
                chat_id=chat_id,
                photo=photo,
                caption=delivery.html,
                parse_mode="HTML",
            )
        else:
            # Keep the source link clickable without letting Telegram attach an
            # external preview image/card (public media stays generated-only).
            msg = await self.bot.send_message(
                chat_id=chat_id,
                text=delivery.html,
                parse_mode="HTML",
                link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
        return int(msg.message_id)

    async def _send(self, item: dict[str, Any], delivery: Delivery) -> int:
        if self._send_post is not None:
            return int(await self._send_post(item, delivery))
        return await self._default_send(item, delivery)

    # ------------------------------------------------------------------
    async def publish_approved(self, item_id: int, version: int) -> PublishResult:
        """Publish an approved item exactly once.

        Flow: atomic DB claim -> send to Telegram -> record result.
        A second call (double click, retry, restart) can never re-send a sent item.
        """
        # Prepare the image only for items that were actually approved (never for drafts
        # rejected at review), and before claiming publish so a crash during image fetch
        # cannot leave a false "unknown publish" state. Generated images are persisted on
        # the row; retries/restarts reuse them without calling the image service again.
        item = self.repo.get_item(item_id)
        if (
            item is not None
            and str(item.get("status")) == Status.APPROVED.value
            and int(item.get("version", -1)) == int(version)
        ):
            try:
                await prepare_image(
                    self.repo, self.settings, item, self.client, llm=self.llm
                )
            except Exception as exc:  # noqa: BLE001 - publish must still work without an image
                log.warning("image preparation failed item=%s: %s", item_id, type(exc).__name__)
            item = self.repo.get_item(item_id)
        ok, reason = self.repo.claim_publish(item_id, version, str(self.settings.channel_id))
        if not ok:
            log.info("publish claim refused item=%s version=%s reason=%s", item_id, version, reason)
            return PublishResult(status="rejected", detail=reason)
        item = self.repo.get_item(item_id)
        if not item:
            return PublishResult(status="rejected", detail="not_found")
        sources = self.repo.item_sources(item_id)
        delivery = format_post(
            item,
            sources,
            photo_caption_limit=self.settings.photo_caption_limit,
            text_limit=self.settings.text_limit,
            channel_handle=self.settings.channel_handle,
        )
        try:
            message_id = await self._send(item, delivery)
        except Exception as exc:  # noqa: BLE001
            ambiguous = _is_ambiguous(exc)
            error = sanitize_text(_error_text(exc), self.settings.secrets())
            state = self.repo.fail_publish(item_id, version, error, ambiguous=ambiguous)
            log.error(
                "publish failed item=%s version=%s state=%s error=%s",
                item_id, version, state, type(exc).__name__,
            )
            if ambiguous:
                return PublishResult(
                    status="unconfirmed",
                    error=error,
                    detail="وضعیت انتشار نامشخص است؛ لطفاً کانال را دستی بررسی کنید و دوباره تلاش نکنید.",
                )
            return PublishResult(status="failed", error=error, detail="ارسال ناموفق بود؛ می‌توانید دوباره تلاش کنید.")
        self.repo.finish_publish(item_id, version, message_id)
        log.info(
            "published item=%s version=%s mode=%s message_id=%s",
            item_id, version, delivery.mode, message_id,
        )
        return PublishResult(status="published", message_id=message_id)
