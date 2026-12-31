"""Admin review cards: inline keyboards, sending and safe editing."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import InlineKeyboardButton, InlineKeyboardMarkup

from .config import Settings
from .post import format_card
from .repository import Repository, Status
from .timeutil import now_ts

log = logging.getLogger(__name__)

ACTIONS = ("approve", "reject", "edit", "rewrite", "cancel", "retry")


def review_keyboard(item_id: int, version: int) -> InlineKeyboardMarkup:
    def btn(label: str, action: str) -> InlineKeyboardButton:
        return InlineKeyboardButton(text=label, callback_data=f"rv:{action}:{item_id}:{version}")

    return InlineKeyboardMarkup(inline_keyboard=[
        [btn("✅ تأیید", "approve"), btn("❌ رد", "reject")],
        [btn("✏️ ویرایش", "edit"), btn("🔄 بازنویسی", "rewrite")],
        [btn("🚫 انصراف", "cancel")],
    ])


def retry_keyboard(item_id: int, version: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🔁 تلاش دوباره برای انتشار", callback_data=f"rv:retry:{item_id}:{version}")],
        [InlineKeyboardButton(text="🚫 انصراف", callback_data=f"rv:cancel:{item_id}:{version}")],
    ])


def parse_callback(data: str | None) -> tuple[str, int, int] | None:
    if not data:
        return None
    parts = data.split(":")
    if len(parts) != 4 or parts[0] != "rv" or parts[1] not in ACTIONS:
        return None
    try:
        return parts[1], int(parts[2]), int(parts[3])
    except ValueError:
        return None


def card_text(
    item: dict[str, Any], sources: list[dict[str, Any]], settings: Settings, *, header: str = ""
) -> str:
    return format_card(item, sources, text_limit=settings.text_limit, extra_header=header)


async def send_review_card(bot: Bot, repo: Repository, settings: Settings, item_id: int) -> int | None:
    """Send the review card to the admin. Returns the message id (or None)."""
    if not settings.admin_user_id:
        return None
    item = repo.get_item(item_id)
    if not item or item["status"] != Status.PENDING_REVIEW.value:
        return None
    # Space out consecutive cards so Telegram rate limits are not hit when several are queued.
    if settings.card_delay_seconds > 0:
        await asyncio.sleep(settings.card_delay_seconds)
    text = card_text(item, repo.item_sources(item_id), settings)
    try:
        msg = await bot.send_message(
            chat_id=settings.admin_user_id,
            text=text,
            parse_mode="HTML",
            reply_markup=review_keyboard(item_id, int(item["version"])),
        )
    except Exception as exc:  # noqa: BLE001
        log.error("sending review card failed item=%s: %s", item_id, type(exc).__name__)
        raise
    repo.mark_review_sent(item_id, settings.admin_user_id, int(msg.message_id), now_ts())
    log.info("review card sent item=%s chat=%s message_id=%s", item_id, settings.admin_user_id, msg.message_id)
    return int(msg.message_id)


async def edit_card_safe(
    bot: Bot, chat_id: int, message_id: int | None, text: str, reply_markup: InlineKeyboardMarkup | None = None
) -> bool:
    """Edit a card; returns False only on real failures (ignores 'not modified')."""
    if not message_id:
        return False
    try:
        await bot.edit_message_text(
            chat_id=chat_id,
            message_id=int(message_id),
            text=text,
            parse_mode="HTML",
            reply_markup=reply_markup,
        )
        return True
    except TelegramBadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return True
        log.warning("edit card failed item_msg=%s: %s", message_id, str(exc)[:160])
        return False
    except Exception as exc:  # noqa: BLE001
        log.warning("edit card failed item_msg=%s: %s", message_id, type(exc).__name__)
        return False
