"""Re-rewrite open review items with the current editorial prompt.

This maintenance tool is intentionally separate from the normal pipeline:
review cards may already have been sent to the admin with the previous style.
It selects only ``pending_review``/``editing`` items, rewrites them from the
source data with the same :func:`app.rewrite.rewrite_news` path used by the bot,
bumps their version and edits their existing admin card in place. It never
publishes to the channel and never touches published/rejected items.

Dry-run is the default (read-only database, no network, no LLM calls)::

    python -m app.rewrite_backfill
    python -m app.rewrite_backfill --apply

Prefer running ``--apply`` while the bot service is stopped so no admin click
can race a card update; optimistic version checks and status checks still
protect each item individually if the service is running.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter

from .config import Settings, load_settings
from .db import Database
from .llm import LLMClient
from .redaction import sanitize_text
from .repository import Repository, Status
from .review import card_text, review_keyboard, send_review_card
from .rewrite import rewrite_news
from .timeutil import now_ts

log = logging.getLogger(__name__)

OPEN_REVIEW_STATUSES = (Status.PENDING_REVIEW.value, Status.EDITING.value)
BACKFILL_ORIGIN = "editorial_refresh"


@dataclass
class BackfillResult:
    item_id: int
    old_version: int
    new_version: int | None = None
    words: int = 0
    paragraphs: int = 0
    saved: bool = False
    card_updated: bool = False
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.saved and self.card_updated and not self.error


async def _edit_card(
    bot: Any,
    chat_id: int,
    message_id: int,
    text: str,
    reply_markup: Any,
    *,
    retries: int = 2,
) -> bool:
    for attempt in range(retries + 1):
        try:
            await bot.edit_message_text(
                chat_id=int(chat_id),
                message_id=int(message_id),
                text=text,
                parse_mode="HTML",
                reply_markup=reply_markup,
            )
            return True
        except TelegramBadRequest as exc:
            if "message is not modified" in str(exc).lower():
                return True
            log.warning("backfill card edit rejected msg=%s: %s", message_id, str(exc)[:160])
            return False
        except TelegramRetryAfter as exc:
            if attempt >= retries:
                log.warning("backfill card edit rate-limited msg=%s", message_id)
                return False
            await asyncio.sleep(max(0.0, float(exc.retry_after or 1.0)))
        except Exception as exc:  # noqa: BLE001 - one bad card must not stop the batch
            log.warning(
                "backfill card edit failed msg=%s attempt=%d: %s",
                message_id, attempt + 1, type(exc).__name__,
            )
            if attempt >= retries:
                return False
            await asyncio.sleep(1.0 + attempt)
    return False


async def backfill_open_reviews(
    repo: Repository,
    settings: Settings,
    llm: LLMClient | Any | None = None,
    bot: Any | None = None,
    *,
    apply: bool = False,
    item_ids: Sequence[int] | None = None,
    limit: int | None = None,
    delay_seconds: float | None = None,
) -> list[BackfillResult]:
    """Plan (dry-run) or apply the editorial refresh for open review items."""
    items = repo.list_open_review_items()
    if item_ids:
        wanted = {int(x) for x in item_ids}
        items = [row for row in items if int(row["id"]) in wanted]
    if limit is not None and limit >= 0:
        items = items[: int(limit)]

    if not apply:
        results = []
        for row in items:
            body = str(row.get("body_fa") or "")
            results.append(
                BackfillResult(
                    item_id=int(row["id"]),
                    old_version=int(row["version"]),
                    words=len(body.split()),
                    paragraphs=len([p for p in body.split("\n\n") if p.strip()]),
                    saved=False,
                    card_updated=False,
                )
            )
        return results

    if llm is None:
        raise ValueError("llm is required for --apply")
    if bot is None:
        raise ValueError("bot is required for --apply")

    delay = settings.card_delay_seconds if delay_seconds is None else delay_seconds
    results: list[BackfillResult] = []
    for row in items:
        item_id = int(row["id"])
        snapshot_version = int(row["version"])
        result = BackfillResult(item_id=item_id, old_version=snapshot_version)
        try:
            item = repo.get_item(item_id)
            if not item or str(item["status"]) not in OPEN_REVIEW_STATUSES:
                result.error = "not_open_anymore"
                results.append(result)
                continue
            if int(item["version"]) != snapshot_version:
                result.error = "version_conflict"
                results.append(result)
                continue

            sources = repo.item_sources(item_id)
            all_sources = [
                {
                    "source_id": item.get("source_id"),
                    "source_name": item.get("source_name"),
                    "url": item.get("url"),
                    "title": item.get("title"),
                },
                *sources,
            ]
            output, llm_result = await rewrite_news(
                llm,
                item,
                all_sources,
                settings.prompts_dir,
                context=f"backfill item={item_id}",
            )
            result.words = len(output.body.split())
            result.paragraphs = len([p for p in output.body.split("\n\n") if p.strip()])
            new_version = repo.save_rewrite(
                item_id,
                output.title,
                output.body,
                origin=BACKFILL_ORIGIN,
                new_version=True,
                expected_version=snapshot_version,
                expected_statuses=OPEN_REVIEW_STATUSES,
                target_status=Status.PENDING_REVIEW.value,
                now=now_ts(),
            )
            if new_version is None:
                result.error = "concurrent_change"
                results.append(result)
                continue
            result.new_version = new_version
            result.saved = True
            repo.log_event(
                "rewrite_refresh",
                f"item={item_id} version={new_version} by={llm_result.label} words={result.words}",
                now_ts(),
            )
            log.info(
                "backfill saved item=%s version=%s words=%d paragraphs=%d",
                item_id, new_version, result.words, result.paragraphs,
            )

            fresh = repo.get_item(item_id) or {}
            if (
                not fresh
                or str(fresh.get("status")) not in OPEN_REVIEW_STATUSES
                or int(fresh.get("version") or 0) != int(new_version)
            ):
                result.error = "changed_after_save"
                results.append(result)
                continue
            chat_id = fresh.get("review_chat_id") or settings.admin_user_id
            message_id = fresh.get("review_message_id")
            if message_id:
                if not chat_id:
                    result.error = "no_admin_chat"
                    results.append(result)
                    continue
                updated = await _edit_card(
                    bot,
                    int(chat_id),
                    int(message_id),
                    card_text(fresh, repo.item_sources(item_id), settings),
                    review_keyboard(item_id, new_version),
                )
                if updated:
                    result.card_updated = True
                else:
                    result.error = "card_edit_failed"
            else:
                sent_id = await send_review_card(bot, repo, settings, item_id)
                if sent_id:
                    result.card_updated = True
                else:
                    result.error = "card_send_failed"

            if result.card_updated and delay > 0:
                await asyncio.sleep(float(delay))
        except Exception as exc:  # noqa: BLE001 - keep processing remaining items
            safe = sanitize_text(f"{type(exc).__name__}: {exc}", settings.secrets())
            log.error("backfill failed item=%s: %s", item_id, safe[:300])
            result.error = result.error or safe[:300]
        results.append(result)
    return results


def _result_dict(result: BackfillResult) -> dict[str, Any]:
    data = dataclasses.asdict(result)
    data["ok"] = result.ok
    return data


def _print_results(results: Sequence[BackfillResult], *, apply: bool, as_json: bool) -> None:
    if as_json:
        payload = {
            "mode": "apply" if apply else "dry-run",
            "count": len(results),
            "results": [_result_dict(r) for r in results],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    mode = "APPLY" if apply else "DRY-RUN"
    print(f"mode={mode} open_review_items={len(results)}")
    if not apply:
        for r in results:
            print(
                f"#{r.item_id} version={r.old_version} words={r.words} "
                f"paragraphs={r.paragraphs}"
            )
        return
    for r in results:
        status = "OK" if r.ok else "FAIL"
        detail = (
            f"#{r.item_id} {status} version={r.old_version}"
            f"->{r.new_version if r.new_version is not None else '?'} "
            f"words={r.words} paragraphs={r.paragraphs} "
            f"saved={r.saved} card_updated={r.card_updated}"
        )
        if r.error:
            detail += f" error={r.error}"
        print(detail)
    failed = sum(1 for r in results if not r.ok)
    print(f"summary ok={len(results) - failed} failed={failed}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.rewrite_backfill",
        description=(
            "Re-rewrite open review items with the current editorial style and "
            "update their admin cards. Dry-run by default; never publishes."
        ),
    )
    parser.add_argument("--apply", action="store_true", help="actually call the LLM and edit cards")
    parser.add_argument("--item", type=int, action="append", dest="items", help="limit to specific item id(s)")
    parser.add_argument("--limit", type=int, default=None, help="at most this many targets")
    parser.add_argument("--json", action="store_true", dest="as_json", help="machine-readable output")
    parser.add_argument("--base-dir", default=None, help="project directory (defaults to repository root)")
    parser.add_argument("--config", default=None, help="alternate config.yaml path")
    parser.add_argument("--env", default=None, help="alternate .env path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    base_dir = args.base_dir
    if base_dir is None and args.config:
        base_dir = str(Path(args.config).expanduser().resolve().parent)
    settings = load_settings(base_dir=base_dir, env_file=args.env, config_file=args.config)
    settings.validate()

    if not args.apply:
        db = Database(settings.db_path, readonly=True)
        try:
            repo = Repository(db, secrets=settings.secrets())
            results = asyncio.run(
                backfill_open_reviews(
                    repo, settings, apply=False, item_ids=args.items, limit=args.limit,
                )
            )
        finally:
            db.close()
        _print_results(results, apply=False, as_json=args.as_json)
        return 0

    db = Database(settings.db_path)
    try:
        repo = Repository(db, secrets=settings.secrets())
        llm = LLMClient.from_settings(settings)
        bot = Bot(token=settings.bot_token)

        async def _run() -> list[BackfillResult]:
            try:
                return await backfill_open_reviews(
                    repo, settings, llm, bot, apply=True, item_ids=args.items, limit=args.limit,
                )
            finally:
                await bot.session.close()

        results = asyncio.run(_run())
    finally:
        db.close()
    _print_results(results, apply=True, as_json=args.as_json)
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
