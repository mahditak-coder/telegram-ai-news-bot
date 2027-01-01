"""Remove low-score pending review cards and reject them safely.

This maintenance tool is separate from the pipeline and never publishes to the
channel. It targets only ``pending_review`` items with a stored non-urgent
score below the configured threshold (default ``processing.min_score``). For
each target it:

1. atomically rejects the item in SQLite with ``reject_reason=low_score_cleanup``
   and a cooldown window (optimistic version/status/score guard);
2. tries to delete the admin review card from the Telegram chat;
3. if Telegram refuses deletion (e.g. message too old), edits the card into an
   inert message without buttons.

Editing items, urgent items, published/publishing/approved items and old
channel posts are never touched. Dry-run is the default (read-only database,
no network)::

    python -m app.review_cleanup
    python -m app.review_cleanup --apply

Prefer running ``--apply`` while the bot service is stopped so no admin click
can race card cleanup; the optimistic DB guard still protects each item if the
service is running.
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
from aiogram.exceptions import TelegramRetryAfter

from .config import Settings, load_settings
from .db import Database
from .post import REMOVED_LOW_SCORE_HEADER
from .redaction import sanitize_text
from .repository import Repository
from .review import card_text, edit_card_safe
from .timeutil import now_ts

log = logging.getLogger(__name__)

CLEANUP_REASON = "low_score_cleanup"


@dataclass
class CleanupResult:
    item_id: int
    score: float | None
    version: int
    card_message_id: int | None = None
    rejected: bool = False
    card_deleted: bool = False
    card_edited: bool = False
    error: str = ""

    @property
    def card_cleaned(self) -> bool:
        return self.card_deleted or self.card_edited or self.card_message_id is None

    @property
    def ok(self) -> bool:
        return self.rejected and self.card_cleaned and not self.error


async def _delete_card(bot: Any, chat_id: int, message_id: int, *, retries: int = 1) -> bool:
    for attempt in range(retries + 1):
        try:
            await bot.delete_message(chat_id=int(chat_id), message_id=int(message_id))
            return True
        except TelegramRetryAfter as exc:
            if attempt >= retries:
                return False
            await asyncio.sleep(max(0.0, float(exc.retry_after or 1.0)))
        except Exception as exc:  # noqa: BLE001 - refusal/timeout falls back to inert edit
            log.info(
                "cleanup card delete failed msg=%s: %s",
                message_id, type(exc).__name__,
            )
            return False
    return False


async def cleanup_low_score_reviews(
    repo: Repository,
    settings: Settings,
    bot: Any | None = None,
    *,
    apply: bool = False,
    below_score: float | None = None,
    item_ids: Sequence[int] | None = None,
    limit: int | None = None,
    delay_seconds: float | None = None,
) -> list[CleanupResult]:
    """Plan (dry-run) or apply low-score pending-review cleanup."""
    threshold = float(settings.min_score if below_score is None else below_score)
    if not (1.0 <= threshold <= 10.0):
        raise ValueError("below_score must be between 1 and 10")
    items = repo.list_low_score_pending_reviews(threshold)
    if item_ids:
        wanted = {int(x) for x in item_ids}
        items = [row for row in items if int(row["id"]) in wanted]
    if limit is not None and limit >= 0:
        items = items[: int(limit)]

    if not apply:
        results: list[CleanupResult] = []
        for row in items:
            score = row.get("score")
            results.append(
                CleanupResult(
                    item_id=int(row["id"]),
                    score=float(score) if score is not None else None,
                    version=int(row["version"]),
                    card_message_id=(
                        int(row["review_message_id"]) if row.get("review_message_id") else None
                    ),
                )
            )
        return results

    if bot is None:
        raise ValueError("bot is required for --apply")

    delay = settings.card_delay_seconds if delay_seconds is None else delay_seconds
    results = []
    for row in items:
        item_id = int(row["id"])
        version = int(row["version"])
        score = row.get("score")
        result = CleanupResult(
            item_id=item_id,
            score=float(score) if score is not None else None,
            version=version,
            card_message_id=int(row["review_message_id"]) if row.get("review_message_id") else None,
        )
        try:
            rejected = repo.reject_pending_low_score(
                item_id,
                version,
                below_score=threshold,
                reason=CLEANUP_REASON,
                cooldown_until=repo.cooldown_until(days=settings.rejected_cooldown_days),
                now=now_ts(),
            )
            if not rejected:
                result.error = "not_eligible_or_changed"
                results.append(result)
                continue
            result.rejected = True
            repo.log_event(
                CLEANUP_REASON,
                f"item={item_id} version={version} score={result.score} reason={CLEANUP_REASON}",
                now_ts(),
            )

            fresh = repo.get_item(item_id) or row
            chat_id = fresh.get("review_chat_id") or settings.admin_user_id
            message_id = fresh.get("review_message_id")
            if message_id:
                if not chat_id:
                    result.error = "no_admin_chat"
                else:
                    deleted = await _delete_card(bot, int(chat_id), int(message_id))
                    if deleted:
                        result.card_deleted = True
                    else:
                        edited = await edit_card_safe(
                            bot,
                            int(chat_id),
                            int(message_id),
                            card_text(
                                fresh,
                                repo.item_sources(item_id),
                                settings,
                                header=REMOVED_LOW_SCORE_HEADER,
                            ),
                            None,
                        )
                        if edited:
                            result.card_edited = True
                        else:
                            result.error = "card_cleanup_failed"
            log.info(
                "review cleanup item=%s score=%s version=%s rejected=%s deleted=%s edited=%s error=%s",
                item_id, result.score, version, result.rejected,
                result.card_deleted, result.card_edited, result.error or "-",
            )
            if result.ok and delay > 0:
                await asyncio.sleep(float(delay))
        except Exception as exc:  # noqa: BLE001 - one bad card must not stop the batch
            safe = sanitize_text(f"{type(exc).__name__}: {exc}", settings.secrets())
            log.error("review cleanup failed item=%s: %s", item_id, safe[:300])
            result.error = result.error or safe[:300]
        results.append(result)
    return results


def _result_dict(result: CleanupResult) -> dict[str, Any]:
    data = dataclasses.asdict(result)
    data["card_cleaned"] = result.card_cleaned
    data["ok"] = result.ok
    return data


def _print_results(
    results: Sequence[CleanupResult], *, apply: bool, below_score: float, as_json: bool
) -> None:
    if as_json:
        payload = {
            "mode": "apply" if apply else "dry-run",
            "below_score": below_score,
            "count": len(results),
            "results": [_result_dict(r) for r in results],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    mode = "APPLY" if apply else "DRY-RUN"
    print(f"mode={mode} below_score={below_score:g} pending_low_score={len(results)}")
    if not apply:
        for r in results:
            score = "—" if r.score is None else f"{r.score:g}"
            card = r.card_message_id if r.card_message_id is not None else "—"
            print(f"#{r.item_id} score={score} version={r.version} card={card}")
        return
    for r in results:
        score = "—" if r.score is None else f"{r.score:g}"
        if r.card_deleted:
            card_action = "deleted"
        elif r.card_edited:
            card_action = "edited_inert"
        elif r.card_message_id is None:
            card_action = "no_card"
        else:
            card_action = "failed"
        status = "OK" if r.ok else "FAIL"
        detail = (
            f"#{r.item_id} {status} score={score} version={r.version} "
            f"rejected={r.rejected} card={card_action}"
        )
        if r.error:
            detail += f" error={r.error}"
        print(detail)
    failed = sum(1 for r in results if not r.ok)
    print(f"summary ok={len(results) - failed} failed={failed}")


def _score_arg(value: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be a number between 1 and 10") from exc
    if not (1.0 <= number <= 10.0):
        raise argparse.ArgumentTypeError("must be between 1 and 10")
    return number


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.review_cleanup",
        description=(
            "Reject pending review cards below the score threshold, delete them from the "
            "admin chat (or make them inert), and never publish. Dry-run by default."
        ),
    )
    parser.add_argument("--apply", action="store_true", help="actually reject and clean up cards")
    parser.add_argument(
        "--below-score",
        type=_score_arg,
        default=None,
        help="target scores below this value (default: processing.min_score from config)",
    )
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
    threshold = float(settings.min_score if args.below_score is None else args.below_score)

    if not args.apply:
        db = Database(settings.db_path, readonly=True)
        try:
            repo = Repository(db, secrets=settings.secrets())
            results = asyncio.run(
                cleanup_low_score_reviews(
                    repo,
                    settings,
                    apply=False,
                    below_score=threshold,
                    item_ids=args.items,
                    limit=args.limit,
                )
            )
        finally:
            db.close()
        _print_results(results, apply=False, below_score=threshold, as_json=args.as_json)
        return 0

    db = Database(settings.db_path)
    try:
        repo = Repository(db, secrets=settings.secrets())
        bot = Bot(token=settings.bot_token)

        async def _run() -> list[CleanupResult]:
            try:
                return await cleanup_low_score_reviews(
                    repo,
                    settings,
                    bot,
                    apply=True,
                    below_score=threshold,
                    item_ids=args.items,
                    limit=args.limit,
                )
            finally:
                await bot.session.close()

        results = asyncio.run(_run())
    finally:
        db.close()
    _print_results(results, apply=True, below_score=threshold, as_json=args.as_json)
    return 0 if all(r.ok for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
