"""Collection and processing pipeline."""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import asdict, dataclass
from typing import Any, Awaitable, Callable, Mapping, Sequence

import httpx

from .config import Settings, SourceConfig, is_unverified_source
from .dedup import find_cross_language_duplicate, find_duplicate, normalize_title, normalize_url
from .llm import AllModelsFailed, LLMClient
from .redaction import redact_url, sanitize_text
from .repository import ItemDraft, Repository, Status, seen_keys
from .rewrite import rewrite_news
from .scoring import score_batch
from .sources import FeedError, FeedItem, fetch_feed
from .timeutil import now_ts, start_of_day_ts

log = logging.getLogger(__name__)

ReviewNotifier = Callable[[int], Awaitable[bool]]


@dataclass
class CollectReport:
    sources_ok: int = 0
    sources_failed: int = 0
    entries: int = 0
    new_items: int = 0
    duplicates_merged: int = 0
    cross_language_merged: int = 0
    skipped_seen: int = 0
    skipped_old: int = 0
    skipped_undated: int = 0
    skipped_low_trust: int = 0


@dataclass
class ProcessReport:
    scored: int = 0
    rejected_low_score: int = 0
    rewritten: int = 0
    review_cards_resent: int = 0
    llm_errors: int = 0


class Collector:
    def __init__(self, repo: Repository, settings: Settings, client: httpx.AsyncClient) -> None:
        self.repo = repo
        self.settings = settings
        self.client = client

    async def _fetch_all(
        self, now: int, *, force: bool = False
    ) -> tuple[list[tuple[SourceConfig, FeedItem]], int, list[tuple[SourceConfig, str]], int]:
        """Fetch due enabled sources concurrently and record source health.

        Load is controlled per source: unsupported methods are never fetched,
        ``interval_minutes`` skips sources that are not due yet, each source gets
        its own timeout override, and a bounded semaphore limits concurrency.
        """
        self.repo.sync_sources(self.settings.sources, now)
        health = {str(h["id"]): h for h in self.repo.source_health()}
        due: list[SourceConfig] = []
        for source in self.settings.sources:
            if not (source.effectively_enabled() and source.url):
                continue
            if not force and source.interval_minutes > 0:
                row = health.get(source.id) or {}
                last_attempt = max(int(row.get("last_ok_at") or 0), int(row.get("last_error_at") or 0))
                if last_attempt and now - last_attempt < int(source.interval_minutes) * 60:
                    log.debug("source skipped (not due) id=%s interval=%s", source.id, source.interval_minutes)
                    continue
            due.append(source)
        sources = due
        if not sources:
            log.debug("collection: no due enabled sources")
            return [], 0, [], 0

        sem = asyncio.Semaphore(max(1, int(self.settings.collect_concurrency)))

        async def one(src: SourceConfig) -> tuple[SourceConfig, list[FeedItem], int | None, str | None]:
            async with sem:
                try:
                    timeout = (
                        float(src.timeout_seconds)
                        if src.timeout_seconds and src.timeout_seconds > 0
                        else float(self.settings.request_timeout_seconds)
                    )
                    items, entry_count = await fetch_feed(
                        self.client,
                        src,
                        timeout=timeout,
                        max_summary_chars=self.settings.max_summary_chars,
                        now=now,
                    )
                    return src, items, entry_count, None
                except FeedError as exc:
                    return src, [], None, sanitize_text(str(exc), self.settings.secrets())
                except Exception as exc:  # noqa: BLE001
                    return src, [], None, sanitize_text(
                        f"{type(exc).__name__}: {str(exc)[:300]}", self.settings.secrets()
                    )

        results = await asyncio.gather(*(one(s) for s in sources))
        fetched: list[tuple[SourceConfig, FeedItem]] = []
        failures: list[tuple[SourceConfig, str]] = []
        ok_count = 0
        entries = 0
        for src, items, entry_count, error in results:
            if error is not None:
                safe_error = sanitize_text(error, self.settings.secrets())
                failures.append((src, safe_error))
                self.repo.record_source_failure(src.id, safe_error, now)
                log.warning(
                    "source failed id=%s url=%s error=%s",
                    src.id, redact_url(src.url), safe_error,
                )
                continue
            ok_count += 1
            entries += int(entry_count or 0)
            self.repo.record_source_success(src.id, int(entry_count or 0), now)
            for it in items:
                fetched.append((src, it))
        return fetched, ok_count, failures, entries

    async def fetch_latest_for_test(self, limit: int = 30) -> list[tuple[SourceConfig, FeedItem, int]]:
        """Fetch enabled feeds and return the newest dated entries (no age/installed filter)."""
        now = now_ts()
        fetched, _ok, _failures, _entries = await self._fetch_all(now, force=True)
        candidates: list[tuple[SourceConfig, FeedItem, int]] = []
        for src, item in fetched:
            if item.published_at is None:
                continue
            published_at = int(item.published_at)
            if published_at <= 0:
                continue
            if published_at > now + 3600:
                published_at = now
            candidates.append((src, item, published_at))
        candidates.sort(key=lambda entry: (entry[2], entry[0].id), reverse=True)
        return candidates[: max(1, int(limit))]

    def _merge_event_source(
        self,
        match: dict[str, Any],
        existing: list[dict[str, Any]],
        src: SourceConfig,
        item: FeedItem,
        *,
        canonical_url: str,
        title_norm: str,
        published_at: int,
        now: int,
    ) -> bool:
        """Attach a matching source; promote higher-authority source to primary.

        Official announcements/releases outrank specialist media, which outrank
        general media and community/aggregator posts. The previous primary is
        preserved in ``item_sources`` so no attribution is lost.
        """
        item_id = int(match["id"])
        upgraded = self.repo.upgrade_primary_source(
            item_id,
            source_id=src.id,
            source_name=src.name,
            source_type=src.source_type,
            source_priority=src.editorial_priority,
            weight=src.weight,
            url=item.url,
            title=item.title,
            title_norm=title_norm,
            summary=item.summary,
            canonical_url=canonical_url,
            published_at=published_at,
            image_url=item.image_url,
            unverified_below=self.settings.unverified_below,
            now=now,
        )
        if upgraded:
            match.update({
                "source_id": src.id,
                "source_name": src.name,
                "source_weight": src.weight,
                "source_type": src.source_type,
                "source_priority": src.editorial_priority,
                "url": item.url,
                "canonical_url": canonical_url,
                "title": item.title,
                "title_norm": title_norm,
                "summary": item.summary,
                "image_url": item.image_url,
                "published_at": published_at,
            })
            self.repo.refresh_unverified(item_id, self.settings.unverified_below)
            return True
        added = self.repo.add_item_source(
            item_id,
            source_id=src.id,
            source_name=src.name,
            url=item.url,
            title=item.title,
            weight=src.weight,
            now=now,
            source_type=src.source_type,
            source_priority=src.editorial_priority,
        )
        self.repo.refresh_unverified(item_id, self.settings.unverified_below)
        return added

    async def collect(self) -> CollectReport:
        report = CollectReport()
        now = now_ts()
        installed_at = self.repo.ensure_installed_at(now)
        self.repo.cleanup_seen(now)
        fetched, ok_count, failures, entries = await self._fetch_all(now)
        report.sources_ok = ok_count
        report.sources_failed = len(failures)
        report.entries = entries
        if not fetched and not failures:
            return report

        # Existing items used for URL/title/similarity/event-cluster dedup.
        existing: list[dict[str, Any]] = self.repo.recent_items(
            now - int(self.settings.compare_window_hours * 3600)
        )
        min_published = now - int(self.settings.max_age_hours * 3600)
        min_published = max(min_published, installed_at)
        day_start_ts = start_of_day_ts(now, self.settings.timezone)

        # Oldest first so the earliest report of an event becomes the primary item.
        fetched.sort(key=lambda pair: (pair[1].published_at or 0, pair[0].id))

        for src, item in fetched:
            if item.published_at is None:
                report.skipped_undated += 1
                continue
            published_at = int(item.published_at)
            if published_at > now + 3600:
                published_at = now  # guard against clock skew in feeds
            if published_at < installed_at or published_at < min_published:
                report.skipped_old += 1
                continue

            canonical_url = item.canonical_url or normalize_url(item.url)
            title_norm = item.title_norm or normalize_title(item.title)
            keys = seen_keys(canonical_url, title_norm)

            match, kind = find_duplicate(
                canonical_url, title_norm, existing, self.settings.title_similarity_threshold
            )
            if match is not None:
                status = str(match.get("status") or "")
                if status == Status.REJECTED.value:
                    report.skipped_seen += 1
                    continue
                if kind == "url" or (match.get("canonical_url") == canonical_url):
                    report.skipped_seen += 1
                    continue
                if src.id == match.get("source_id"):
                    # Same outlet, different URL, near-identical title: treat as its own duplicate.
                    report.skipped_seen += 1
                    self.repo.record_seen(keys, item_id=int(match["id"]), reason="duplicate_same_source",
                                          expires_at=None, now=now)
                    continue
                # Same event from another source: merge, or promote if higher authority.
                added = self._merge_event_source(
                    match, existing, src, item, canonical_url=canonical_url,
                    title_norm=title_norm, published_at=published_at, now=now,
                )
                self.repo.record_seen(keys, item_id=int(match["id"]), reason="duplicate_merged", expires_at=None, now=now)
                if added:
                    report.duplicates_merged += 1
                else:
                    report.skipped_seen += 1
                log.info(
                    "dedup merged id=%s by=%s source=%s kind=%s",
                    match["id"], src.id, kind, report.duplicates_merged,
                )
                continue

            # Cross-language duplicate of an item collected today: merge as a secondary source.
            xl_match, xl_info = find_cross_language_duplicate(
                item.language, item.title, item.summary, existing, day_start_ts
            )
            if xl_match is not None:
                status = str(xl_match.get("status") or "")
                if status == Status.REJECTED.value:
                    report.skipped_seen += 1
                    continue
                if src.id == xl_match.get("source_id"):
                    report.skipped_seen += 1
                    self.repo.record_seen(keys, item_id=None, reason="duplicate_same_source_cross_language",
                                          expires_at=None, now=now)
                    continue
                added = self._merge_event_source(
                    xl_match, existing, src, item, canonical_url=canonical_url,
                    title_norm=title_norm, published_at=published_at, now=now,
                )
                self.repo.record_seen(keys, item_id=int(xl_match["id"]),
                                      reason="duplicate_merged_cross_language", expires_at=None, now=now)
                if added:
                    report.duplicates_merged += 1
                    report.cross_language_merged += 1
                else:
                    report.skipped_seen += 1
                log.info(
                    "dedup merged cross-language id=%s by=%s shared=%s",
                    xl_match["id"], src.id, xl_info.get("total", 0),
                )
                continue

            if self.repo.is_seen(keys, now):
                report.skipped_seen += 1
                continue

            unverified = is_unverified_source(
                src.source_type, src.weight, self.settings.unverified_below
            )
            if unverified and self.settings.drop_low_trust:
                report.skipped_low_trust += 1
                self.repo.record_seen(keys, item_id=None, reason="low_trust", expires_at=None, now=now)
                continue

            draft = ItemDraft(
                source_id=src.id,
                source_name=src.name,
                source_weight=src.weight,
                url=item.url,
                canonical_url=canonical_url,
                title=item.title,
                title_norm=title_norm,
                summary=item.summary,
                language=item.language,
                category=src.category,
                image_url=item.image_url,
                published_at=published_at,
                fetched_at=now,
                unverified=unverified,
                source_type=src.source_type,
                source_priority=src.editorial_priority,
            )
            new_id = self.repo.insert_item(draft, now=now)
            if new_id is None:
                report.skipped_seen += 1
                continue
            report.new_items += 1
            self.repo.record_seen(keys, item_id=new_id, reason="collected", expires_at=None, now=now)
            existing.append(
                {
                    "id": new_id,
                    "canonical_url": canonical_url,
                    "title_norm": title_norm,
                    "title": item.title,
                    "summary": item.summary,
                    "language": item.language,
                    "status": Status.FRESH.value,
                    "fetched_at": now,
                    "created_at": now,
                    "published_at": published_at,
                    "source_id": src.id,
                    "source_name": src.name,
                    "source_weight": src.weight,
                    "source_type": src.source_type,
                    "source_priority": src.editorial_priority,
                    "unverified": int(unverified),
                }
            )

        stale_marked = self.repo.mark_stale_items(now, self.settings.stale_after_hours)
        self.repo.set_setting("last_collection_at", str(now))
        self.repo.set_setting("last_collection_stats", json.dumps(asdict(report), ensure_ascii=False))
        self.repo.log_event(
            "collect",
            f"ok={report.sources_ok} fail={report.sources_failed} new={report.new_items} "
            f"merged={report.duplicates_merged} xlang={report.cross_language_merged} stale={stale_marked}",
            now,
        )
        log.info(
            "collection done sources_ok=%d sources_failed=%d entries=%d new=%d merged=%d xlang=%d seen=%d old=%d stale=%d",
            report.sources_ok, report.sources_failed, report.entries, report.new_items,
            report.duplicates_merged, report.cross_language_merged, report.skipped_seen,
            report.skipped_old, stale_marked,
        )
        return report


class Processor:
    def __init__(
        self,
        repo: Repository,
        settings: Settings,
        llm: LLMClient,
        client: httpx.AsyncClient,
        notify_review: ReviewNotifier | None = None,
    ) -> None:
        self.repo = repo
        self.settings = settings
        self.llm = llm
        self.client = client
        self.notify_review = notify_review

    async def process_cycle(self) -> ProcessReport:
        report = ProcessReport()
        now = now_ts()
        self.repo.mark_stale_items(now, self.settings.stale_after_hours)
        self.repo.cleanup_seen(now)

        # ---------- 1) batch scoring of fresh unscored items ----------
        secrets = self.settings.secrets()
        batch_size = self.settings.score_batch_size
        unscored = self.repo.get_unscored(
            batch_size * self.settings.score_batches_per_cycle, now=now
        )
        for start in range(0, len(unscored), batch_size):
            batch = unscored[start : start + batch_size]
            if not batch:
                continue
            try:
                results, llm_result = await score_batch(self.llm, batch)
            except AllModelsFailed as exc:
                report.llm_errors += 1
                safe_err = sanitize_text(str(exc), secrets)
                self.repo.record_llm_error("scoring", safe_err, now)
                log.error("scoring failed for %d items: %s", len(batch), safe_err)
                for it in batch:
                    self.repo.record_attempt_failure(
                        int(it["id"]), sanitize_text(f"scoring failed: {safe_err[:300]}", secrets),
                        max_attempts=self.settings.max_attempts, now=now,
                        base_seconds=self.settings.llm_retry_base_seconds,
                        max_seconds=self.settings.llm_retry_max_seconds,
                    )
                break
            for res in results:
                new_status = self.repo.set_score(
                    res.id,
                    res.score,
                    res.urgent,
                    min_score=self.settings.min_score,
                    cooldown_days=self.settings.rejected_cooldown_days,
                    now=now,
                )
                if new_status == Status.REJECTED.value:
                    report.rejected_low_score += 1
                else:
                    report.scored += 1
                log.info(
                    "scored item=%s score=%.1f urgent=%s status=%s by=%s",
                    res.id, res.score, res.urgent, new_status, llm_result.label,
                )

        # ---------- 2) rewrite candidates (no daily publication cap) ----------
        now = now_ts()
        candidates = self.repo.get_rewrite_candidates(
            limit=max(50, self.settings.rewrite_per_cycle * 3), now=now
        )
        selected = candidates[: max(0, int(self.settings.rewrite_per_cycle))]
        log.info(
            "processing candidates=%d selected=%d",
            len(candidates), len(selected),
        )
        for item in selected:
            ok = await self._rewrite_and_prepare(item, now)
            if ok:
                report.rewritten += 1

        # ---------- 3) send review cards (new + retries whose backoff elapsed) ----------
        if self.notify_review is not None:
            send_now = now_ts()
            limit = max(5, self.settings.rewrite_per_cycle)
            for item in self.repo.get_unsent_reviews(limit=limit, now=send_now):
                try:
                    if await self.notify_review(int(item["id"])):
                        report.review_cards_resent += 1
                except Exception as exc:  # noqa: BLE001
                    log.error("sending review card failed item=%s: %s", item["id"], type(exc).__name__)

        self.repo.set_setting("last_processing_at", str(now))
        self.repo.log_event(
            "process",
            f"scored={report.scored} low={report.rejected_low_score} rewritten={report.rewritten} "
            f"llm_errors={report.llm_errors}",
            now,
        )
        return report

    async def process_test_item(self, item_id: int) -> tuple[bool, str]:
        """Force one existing/new item through score -> rewrite -> review card.

        Ignores low-score rejection so ``/test`` always yields a real review card
        for the admin (score is clamped up only in this test path).
        """
        now = now_ts()
        item = self.repo.get_item(item_id)
        if not item:
            return False, "not_found"
        status = str(item["status"])
        if status == Status.PUBLISHED.value:
            return False, "already_published"
        if status in (Status.APPROVED.value, Status.PUBLISHING.value):
            return False, "already_approved"
        if status == Status.REJECTED.value:
            return False, "rejected"
        if status == Status.FAILED.value:
            return False, "failed"
        if status == Status.EDITING.value:
            self.repo.cancel_editing(item_id, now)
            item = self.repo.get_item(item_id) or item
            status = str(item["status"])

        if status == Status.PENDING_REVIEW.value and item.get("title_fa"):
            if self.notify_review is None:
                return False, "no_notifier"
            try:
                sent = await self.notify_review(item_id)
            except Exception as exc:  # noqa: BLE001
                log.error("test card failed item=%s: %s", item_id, type(exc).__name__)
                return False, "card_failed"
            return (True, "card_sent") if sent else (False, "card_failed")

        if status in (Status.FRESH.value, Status.STALE.value):
            score_val = item.get("score")
            urgent_val = bool(item.get("urgent"))
            if score_val is None:
                try:
                    results, _llm_result = await score_batch(self.llm, [item])
                except AllModelsFailed as exc:
                    safe_err = sanitize_text(str(exc), self.settings.secrets())
                    self.repo.record_llm_error("scoring", safe_err, now)
                    self.repo.record_attempt_failure(
                        item_id, sanitize_text(f"scoring failed: {safe_err[:300]}", self.settings.secrets()),
                        max_attempts=self.settings.max_attempts, now=now,
                        base_seconds=self.settings.llm_retry_base_seconds,
                        max_seconds=self.settings.llm_retry_max_seconds,
                    )
                    return False, "scoring_failed"
                except Exception as exc:  # noqa: BLE001
                    safe_err = sanitize_text(f"{type(exc).__name__}: {exc}", self.settings.secrets())
                    self.repo.record_llm_error("scoring", safe_err, now)
                    self.repo.record_attempt_failure(
                        item_id, sanitize_text(f"scoring error: {safe_err[:300]}", self.settings.secrets()),
                        max_attempts=self.settings.max_attempts, now=now,
                        base_seconds=self.settings.llm_retry_base_seconds,
                        max_seconds=self.settings.llm_retry_max_seconds,
                    )
                    return False, "scoring_failed"
                score_val = float(results[0].score)
                urgent_val = bool(results[0].urgent)
            # Keep the real score when it is already high enough; only lift low scores in test mode.
            forced_score = max(float(score_val), float(self.settings.min_score))
            new_status = self.repo.set_score(
                item_id, forced_score, urgent_val, min_score=float(self.settings.min_score), now=now
            )
            if new_status == Status.REJECTED.value:
                # Extremely defensive: set_score should not reject clamped scores.
                self.repo.update_fields(item_id, {"status": Status.SCORED.value, "score": forced_score}, now=now)
                new_status = Status.SCORED.value
            self.repo.log_event(
                "test_score",
                f"item={item_id} score={forced_score:.1f} urgent={urgent_val} status={new_status}",
                now,
            )
            item = self.repo.get_item(item_id) or item
            status = str(item["status"])

        if status not in (Status.SCORED.value, Status.STALE.value):
            return False, f"bad_status:{status}"

        ok = await self._rewrite_and_prepare(item, now)
        if not ok:
            fresh = self.repo.get_item(item_id) or {}
            return False, str(fresh.get("last_error") or "rewrite_failed")
        if self.notify_review is None:
            return False, "no_notifier"
        try:
            sent = await self.notify_review(item_id)
        except Exception as exc:  # noqa: BLE001
            log.error("test review card failed item=%s: %s", item_id, type(exc).__name__)
            return False, "card_failed"
        if not sent:
            return False, "card_failed"
        fresh = self.repo.get_item(item_id) or {}
        if fresh.get("status") != Status.PENDING_REVIEW.value or not fresh.get("review_message_id"):
            return False, "card_failed"
        return True, "rewritten"

    async def _rewrite_and_prepare(self, item: Mapping[str, Any], now: int) -> bool:
        item_id = int(item["id"])
        version = int(item["version"])
        status = str(item["status"])
        if status not in (Status.SCORED.value, Status.STALE.value):
            return False
        sources = self.repo.item_sources(item_id)
        all_sources = [
            {"source_id": item.get("source_id"), "source_name": item.get("source_name"),
             "url": item.get("url"), "title": item.get("title")},
            *sources,
        ]
        try:
            output, llm_result = await rewrite_news(
                self.llm, item, all_sources, self.settings.prompts_dir, context=f"item={item_id}"
            )
        except AllModelsFailed as exc:
            safe_err = sanitize_text(str(exc), self.settings.secrets())
            self.repo.record_llm_error("rewrite", safe_err, now)
            new_status = self.repo.record_attempt_failure(
                item_id, sanitize_text(f"rewrite failed: {safe_err[:300]}", self.settings.secrets()),
                max_attempts=self.settings.max_attempts, now=now,
                base_seconds=self.settings.llm_retry_base_seconds,
                max_seconds=self.settings.llm_retry_max_seconds,
            )
            log.error("rewrite failed item=%s new_status=%s: %s", item_id, new_status, safe_err)
            return False
        except Exception as exc:  # noqa: BLE001
            safe_err = sanitize_text(f"{type(exc).__name__}: {exc}", self.settings.secrets())
            self.repo.record_llm_error("rewrite", safe_err, now)
            self.repo.record_attempt_failure(
                item_id, sanitize_text(f"rewrite error: {safe_err[:300]}", self.settings.secrets()),
                max_attempts=self.settings.max_attempts, now=now,
                base_seconds=self.settings.llm_retry_base_seconds,
                max_seconds=self.settings.llm_retry_max_seconds,
            )
            log.error("unexpected rewrite error item=%s: %s", item_id, safe_err)
            return False

        # State transition: scored/stale -> rewritten -> pending_review with version check.
        moved = self.repo.transition(
            item_id, Status.REWRITTEN.value,
            expected_statuses=(Status.SCORED.value, Status.STALE.value),
            expected_version=version, now=now,
        )
        if not moved:
            log.info("rewrite skipped (concurrent change) item=%s", item_id)
            return False
        new_version = self.repo.save_rewrite(
            item_id, output.title, output.body,
            origin="rewrite", new_version=False, expected_version=version,
            expected_statuses=(Status.REWRITTEN.value,),
            target_status=Status.PENDING_REVIEW.value, now=now,
        )
        if new_version is None:
            log.error("save_rewrite conflict item=%s", item_id)
            return False
        self.repo.log_event(
            "rewrite",
            f"item={item_id} version={new_version} by={llm_result.label} words={len(output.body.split())}",
            now,
        )
        log.info(
            "rewritten item=%s version=%s by=%s words=%d",
            item_id, new_version, llm_result.label, len(output.body.split()),
        )
        return True
