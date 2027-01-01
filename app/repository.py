"""Repository: all SQL and state-machine rules for news items."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Sequence

from .config import (
    SourceConfig,
    is_unverified_source,
    source_authority,
)
from .db import Database
from .redaction import sanitize_text
from .timeutil import format_local, now_ts

# Items waiting in a queue for this long move into an aged priority bucket so
# continuous fresh inflow cannot starve them indefinitely.
QUEUE_AGING_SECONDS = 3600


class Status(str, Enum):
    FRESH = "fresh"                  # تازه
    SCORED = "scored"                # امتیازخورده
    REWRITTEN = "rewritten"          # بازنویسی‌شده
    PENDING_REVIEW = "pending_review"  # در انتظار تأیید
    EDITING = "editing"              # در حال ویرایش
    APPROVED = "approved"            # تأییدشده
    PUBLISHING = "publishing"        # در حال انتشار
    PUBLISHED = "published"          # منتشرشده
    REJECTED = "rejected"            # ردشده
    STALE = "stale"                  # کهنه
    FAILED = "failed"                # ناموفق


STATUS_LABELS_FA: dict[str, str] = {
    Status.FRESH.value: "تازه",
    Status.SCORED.value: "امتیازخورده",
    Status.REWRITTEN.value: "بازنویسی‌شده",
    Status.PENDING_REVIEW.value: "در انتظار تأیید",
    Status.EDITING.value: "در حال ویرایش",
    Status.APPROVED.value: "تأییدشده",
    Status.PUBLISHING.value: "در حال انتشار",
    Status.PUBLISHED.value: "منتشرشده",
    Status.REJECTED.value: "ردشده",
    Status.STALE.value: "کهنه",
    Status.FAILED.value: "ناموفق",
}

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    Status.FRESH.value: {Status.SCORED.value, Status.STALE.value, Status.FAILED.value, Status.REJECTED.value},
    Status.SCORED.value: {
        Status.REWRITTEN.value, Status.PENDING_REVIEW.value, Status.STALE.value,
        Status.FAILED.value, Status.REJECTED.value,
    },
    Status.STALE.value: {
        Status.SCORED.value, Status.REWRITTEN.value, Status.PENDING_REVIEW.value,
        Status.FAILED.value, Status.REJECTED.value, Status.STALE.value,
    },
    Status.REWRITTEN.value: {
        Status.PENDING_REVIEW.value, Status.REWRITTEN.value, Status.FAILED.value, Status.REJECTED.value,
    },
    Status.PENDING_REVIEW.value: {
        Status.EDITING.value, Status.APPROVED.value, Status.REJECTED.value,
        Status.PENDING_REVIEW.value, Status.FAILED.value,
    },
    Status.EDITING.value: {Status.PENDING_REVIEW.value, Status.REJECTED.value, Status.FAILED.value},
    Status.APPROVED.value: {Status.PUBLISHING.value, Status.REJECTED.value, Status.FAILED.value},
    Status.PUBLISHING.value: {Status.PUBLISHED.value, Status.FAILED.value},
    Status.PUBLISHED.value: set(),
    Status.REJECTED.value: set(),
    Status.FAILED.value: {Status.PUBLISHING.value, Status.REJECTED.value, Status.PENDING_REVIEW.value},
}

REVIEW_CLAIM_TTL_SECONDS = 300

# Queue buckets. They partition QUEUE_STATUSES so their counts always sum to
# queue_count() and each stage has a clear, non-overlapping label in the UI.
QUEUE_PROCESSING_STATUSES = (
    Status.FRESH.value, Status.SCORED.value, Status.REWRITTEN.value,
)
QUEUE_REVIEW_STATUSES = (
    Status.PENDING_REVIEW.value, Status.EDITING.value,
)
QUEUE_PUBLISHING_STATUSES = (
    Status.APPROVED.value, Status.PUBLISHING.value,
)
QUEUE_STALE_STATUSES = (Status.STALE.value,)
QUEUE_STATUSES = (
    *QUEUE_PROCESSING_STATUSES,
    *QUEUE_REVIEW_STATUSES,
    *QUEUE_PUBLISHING_STATUSES,
    *QUEUE_STALE_STATUSES,
)


class InvalidTransition(Exception):
    """Raised when a requested state change is not allowed."""


def seen_url_key(canonical_url: str) -> str:
    return "url:" + hashlib.sha1(canonical_url.encode("utf-8")).hexdigest()


def seen_title_key(title_norm: str) -> str:
    return "title:" + hashlib.sha1(title_norm.encode("utf-8")).hexdigest()


def seen_keys(url: str, title_norm: str) -> tuple[str, str]:
    return seen_url_key(url), seen_title_key(title_norm)


@dataclass
class ItemDraft:
    source_id: str
    source_name: str
    source_weight: float
    url: str
    canonical_url: str
    title: str
    title_norm: str
    summary: str
    language: str
    category: str
    image_url: str | None
    published_at: int
    fetched_at: int
    unverified: bool = False
    source_type: str = "media"
    source_priority: int = 2


class Repository:
    def __init__(self, db: Database, *, secrets: Iterable[str] = ()) -> None:
        self.db = db
        self._secrets = tuple(str(s) for s in secrets if s)

    def _sanitize(self, text: object, limit: int | None = None) -> str:
        """Redact configured secrets and URL tokens before storing/logging."""
        cleaned = sanitize_text(text, self._secrets)
        return cleaned[:limit] if limit is not None else cleaned

    # ------------------------------------------------------------------
    # settings (key/value)
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: str | None = None) -> str | None:
        row = self.db.query_one("SELECT value FROM settings WHERE key = ?", (key,))
        return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def ensure_installed_at(self, now: int | None = None) -> int:
        """First-run timestamp: only news newer than this are processed on install."""
        now = now or now_ts()
        existing = self.get_setting("installed_at")
        if existing:
            return int(existing)
        with self.db.transaction() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = 'installed_at'").fetchone()
            if row:
                return int(row["value"])
            conn.execute("INSERT INTO settings(key, value) VALUES('installed_at', ?)", (str(now),))
        return now

    def installed_at(self) -> int:
        return int(self.get_setting("installed_at") or 0)

    def is_paused(self) -> bool:
        return self.get_setting("paused", "0") == "1"

    def set_paused(self, paused: bool) -> None:
        self.set_setting("paused", "1" if paused else "0")

    def log_event(self, kind: str, detail: str, now: int | None = None) -> None:
        self.db.execute(
            "INSERT INTO events_log(ts, kind, detail) VALUES(?, ?, ?)",
            (now or now_ts(), kind, self._sanitize(detail, 500)),
        )

    # ------------------------------------------------------------------
    # daily counters and last LLM error (used by /status and /diag)
    # ------------------------------------------------------------------
    def bump_daily_counter(self, name: str, now: int | None = None, tz_name: str = "Asia/Tehran") -> int:
        """Increment a per-local-day counter and return the new value."""
        now = now or now_ts()
        day = format_local(now, tz_name, "%Y-%m-%d")
        day_key = f"counter:{name}:day"
        count_key = f"counter:{name}:count"
        with self.db.transaction() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (day_key,)).fetchone()
            current_day = str(row["value"]) if row else ""
            if current_day == day:
                row2 = conn.execute("SELECT value FROM settings WHERE key = ?", (count_key,)).fetchone()
                count = int(row2["value"]) + 1 if row2 else 1
            else:
                count = 1
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (day_key, day),
            )
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (count_key, str(count)),
            )
        return count

    def get_daily_counter(self, name: str, now: int | None = None, tz_name: str = "Asia/Tehran") -> int:
        now = now or now_ts()
        day = format_local(now, tz_name, "%Y-%m-%d")
        current_day = self.get_setting(f"counter:{name}:day", "")
        if current_day != day:
            return 0
        raw = self.get_setting(f"counter:{name}:count", "0") or "0"
        try:
            return int(raw)
        except ValueError:
            return 0

    def record_llm_error(self, label: str, detail: str, now: int | None = None) -> None:
        now = now or now_ts()
        self.set_setting("last_llm_error_at", str(now))
        self.set_setting("last_llm_error", self._sanitize(f"{label}: {detail}", 300))

    # ------------------------------------------------------------------
    # sources health
    # ------------------------------------------------------------------
    def sync_sources(self, sources: Iterable[SourceConfig], now: int | None = None) -> None:
        """Mirror config metadata into DB without deleting history or health.

        Sources removed from config.yaml stay as rows with ``in_config=0`` and
        ``enabled=0`` so old ``item_sources`` and health history stay intact.
        No-op reads never bump ``updated_at`` and do not open a write transaction
        when nothing changed.
        """
        source_list = list(sources)
        desired: dict[str, tuple[SourceConfig, str, str]] = {}
        for s in source_list:
            options_json = json.dumps(dict(s.options or {}), ensure_ascii=False, sort_keys=True)
            topics_json = json.dumps(list(s.topics or ()), ensure_ascii=False)
            desired[s.id] = (s, options_json, topics_json)
        existing_rows = self.db.query_all("SELECT * FROM sources")
        existing: dict[str, dict[str, Any]] = {str(r["id"]): dict(r) for r in existing_rows}

        def _same(row: dict[str, Any], s: SourceConfig, options_json: str, topics_json: str) -> bool:
            return (
                int(row.get("in_config", 1) or 0) == 1
                and row.get("removed_at") is None
                and str(row.get("name") or "") == s.name
                and str(row.get("url") or "") == s.url
                and float(row.get("weight") or 0.0) == float(s.weight)
                and str(row.get("category") or "") == s.category
                and str(row.get("language") or "") == s.language
                and int(row.get("enabled") or 0) == int(s.effectively_enabled())
                and str(row.get("source_type") or "media") == s.source_type
                and int(row.get("editorial_priority") or 0) == int(s.editorial_priority)
                and str(row.get("topics") or "") == topics_json
                and str(row.get("platform") or "") == s.platform
                and str(row.get("fetch_method") or "rss") == s.fetch_method
                and int(row.get("interval_minutes") or 0) == int(s.interval_minutes)
                and float(row.get("timeout_seconds") or 0.0) == float(s.timeout_seconds)
                and str(row.get("options_json") or "{}") == options_json
                and str(row.get("notes") or "") == s.notes
            )

        changed = False
        for sid, (s, options_json, topics_json) in desired.items():
            row = existing.get(sid)
            if row is None or not _same(row, s, options_json, topics_json):
                changed = True
                break
        if not changed:
            for sid, row in existing.items():
                if sid not in desired and int(row.get("in_config", 1) or 0) == 1:
                    changed = True
                    break
        if not changed:
            return

        now = now or now_ts()
        seen_ids: list[str] = []
        with self.db.transaction() as conn:
            for s in source_list:
                seen_ids.append(s.id)
                options_json = desired[s.id][1]
                topics_json = desired[s.id][2]
                conn.execute(
                    """
                    INSERT INTO sources(
                        id, name, url, weight, category, language, enabled, updated_at,
                        source_type, editorial_priority, topics, platform, fetch_method,
                        interval_minutes, timeout_seconds, options_json, notes, in_config, removed_at
                    )
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, NULL)
                    ON CONFLICT(id) DO UPDATE SET
                        name=excluded.name, url=excluded.url, weight=excluded.weight,
                        category=excluded.category, language=excluded.language,
                        enabled=excluded.enabled, updated_at=excluded.updated_at,
                        source_type=excluded.source_type,
                        editorial_priority=excluded.editorial_priority,
                        topics=excluded.topics, platform=excluded.platform,
                        fetch_method=excluded.fetch_method,
                        interval_minutes=excluded.interval_minutes,
                        timeout_seconds=excluded.timeout_seconds,
                        options_json=excluded.options_json, notes=excluded.notes,
                        in_config=1, removed_at=NULL
                    WHERE
                        sources.name IS NOT excluded.name OR
                        sources.url IS NOT excluded.url OR
                        sources.weight IS NOT excluded.weight OR
                        sources.category IS NOT excluded.category OR
                        sources.language IS NOT excluded.language OR
                        sources.enabled IS NOT excluded.enabled OR
                        sources.source_type IS NOT excluded.source_type OR
                        sources.editorial_priority IS NOT excluded.editorial_priority OR
                        sources.topics IS NOT excluded.topics OR
                        sources.platform IS NOT excluded.platform OR
                        sources.fetch_method IS NOT excluded.fetch_method OR
                        sources.interval_minutes IS NOT excluded.interval_minutes OR
                        sources.timeout_seconds IS NOT excluded.timeout_seconds OR
                        sources.options_json IS NOT excluded.options_json OR
                        sources.notes IS NOT excluded.notes OR
                        sources.in_config IS NOT 1 OR
                        sources.removed_at IS NOT NULL
                    """,
                    (
                        s.id, s.name, s.url, s.weight, s.category, s.language,
                        int(s.effectively_enabled()), now, s.source_type, s.editorial_priority,
                        topics_json, s.platform, s.fetch_method, s.interval_minutes,
                        s.timeout_seconds, options_json, s.notes,
                    ),
                )
            if seen_ids:
                placeholders = ",".join("?" for _ in seen_ids)
                conn.execute(
                    f"UPDATE sources SET enabled=0, in_config=0, "
                    f"removed_at=COALESCE(removed_at, ?), updated_at=? "
                    f"WHERE in_config=1 AND id NOT IN ({placeholders})",
                    (now, now, *seen_ids),
                )
            else:
                conn.execute(
                    "UPDATE sources SET enabled=0, in_config=0, "
                    "removed_at=COALESCE(removed_at, ?), updated_at=? WHERE in_config=1",
                    (now, now),
                )

    def record_source_success(self, source_id: str, entry_count: int, now: int | None = None) -> None:
        now = now or now_ts()
        self.db.execute(
            """
            UPDATE sources SET last_ok_at=?, last_entry_count=?, last_item_at=?,
                   consecutive_failures=0, last_error=NULL, last_error_at=NULL, updated_at=?
            WHERE id=?
            """,
            (now, entry_count, now, now, source_id),
        )

    def record_source_failure(self, source_id: str, error: str, now: int | None = None) -> None:
        now = now or now_ts()
        self.db.execute(
            """
            UPDATE sources SET last_error_at=?, last_error=?,
                   consecutive_failures=consecutive_failures + 1, updated_at=?
            WHERE id=?
            """,
            (now, self._sanitize(error, 300), now, source_id),
        )

    def source_health(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.query_all("SELECT * FROM sources ORDER BY id")]

    # ------------------------------------------------------------------
    # seen / cooldown
    # ------------------------------------------------------------------
    def record_seen(
        self,
        keys: Sequence[str],
        *,
        item_id: int | None,
        reason: str,
        expires_at: int | None,
        now: int | None = None,
    ) -> None:
        now = now or now_ts()
        with self.db.transaction() as conn:
            for key in keys:
                conn.execute(
                    "INSERT INTO seen(key, item_id, reason, expires_at, created_at) VALUES(?, ?, ?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET item_id=excluded.item_id, reason=excluded.reason, "
                    "expires_at=excluded.expires_at, created_at=excluded.created_at",
                    (key, item_id, reason, expires_at, now),
                )

    def is_seen(self, keys: Sequence[str], now: int | None = None) -> bool:
        now = now or now_ts()
        if not keys:
            return False
        placeholders = ",".join("?" for _ in keys)
        row = self.db.query_one(
            f"SELECT 1 FROM seen WHERE key IN ({placeholders}) AND (expires_at IS NULL OR expires_at > ?) LIMIT 1",
            (*keys, now),
        )
        return row is not None

    def cleanup_seen(self, now: int | None = None) -> int:
        now = now or now_ts()
        cur = self.db.execute("DELETE FROM seen WHERE expires_at IS NOT NULL AND expires_at <= ?", (now,))
        return cur.rowcount or 0

    def cleanup_old_items(self, now: int | None = None, retention_days: float = 30.0) -> int:
        """Delete rejected/stale items whose news date is older than retention_days."""
        now = now or now_ts()
        cutoff = int(now - float(retention_days) * 86400)
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT id FROM items WHERE status IN ('rejected', 'stale') AND published_at < ?",
                (cutoff,),
            ).fetchall()
            ids = [int(r["id"]) for r in rows]
            if not ids:
                return 0
            placeholders = ",".join("?" for _ in ids)
            conn.execute(f"DELETE FROM publish_log WHERE item_id IN ({placeholders})", ids)
            conn.execute(f"DELETE FROM seen WHERE item_id IN ({placeholders})", ids)
            conn.execute(f"DELETE FROM items WHERE id IN ({placeholders})", ids)
            return len(ids)

    def reset_for_test(self, item_id: int, now: int | None = None) -> bool:
        """Re-arm a rejected/failed/rewritten item so /test can run it again."""
        now = now or now_ts()
        cur = self.db.execute(
            "UPDATE items SET status=?, score=NULL, urgent=0, stale=0, reject_reason=NULL, "
            "review_chat_id=NULL, review_message_id=NULL, review_sent_at=NULL, review_sending_at=NULL, "
            "review_next_attempt_at=NULL, review_attempts=0, editing_version=NULL, "
            "auto_review_version=NULL, auto_review_verdict=NULL, auto_review_reason=NULL, "
            "auto_review_attempts=0, auto_review_next_at=NULL, auto_review_at=NULL, "
            "approved_at=NULL, channel_published_at=NULL, channel_message_id=NULL, attempts=0, "
            "next_attempt_at=NULL, last_error=NULL, updated_at=? WHERE id=? AND status IN ('rejected', 'failed', 'rewritten', 'pending_review')",
            (Status.FRESH.value, now, item_id),
        )
        if cur.rowcount:
            # A stale publish_log would block nothing for review, but drop it for a clean retest.
            self.db.execute("DELETE FROM publish_log WHERE item_id = ?", (item_id,))
            return True
        return False

    def cooldown_until(self, now: int | None = None, days: float = 7.0) -> int:
        return int((now or now_ts()) + days * 86400)

    # ------------------------------------------------------------------
    # items: creation / lookup
    # ------------------------------------------------------------------
    def insert_item(self, draft: ItemDraft, now: int | None = None) -> int | None:
        now = now or now_ts()
        try:
            cur = self.db.execute(
                """
                INSERT INTO items(
                    source_id, source_name, source_weight, source_type, source_priority,
                    url, canonical_url, title, title_norm,
                    summary, language, category, image_url, published_at, fetched_at,
                    created_at, updated_at, status, unverified
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft.source_id, draft.source_name, draft.source_weight,
                    draft.source_type, draft.source_priority, draft.url, draft.canonical_url,
                    draft.title, draft.title_norm, draft.summary, draft.language, draft.category,
                    draft.image_url, draft.published_at, draft.fetched_at, now, now, Status.FRESH.value,
                    int(draft.unverified),
                ),
            )
            return int(cur.lastrowid)
        except Exception as exc:  # sqlite3.IntegrityError (duplicate canonical_url)
            if "UNIQUE" in str(exc).upper():
                return None
            raise

    def get_item(self, item_id: int) -> dict[str, Any] | None:
        row = self.db.query_one("SELECT * FROM items WHERE id = ?", (item_id,))
        return dict(row) if row else None

    def get_item_by_url(self, canonical_url: str) -> dict[str, Any] | None:
        row = self.db.query_one("SELECT * FROM items WHERE canonical_url = ?", (canonical_url,))
        return dict(row) if row else None

    def recent_items(self, since_ts: int) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT * FROM items WHERE fetched_at >= ? OR status IN "
            "('pending_review','editing','approved','publishing','rewritten') ORDER BY id DESC",
            (since_ts,),
        )
        return [dict(r) for r in rows]

    def add_item_source(
        self, item_id: int, *, source_id: str, source_name: str, url: str, title: str,
        weight: float, now: int | None = None, source_type: str = "media",
        source_priority: int = 2,
    ) -> bool:
        now = now or now_ts()
        cur = self.db.execute(
            "INSERT OR IGNORE INTO item_sources("
            "item_id, source_id, source_name, url, title, weight, added_at, source_type, source_priority"
            ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (item_id, source_id, source_name, url, title, weight, now, source_type, source_priority),
        )
        return bool(cur.rowcount)

    def item_sources(self, item_id: int) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.query_all(
            "SELECT * FROM item_sources WHERE item_id = ? "
            "ORDER BY source_priority DESC, weight DESC, added_at ASC, source_id ASC",
            (item_id,),
        )]

    def refresh_unverified(self, item_id: int, unverified_below: float) -> bool:
        """Verified if the primary source or any secondary source is trusted."""
        row = self.db.query_one(
            "SELECT source_weight, source_type FROM items WHERE id = ?", (item_id,)
        )
        if not row:
            return False
        trusted = not is_unverified_source(
            str(row["source_type"] or "media"), float(row["source_weight"] or 0), unverified_below
        )
        if not trusted:
            sources = self.db.query_all(
                "SELECT weight, source_type FROM item_sources WHERE item_id = ?", (item_id,)
            )
            trusted = any(
                not is_unverified_source(
                    str(s["source_type"] or "media"), float(s["weight"] or 0), unverified_below
                )
                for s in sources
            )
        unverified = not trusted
        self.db.execute("UPDATE items SET unverified = ?, updated_at = ? WHERE id = ?",
                        (int(unverified), now_ts(), item_id))
        return unverified

    def upgrade_primary_source(
        self,
        item_id: int,
        *,
        source_id: str,
        source_name: str,
        source_type: str,
        source_priority: int,
        weight: float,
        url: str,
        title: str,
        title_norm: str,
        summary: str,
        canonical_url: str,
        published_at: int,
        image_url: str | None,
        unverified_below: float,
        now: int | None = None,
    ) -> bool:
        """Promote a higher-authority report to primary before review.

        The previous primary source is preserved in ``item_sources``. Items that
        already entered rewriting/review are never overwritten here.
        """
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False
            if str(row["status"]) not in (Status.FRESH.value, Status.SCORED.value, Status.STALE.value):
                return False
            old_auth = source_authority(
                str(row["source_type"] or "media"), int(row["source_priority"] or 2),
                float(row["source_weight"] or 0),
            )
            new_auth = source_authority(source_type, int(source_priority), float(weight))
            if new_auth <= old_auth:
                return False
            if str(row["source_id"]) != source_id:
                conn.execute(
                    "INSERT OR IGNORE INTO item_sources("
                    "item_id, source_id, source_name, url, title, weight, added_at, source_type, source_priority"
                    ") VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        item_id, row["source_id"], row["source_name"], row["url"], row["title"],
                        row["source_weight"], now, row["source_type"] or "media",
                        int(row["source_priority"] or 2),
                    ),
                )
            verified_primary = not is_unverified_source(
                source_type, float(weight), unverified_below
            )
            secondary = conn.execute(
                "SELECT weight, source_type FROM item_sources WHERE item_id = ?", (item_id,)
            ).fetchall()
            verified_secondary = any(
                not is_unverified_source(
                    str(s["source_type"] or "media"), float(s["weight"] or 0), unverified_below
                )
                for s in secondary
            )
            unverified = 0 if (verified_primary or verified_secondary) else 1
            conn.execute(
                """
                UPDATE items SET source_id=?, source_name=?, source_weight=?,
                    source_type=?, source_priority=?, url=?, canonical_url=?, title=?,
                    title_norm=?, summary=?, published_at=?, image_url=?, unverified=?,
                    updated_at=? WHERE id=?
                """,
                (
                    source_id, source_name, weight, source_type, int(source_priority),
                    url, canonical_url, title, title_norm, summary, int(published_at),
                    image_url, unverified, now, item_id,
                ),
            )
            return True

    # ------------------------------------------------------------------
    # state machine
    # ------------------------------------------------------------------
    def transition(
        self,
        item_id: int,
        to_status: str,
        *,
        expected_statuses: Sequence[str] | None = None,
        expected_version: int | None = None,
        extra_fields: dict[str, Any] | None = None,
        now: int | None = None,
    ) -> bool:
        """Atomic compare-and-set status transition. Returns True on success."""
        now = now or now_ts()
        to_status = str(to_status)
        if to_status not in ALLOWED_TRANSITIONS:
            raise InvalidTransition(f"unknown status: {to_status}")
        with self.db.transaction() as conn:
            row = conn.execute("SELECT id, status, version FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False
            current = str(row["status"])
            # A compare-and-set mismatch is a normal "lost race" (False), not an error.
            if expected_statuses is not None and current not in set(expected_statuses):
                return False
            if current != to_status and to_status not in ALLOWED_TRANSITIONS.get(current, set()):
                raise InvalidTransition(f"{current} -> {to_status} is not allowed")
            if expected_version is not None and int(row["version"]) != int(expected_version):
                return False
            fields = {"status": to_status, "updated_at": now}
            if extra_fields:
                fields.update(extra_fields)
            cols = ", ".join(f"{k} = ?" for k in fields)
            cur = conn.execute(f"UPDATE items SET {cols} WHERE id = ?", (*fields.values(), item_id))
            return bool(cur.rowcount)

    def update_fields(self, item_id: int, fields: dict[str, Any], now: int | None = None) -> None:
        if not fields:
            return
        fields = dict(fields)
        if "last_error" in fields and fields["last_error"] is not None:
            fields["last_error"] = self._sanitize(fields["last_error"], 500)
        fields["updated_at"] = now or now_ts()
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.db.execute(f"UPDATE items SET {cols} WHERE id = ?", (*fields.values(), item_id))

    def counts_by_status(self) -> dict[str, int]:
        rows = self.db.query_all("SELECT status, COUNT(*) AS n FROM items GROUP BY status")
        return {str(r["status"]): int(r["n"]) for r in rows}

    def rejected_reason_counts(self) -> dict[str, int]:
        rows = self.db.query_all(
            "SELECT COALESCE(reject_reason, 'unknown') AS reason, COUNT(*) AS n FROM items "
            "WHERE status = 'rejected' GROUP BY COALESCE(reject_reason, 'unknown') ORDER BY n DESC, reason ASC"
        )
        return {str(r["reason"]): int(r["n"]) for r in rows}

    def latest_item_error(self) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT id, last_error, updated_at FROM items WHERE last_error IS NOT NULL AND last_error != '' "
            "ORDER BY updated_at DESC LIMIT 1"
        )
        return dict(row) if row else None

    def queue_count(self) -> int:
        placeholders = ",".join("?" for _ in QUEUE_STATUSES)
        row = self.db.query_one(
            f"SELECT COUNT(*) AS n FROM items WHERE status IN ({placeholders})", QUEUE_STATUSES
        )
        return int(row["n"]) if row else 0

    def queue_breakdown(self) -> dict[str, int]:
        """Non-overlapping queue counts; values sum to ``queue_count()``."""
        counts = self.counts_by_status()
        return {
            "processing": sum(counts.get(s, 0) for s in QUEUE_PROCESSING_STATUSES),
            "review": sum(counts.get(s, 0) for s in QUEUE_REVIEW_STATUSES),
            "publishing": sum(counts.get(s, 0) for s in QUEUE_PUBLISHING_STATUSES),
            "stale": sum(counts.get(s, 0) for s in QUEUE_STALE_STATUSES),
        }

    def count_for_status(self, statuses: Sequence[str]) -> int:
        placeholders = ",".join("?" for _ in statuses)
        row = self.db.query_one(f"SELECT COUNT(*) AS n FROM items WHERE status IN ({placeholders})", tuple(statuses))
        return int(row["n"]) if row else 0

    # ------------------------------------------------------------------
    # pipeline helpers
    # ------------------------------------------------------------------
    def mark_stale_items(self, now: int | None = None, stale_after_hours: float = 12.0) -> int:
        """Mark unprocessed items older than threshold as stale (low priority)."""
        now = now or now_ts()
        cutoff = now - int(stale_after_hours * 3600)
        cur = self.db.execute(
            """
            UPDATE items SET status = ?, stale = 1, updated_at = ?
            WHERE status IN ('fresh', 'scored') AND published_at < ?
            """,
            (Status.STALE.value, now, cutoff),
        )
        # Items already scored keep their score and stay candidates with low priority.
        return cur.rowcount or 0

    def get_unscored(self, limit: int, now: int | None = None) -> list[dict[str, Any]]:
        now = now or now_ts()
        aged_cutoff = now - QUEUE_AGING_SECONDS
        rows = self.db.query_all(
            """
            SELECT * FROM items
            WHERE status IN ('fresh', 'stale') AND score IS NULL
              AND (next_attempt_at IS NULL OR next_attempt_at <= ?)
            ORDER BY
                CASE WHEN updated_at <= ? THEN 0 ELSE 1 END ASC,
                CASE WHEN updated_at <= ? THEN updated_at END ASC,
                stale ASC, published_at DESC, id ASC
            LIMIT ?
            """,
            (now, aged_cutoff, aged_cutoff, limit),
        )
        return [dict(r) for r in rows]

    def reject_auto(
        self, item_id: int, reason: str, *, seen_expires_at: int | None, now: int | None = None
    ) -> bool:
        """Reject an item from the pipeline (low score, duplicate not merged, ...)."""
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False
            cur = conn.execute(
                "UPDATE items SET status = ?, reject_reason = ?, updated_at = ? "
                "WHERE id = ? AND status NOT IN ('published', 'publishing')",
                (Status.REJECTED.value, reason, now, item_id),
            )
            if cur.rowcount and seen_expires_at:
                for key in seen_keys(str(row["canonical_url"]), str(row["title_norm"])):
                    conn.execute(
                        "INSERT INTO seen(key, item_id, reason, expires_at, created_at) VALUES(?, ?, ?, ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET item_id=excluded.item_id, reason=excluded.reason, "
                        "expires_at=excluded.expires_at, created_at=excluded.created_at",
                        (key, item_id, reason, seen_expires_at, now),
                    )
            return bool(cur.rowcount)

    def set_score(
        self, item_id: int, score: float, urgent: bool, *, min_score: float,
        cooldown_days: float = 7.0, now: int | None = None,
    ) -> str | None:
        """Store score; auto-reject low scores. Returns new status or None if missing."""
        now = now or now_ts()
        score = max(1.0, min(10.0, float(score)))
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return None
            if row["status"] not in (Status.FRESH.value, Status.STALE.value, Status.SCORED.value):
                return str(row["status"])
            if score < min_score and not urgent:
                expires = int(now + cooldown_days * 86400)
                conn.execute(
                    "UPDATE items SET score=?, urgent=?, status=?, reject_reason='low_score', "
                    "next_attempt_at=NULL, updated_at=? WHERE id=?",
                    (score, 0, Status.REJECTED.value, now, item_id),
                )
                for key in seen_keys(str(row["canonical_url"]), str(row["title_norm"])):
                    conn.execute(
                        "INSERT INTO seen(key, item_id, reason, expires_at, created_at) VALUES(?, ?, 'low_score', ?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET item_id=excluded.item_id, reason=excluded.reason, "
                        "expires_at=excluded.expires_at, created_at=excluded.created_at",
                        (key, item_id, expires, now),
                    )
                return Status.REJECTED.value
            new_status = Status.STALE.value if row["status"] == Status.STALE.value else Status.SCORED.value
            conn.execute(
                "UPDATE items SET score=?, urgent=?, status=?, next_attempt_at=NULL, updated_at=? WHERE id=?",
                (score, int(urgent), new_status, now, item_id),
            )
            return new_status

    def get_rewrite_candidates(
        self, limit: int = 20, now: int | None = None
    ) -> list[dict[str, Any]]:
        now = now or now_ts()
        aged_cutoff = now - QUEUE_AGING_SECONDS
        rows = self.db.query_all(
            """
            SELECT * FROM items
            WHERE status IN ('scored', 'stale') AND score IS NOT NULL
              AND (next_attempt_at IS NULL OR next_attempt_at <= ?)
            ORDER BY urgent DESC,
                     CASE WHEN updated_at <= ? THEN 0 ELSE 1 END ASC,
                     CASE WHEN updated_at <= ? THEN updated_at END ASC,
                     stale ASC, score DESC,
                     source_priority DESC, source_weight DESC, published_at DESC, id ASC
            LIMIT ?
            """,
            (now, aged_cutoff, aged_cutoff, limit),
        )
        return [dict(r) for r in rows]

    def count_published_today(self, start_ts: int, end_ts: int) -> int:
        row = self.db.query_one(
            "SELECT COUNT(*) AS n FROM items WHERE status = 'published' "
            "AND channel_published_at >= ? AND channel_published_at < ?",
            (start_ts, end_ts),
        )
        return int(row["n"]) if row else 0

    def save_rewrite(
        self,
        item_id: int,
        title_fa: str,
        body_fa: str,
        *,
        origin: str = "rewrite",
        new_version: bool = False,
        expected_version: int | None = None,
        expected_statuses: Sequence[str] = (
            Status.SCORED.value, Status.STALE.value, Status.REWRITTEN.value,
            Status.PENDING_REVIEW.value, Status.EDITING.value,
        ),
        target_status: str = Status.PENDING_REVIEW.value,
        now: int | None = None,
    ) -> int | None:
        """Store rewritten text atomically. Returns the new version or None on conflict."""
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return None
            if str(row["status"]) not in set(expected_statuses):
                return None
            current_version = int(row["version"])
            if expected_version is not None and current_version != int(expected_version):
                return None
            version = current_version + 1 if new_version else current_version
            conn.execute(
                "UPDATE items SET title_fa=?, body_fa=?, version=?, status=?, editing_version=NULL, "
                "auto_review_version=NULL, auto_review_verdict=NULL, auto_review_reason=NULL, "
                "auto_review_attempts=0, auto_review_next_at=NULL, auto_review_at=NULL, "
                "updated_at=?, next_attempt_at=NULL, last_error=NULL WHERE id=?",
                (title_fa, body_fa, version, target_status, now, item_id),
            )
            # Record the version; replace if the same version is being regenerated in place.
            conn.execute(
                "INSERT INTO item_versions(item_id, version, title_fa, body_fa, origin, created_at) "
                "VALUES(?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(item_id, version) DO UPDATE SET title_fa=excluded.title_fa, "
                "body_fa=excluded.body_fa, origin=excluded.origin, created_at=excluded.created_at",
                (item_id, version, title_fa, body_fa, origin, now),
            )
            return version

    def apply_admin_edit(
        self, item_id: int, expected_version: int, new_body: str, *, new_title: str | None = None,
        now: int | None = None,
    ) -> tuple[bool, int | None, str]:
        """Admin edit with optimistic locking. Returns (ok, new_version, reason)."""
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False, None, "not_found"
            if int(row["version"]) != int(expected_version):
                return False, None, "version_conflict"
            if row["status"] not in (Status.EDITING.value, Status.PENDING_REVIEW.value):
                return False, None, "bad_status"
            new_version = int(row["version"]) + 1
            title = new_title if new_title is not None else (row["title_fa"] or row["title"])
            conn.execute(
                "UPDATE items SET title_fa=?, body_fa=?, version=?, status=?, editing_version=NULL, "
                "auto_review_version=NULL, auto_review_verdict=NULL, auto_review_reason=NULL, "
                "auto_review_attempts=0, auto_review_next_at=NULL, auto_review_at=NULL, "
                "updated_at=?, last_error=NULL WHERE id=?",
                (title, new_body, new_version, Status.PENDING_REVIEW.value, now, item_id),
            )
            conn.execute(
                "INSERT INTO item_versions(item_id, version, title_fa, body_fa, origin, created_at) "
                "VALUES(?, ?, ?, ?, 'admin_edit', ?)",
                (item_id, new_version, title, new_body, now),
            )
            return True, new_version, "ok"

    def apply_auto_edit(
        self,
        item_id: int,
        expected_version: int,
        new_title: str,
        new_body: str,
        *,
        now: int | None = None,
    ) -> int | None:
        """Apply a reviewer's minor edit with optimistic locking; returns new version."""
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return None
            if int(row["version"]) != int(expected_version):
                return None
            if row["status"] != Status.PENDING_REVIEW.value:
                return None
            new_version = int(row["version"]) + 1
            conn.execute(
                "UPDATE items SET title_fa=?, body_fa=?, version=?, editing_version=NULL, "
                "auto_review_version=NULL, auto_review_verdict=NULL, auto_review_reason=NULL, "
                "auto_review_attempts=0, auto_review_next_at=NULL, auto_review_at=NULL, "
                "updated_at=?, last_error=NULL WHERE id=?",
                (new_title, new_body, new_version, now, item_id),
            )
            conn.execute(
                "INSERT INTO item_versions(item_id, version, title_fa, body_fa, origin, created_at) "
                "VALUES(?, ?, ?, ?, 'auto_edit', ?)",
                (item_id, new_version, new_title, new_body, now),
            )
            return new_version

    def start_editing(
        self, item_id: int, version: int, chat_id: int, now: int | None = None
    ) -> tuple[bool, str, list[int]]:
        """Put an item in editing mode for this admin chat.

        Returns (ok, reason, released_item_ids) where released items were being edited
        in the same chat and went back to pending_review.
        """
        now = now or now_ts()
        released: list[int] = []
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False, "not_found", []
            if int(row["version"]) != int(version):
                return False, "version_conflict", []
            if row["status"] != Status.PENDING_REVIEW.value:
                return False, "bad_status", []
            others = conn.execute(
                "SELECT id FROM items WHERE status = 'editing' AND review_chat_id = ? AND id != ?",
                (chat_id, item_id),
            ).fetchall()
            for other in others:
                conn.execute(
                    "UPDATE items SET status=?, editing_version=NULL, updated_at=? WHERE id=? AND status='editing'",
                    (Status.PENDING_REVIEW.value, now, int(other["id"])),
                )
                released.append(int(other["id"]))
            conn.execute(
                "UPDATE items SET status=?, editing_version=?, review_chat_id=?, updated_at=? WHERE id=?",
                (Status.EDITING.value, int(version), chat_id, now, item_id),
            )
        return True, "ok", released

    def get_editing_item(self, chat_id: int) -> dict[str, Any] | None:
        row = self.db.query_one(
            "SELECT * FROM items WHERE status = 'editing' AND review_chat_id = ? ORDER BY updated_at DESC LIMIT 1",
            (chat_id,),
        )
        return dict(row) if row else None

    def cancel_editing(self, item_id: int, now: int | None = None) -> None:
        self.db.execute(
            "UPDATE items SET status=?, editing_version=NULL, updated_at=? WHERE id=? AND status='editing'",
            (Status.PENDING_REVIEW.value, now or now_ts(), item_id),
        )

    def mark_review_sent(
        self, item_id: int, chat_id: int, message_id: int, now: int | None = None
    ) -> bool:
        """Store the delivered card id once; never overwrite an existing card id."""
        now = now or now_ts()
        cur = self.db.execute(
            "UPDATE items SET review_chat_id=?, review_message_id=?, "
            "review_sent_at=COALESCE(review_sent_at, ?), review_sending_at=NULL, "
            "review_next_attempt_at=NULL, review_attempts=0, updated_at=? "
            "WHERE id=? AND review_message_id IS NULL",
            (chat_id, message_id, now, now, item_id),
        )
        return bool(cur.rowcount)

    def claim_review_send(
        self, item_id: int, now: int | None = None, *,
        claim_ttl: int = REVIEW_CLAIM_TTL_SECONDS,
    ) -> bool:
        """Atomically claim a pending review card send (prevents concurrent duplicates)."""
        now = now or now_ts()
        cur = self.db.execute(
            "UPDATE items SET review_sending_at=?, updated_at=? WHERE id=? AND status='pending_review' "
            "AND title_fa IS NOT NULL AND review_message_id IS NULL "
            "AND (review_sending_at IS NULL OR review_sending_at < ?)",
            (now, now, item_id, now - int(claim_ttl)),
        )
        return bool(cur.rowcount)

    def release_review_claim(self, item_id: int, now: int | None = None) -> None:
        now = now or now_ts()
        self.db.execute(
            "UPDATE items SET review_sending_at=NULL, updated_at=? "
            "WHERE id=? AND review_message_id IS NULL",
            (now, item_id),
        )

    def mark_review_failed(
        self, item_id: int, *, now: int | None = None,
        base_seconds: float = 30.0, max_seconds: float = 600.0, min_delay: int = 0,
    ) -> tuple[int, int]:
        """Release the send claim and schedule an exponential-backoff retry.

        Returns (attempt_count, retry_delay_seconds).
        """
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT review_attempts FROM items WHERE id = ?", (item_id,)).fetchone()
            attempts = (int(row["review_attempts"]) if row else 0) + 1
            exponent = min(max(attempts - 1, 0), 10)
            delay = min(
                float(max_seconds),
                max(float(min_delay), float(base_seconds) * (2 ** exponent)),
            )
            delay_int = max(0, int(delay))
            conn.execute(
                "UPDATE items SET review_sending_at=NULL, review_attempts=?, "
                "review_next_attempt_at=?, updated_at=? WHERE id=?",
                (attempts, now + delay_int, now, item_id),
            )
        return attempts, delay_int

    def get_unsent_reviews(self, limit: int = 10, now: int | None = None) -> list[dict[str, Any]]:
        now = now or now_ts()
        rows = self.db.query_all(
            "SELECT * FROM items WHERE status = 'pending_review' AND title_fa IS NOT NULL "
            "AND review_message_id IS NULL "
            "AND (review_next_attempt_at IS NULL OR review_next_attempt_at <= ?) "
            "AND (review_sending_at IS NULL OR review_sending_at < ?) "
            "ORDER BY updated_at ASC LIMIT ?",
            (now, now - REVIEW_CLAIM_TTL_SECONDS, limit),
        )
        return [dict(r) for r in rows]

    def set_image(
        self, item_id: int, *, data: bytes | None, mime: str | None, source: str | None,
        ai: bool = False, prompt: str | None = None, now: int | None = None,
    ) -> None:
        self.db.execute(
            "UPDATE items SET image_bytes=?, image_mime=?, image_source=?, image_prompt=?, "
            "ai_image=?, updated_at=? WHERE id=?",
            (data, mime, source, prompt, int(ai), now or now_ts(), item_id),
        )

    def record_attempt_failure(
        self,
        item_id: int,
        error: str,
        *,
        max_attempts: int,
        now: int | None = None,
        base_seconds: float = 3.0,
        max_seconds: float = 3600.0,
    ) -> str | None:
        """Increment attempts, schedule exponential backoff, fail at max attempts."""
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT attempts, status FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return None
            attempts = int(row["attempts"]) + 1
            new_status = str(row["status"])
            if attempts >= max_attempts and new_status not in (
                Status.PUBLISHED.value, Status.PUBLISHING.value, Status.PENDING_REVIEW.value, Status.EDITING.value
            ):
                new_status = Status.FAILED.value
            next_attempt_at: int | None = None
            if new_status not in (
                Status.FAILED.value, Status.PUBLISHED.value, Status.PUBLISHING.value,
                Status.PENDING_REVIEW.value, Status.EDITING.value,
            ):
                exponent = min(max(attempts - 1, 0), 10)
                delay = min(
                    float(max_seconds),
                    max(1.0, float(base_seconds) * (2 ** exponent)),
                )
                next_attempt_at = now + max(1, int(delay))
            conn.execute(
                "UPDATE items SET attempts=?, last_error=?, status=?, next_attempt_at=?, updated_at=? WHERE id=?",
                (
                    attempts, self._sanitize(error, 500), new_status,
                    next_attempt_at, now, item_id,
                ),
            )
            return new_status

    # ------------------------------------------------------------------
    # review decisions
    # ------------------------------------------------------------------
    def list_auto_review_candidates(self, *, limit: int, now: int | None = None) -> list[dict[str, Any]]:
        """Pending review cards eligible for the periodic automatic reviewer.

        Only cards already delivered to the admin chat can be updated after
        publication/rejection. A held version is skipped until the admin changes
        it and creates a new version; transient reviewer errors retry with backoff.
        """
        now = now or now_ts()
        rows = self.db.query_all(
            "SELECT * FROM items WHERE status = 'pending_review' "
            "AND title_fa IS NOT NULL AND body_fa IS NOT NULL "
            "AND review_message_id IS NOT NULL AND review_chat_id IS NOT NULL "
            "AND (auto_review_version IS NULL OR auto_review_version != version "
            "OR (auto_review_verdict = 'error' "
            "AND (auto_review_next_at IS NULL OR auto_review_next_at <= ?))) "
            "ORDER BY id ASC LIMIT ?",
            (now, max(1, int(limit))),
        )
        return [dict(r) for r in rows]

    def auto_review_duplicate_candidates(
        self, exclude_id: int, *, published_limit: int = 100
    ) -> list[dict[str, Any]]:
        """Published and other open items used for duplicate comparison."""
        # Only *older* open cards are duplicate candidates so a newer queued
        # card can never cause the older card to be rejected (first-seen wins).
        rows = self.db.query_all(
            "SELECT id, status, title, title_fa, summary, canonical_url, "
            "published_at, channel_published_at FROM items "
            "WHERE id != ? AND ("
            "(status IN ('pending_review', 'editing', 'approved', 'publishing') AND id < ?) "
            "OR id IN (SELECT id FROM items WHERE status = 'published' "
            "ORDER BY COALESCE(channel_published_at, published_at) DESC, id DESC LIMIT ?)) "
            "ORDER BY CASE WHEN status = 'published' THEN 1 ELSE 0 END, id ASC",
            (int(exclude_id), int(exclude_id), max(1, int(published_limit))),
        )
        return [dict(r) for r in rows]

    def record_auto_review(
        self,
        item_id: int,
        version: int,
        verdict: str,
        reason: str = "",
        now: int | None = None,
        *,
        expected_statuses: Sequence[str] | None = None,
    ) -> bool:
        """Store the reviewer's outcome for the exact item version/status it inspected."""
        now = now or now_ts()
        sql = (
            "UPDATE items SET auto_review_version=?, auto_review_verdict=?, auto_review_reason=?, "
            "auto_review_attempts=0, auto_review_next_at=NULL, auto_review_at=?, updated_at=? "
            "WHERE id=? AND version=?"
        )
        params: list[Any] = [
            int(version), str(verdict), self._sanitize(reason, 500), now, now,
            int(item_id), int(version),
        ]
        if expected_statuses is not None:
            statuses = tuple(str(status) for status in expected_statuses)
            if statuses:
                sql += " AND status IN (" + ",".join("?" for _ in statuses) + ")"
                params.extend(statuses)
        cur = self.db.execute(sql, tuple(params))
        return bool(cur.rowcount)

    def record_auto_review_error(
        self,
        item_id: int,
        version: int,
        error: str,
        *,
        max_attempts: int = 3,
        base_seconds: float = 300.0,
        max_seconds: float = 1800.0,
        now: int | None = None,
    ) -> tuple[int, str]:
        """Retry transient reviewer errors with backoff, then hold for the admin.

        Returns (attempts, verdict) where verdict is 'error', 'held' or 'stale'.
        """
        now = now or now_ts()
        safe_error = self._sanitize(error, 400)
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT status, version, auto_review_version, auto_review_attempts "
                "FROM items WHERE id = ?",
                (int(item_id),),
            ).fetchone()
            if not row:
                return 0, "stale"
            if row["status"] != Status.PENDING_REVIEW.value or int(row["version"]) != int(version):
                return 0, "stale"
            prev_version = row["auto_review_version"]
            prev_attempts = (
                int(row["auto_review_attempts"] or 0)
                if prev_version is not None and int(prev_version) == int(version)
                else 0
            )
            attempts = prev_attempts + 1
            if attempts >= max(1, int(max_attempts)):
                verdict = "held"
                next_at = None
            else:
                verdict = "error"
                delay = min(
                    float(max_seconds),
                    float(base_seconds) * (2 ** max(0, attempts - 1)),
                )
                next_at = now + max(1, int(delay))
            conn.execute(
                "UPDATE items SET auto_review_version=?, auto_review_verdict=?, auto_review_reason=?, "
                "auto_review_attempts=?, auto_review_next_at=?, auto_review_at=?, updated_at=? "
                "WHERE id=? AND version=? AND status='pending_review'",
                (int(version), verdict, safe_error, attempts, next_at, now, now,
                 int(item_id), int(version)),
            )
            return attempts, verdict

    def approve(self, item_id: int, version: int, now: int | None = None) -> bool:
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT status, version FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row or int(row["version"]) != int(version):
                return False
            if row["status"] != Status.PENDING_REVIEW.value:
                return False
            conn.execute(
                "UPDATE items SET status=?, approved_at=?, editing_version=NULL, updated_at=? WHERE id=?",
                (Status.APPROVED.value, now, now, item_id),
            )
            return True

    def reject_item(
        self, item_id: int, version: int | None, reason: str, *, cooldown_until: int,
        now: int | None = None, expected_status: str | None = None,
    ) -> bool:
        """Admin rejection/cancellation. Adds URL+title to seen for the cooldown window."""
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False
            if version is not None and int(row["version"]) != int(version):
                return False
            if expected_status is not None and str(row["status"]) != expected_status:
                return False
            if row["status"] in (Status.PUBLISHED.value, Status.PUBLISHING.value, Status.REJECTED.value):
                return False
            conn.execute(
                "UPDATE items SET status=?, reject_reason=?, editing_version=NULL, updated_at=? WHERE id=?",
                (Status.REJECTED.value, reason, now, item_id),
            )
            for key in seen_keys(str(row["canonical_url"]), str(row["title_norm"])):
                conn.execute(
                    "INSERT INTO seen(key, item_id, reason, expires_at, created_at) VALUES(?, ?, ?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET item_id=excluded.item_id, reason=excluded.reason, "
                    "expires_at=excluded.expires_at, created_at=excluded.created_at",
                    (key, item_id, reason, cooldown_until, now),
                )
            return True

    def list_low_score_pending_reviews(self, below_score: float) -> list[dict[str, Any]]:
        """Pending-review items (non-urgent) whose stored score is below threshold."""
        rows = self.db.query_all(
            "SELECT * FROM items WHERE status = ? AND urgent = 0 "
            "AND score IS NOT NULL AND score < ? ORDER BY score ASC, id ASC",
            (Status.PENDING_REVIEW.value, float(below_score)),
        )
        return [dict(r) for r in rows]

    def reject_pending_low_score(
        self,
        item_id: int,
        version: int,
        *,
        below_score: float,
        reason: str = "low_score_cleanup",
        cooldown_until: int,
        now: int | None = None,
    ) -> bool:
        """Atomically reject a low-score pending card (never touches editing/published).

        Requires the exact version, pending_review status, non-urgent flag and a
        stored score below ``below_score`` so a concurrent approve/edit/rewrite
        can never be rejected by the cleanup tool.
        """
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False
            if str(row["status"]) != Status.PENDING_REVIEW.value:
                return False
            if int(row["version"]) != int(version):
                return False
            if int(row["urgent"] or 0):
                return False
            score = row["score"]
            if score is None or float(score) >= float(below_score):
                return False
            cur = conn.execute(
                "UPDATE items SET status = ?, reject_reason = ?, editing_version = NULL, updated_at = ? "
                "WHERE id = ? AND version = ? AND status = ? AND urgent = 0 "
                "AND score IS NOT NULL AND score < ?",
                (
                    Status.REJECTED.value, reason, now, item_id, int(version),
                    Status.PENDING_REVIEW.value, float(below_score),
                ),
            )
            if not cur.rowcount:
                return False
            for key in seen_keys(str(row["canonical_url"]), str(row["title_norm"])):
                conn.execute(
                    "INSERT INTO seen(key, item_id, reason, expires_at, created_at) VALUES(?, ?, ?, ?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET item_id=excluded.item_id, reason=excluded.reason, "
                    "expires_at=excluded.expires_at, created_at=excluded.created_at",
                    (key, item_id, reason, cooldown_until, now),
                )
            return True

    # ------------------------------------------------------------------
    # publish claims (idempotent publishing)
    # ------------------------------------------------------------------
    def get_publish_log(self, item_id: int) -> dict[str, Any] | None:
        row = self.db.query_one("SELECT * FROM publish_log WHERE item_id = ?", (item_id,))
        return dict(row) if row else None

    def claim_publish(
        self, item_id: int, version: int, channel_id: str, now: int | None = None,
        *, allow_retry: bool = True,
    ) -> tuple[bool, str]:
        """Atomically claim the single allowed publish for an item.

        Succeeds only when the item is approved (or failed with a confirmed
        non-delivery) and the publish_log has no claim or a confirmed failure.
        Returns (ok, reason).
        """
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False, "not_found"
            if int(row["version"]) != int(version):
                return False, "version_conflict"
            status = str(row["status"])
            log = conn.execute("SELECT * FROM publish_log WHERE item_id = ?", (item_id,)).fetchone()
            if log is not None:
                if log["state"] == "sent":
                    return False, "already_published"
                if log["state"] == "unknown":
                    return False, "unknown_previous_publish"
                if log["state"] == "claimed":
                    return False, "already_in_progress"
                if log["state"] == "failed_confirmed":
                    if not allow_retry:
                        return False, "previous_failed"
                    if status not in (Status.FAILED.value, Status.APPROVED.value):
                        return False, "bad_status"
                else:
                    return False, "bad_publish_state"
            else:
                if status == Status.PUBLISHED.value:
                    return False, "already_published"
                if status != Status.APPROVED.value:
                    return False, "bad_status"
            if log is None:
                conn.execute(
                    "INSERT INTO publish_log(item_id, version, state, channel_id, claimed_at) "
                    "VALUES(?, ?, 'claimed', ?, ?)",
                    (item_id, version, channel_id, now),
                )
            else:
                conn.execute(
                    "UPDATE publish_log SET version=?, state='claimed', channel_id=?, channel_message_id=NULL, "
                    "claimed_at=?, sent_at=NULL, error=NULL WHERE item_id=?",
                    (version, channel_id, now, item_id),
                )
            conn.execute(
                "UPDATE items SET status=?, last_error=NULL, updated_at=? WHERE id=?",
                (Status.PUBLISHING.value, now, item_id),
            )
            return True, "ok"

    def finish_publish(
        self, item_id: int, version: int, channel_message_id: int, now: int | None = None
    ) -> None:
        now = now or now_ts()
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE publish_log SET state='sent', channel_message_id=?, sent_at=?, error=NULL WHERE item_id=?",
                (channel_message_id, now, item_id),
            )
            conn.execute(
                "UPDATE items SET status=?, channel_published_at=?, channel_message_id=?, version=?, "
                "last_error=NULL, updated_at=? WHERE id=?",
                (Status.PUBLISHED.value, now, channel_message_id, version, now, item_id),
            )

    def fail_publish(
        self, item_id: int, version: int, error: str, *, ambiguous: bool, now: int | None = None
    ) -> str:
        """Record a publish failure. ``ambiguous`` means delivery may have happened."""
        now = now or now_ts()
        state = "unknown" if ambiguous else "failed_confirmed"
        safe_error = self._sanitize(error, 500)
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE publish_log SET state=?, error=?, sent_at=NULL WHERE item_id=?",
                (state, safe_error, item_id),
            )
            conn.execute(
                "UPDATE items SET status=?, version=?, last_error=?, updated_at=? WHERE id=?",
                (Status.FAILED.value, version, safe_error, now, item_id),
            )
        return state

    def recover_interrupted_publishes(self, now: int | None = None) -> int:
        """On startup: never auto-resend items that were mid-publish.

        A crash between Telegram accepting the post and our DB commit is
        ambiguous, so we mark it 'unknown' and require manual verification.
        """
        now = now or now_ts()
        with self.db.transaction() as conn:
            rows = conn.execute("SELECT id, version FROM items WHERE status = 'publishing'").fetchall()
            for r in rows:
                conn.execute(
                    "UPDATE publish_log SET state='unknown', error=COALESCE(error, ?) WHERE item_id=? AND state='claimed'",
                    ("interrupted during publish; check channel manually", int(r["id"])),
                )
                conn.execute(
                    "UPDATE items SET status=?, last_error=?, updated_at=? WHERE id=? AND status='publishing'",
                    (
                        Status.FAILED.value,
                        "انتشار وسط کار قطع شد؛ لطفاً کانال را دستی بررسی کنید",
                        now,
                        int(r["id"]),
                    ),
                )
            return len(rows)

    def get_items_by_status(self, status: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT * FROM items WHERE status = ? ORDER BY updated_at ASC LIMIT ?", (status, limit)
        )
        return [dict(r) for r in rows]

    def list_pending_reviews(self, limit: int = 4, offset: int = 0) -> list[dict[str, Any]]:
        """Pending-approval items (plus any item currently being edited), newest first."""
        rows = self.db.query_all(
            "SELECT * FROM items WHERE status IN ('pending_review', 'editing') "
            "ORDER BY CASE status WHEN 'editing' THEN 0 ELSE 1 END, updated_at DESC, id DESC "
            "LIMIT ? OFFSET ?",
            (limit, offset),
        )
        return [dict(r) for r in rows]

    def list_open_review_items(self) -> list[dict[str, Any]]:
        """All open review/editing items in stable id order (used by editorial backfills)."""
        rows = self.db.query_all(
            "SELECT * FROM items WHERE status IN ('pending_review', 'editing') ORDER BY id ASC"
        )
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # stats
    # ------------------------------------------------------------------
    def recent_published(self, limit: int = 5) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.query_all(
            "SELECT id, title_fa, channel_published_at AS published_at, channel_message_id FROM items "
            "WHERE status='published' ORDER BY channel_published_at DESC LIMIT ?", (limit,)
        )]

    def last_item_times(self) -> dict[str, int | None]:
        row = self.db.query_one(
            "SELECT MAX(fetched_at) AS last_fetch, MAX(channel_published_at) AS last_published FROM items"
        )
        return {
            "last_fetch": int(row["last_fetch"]) if row and row["last_fetch"] else None,
            "last_published": int(row["last_published"]) if row and row["last_published"] else None,
        }
