"""Repository: all SQL and state-machine rules for news items."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Sequence

from .config import SourceConfig
from .db import Database
from .timeutil import format_local, now_ts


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

# Statuses that still need work / are visible in the queue.
QUEUE_STATUSES = (
    Status.FRESH.value, Status.SCORED.value, Status.REWRITTEN.value,
    Status.PENDING_REVIEW.value, Status.EDITING.value, Status.APPROVED.value,
    Status.PUBLISHING.value, Status.STALE.value,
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


class Repository:
    def __init__(self, db: Database) -> None:
        self.db = db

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
            (now or now_ts(), kind, detail[:500]),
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
        self.set_setting("last_llm_error", f"{label}: {detail}"[:300])

    # ------------------------------------------------------------------
    # sources health
    # ------------------------------------------------------------------
    def sync_sources(self, sources: Iterable[SourceConfig], now: int | None = None) -> None:
        now = now or now_ts()
        with self.db.transaction() as conn:
            for s in sources:
                conn.execute(
                    """
                    INSERT INTO sources(id, name, url, weight, category, language, enabled, updated_at)
                    VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        name=excluded.name, url=excluded.url, weight=excluded.weight,
                        category=excluded.category, language=excluded.language,
                        enabled=excluded.enabled, updated_at=excluded.updated_at
                    """,
                    (s.id, s.name, s.url, s.weight, s.category, s.language, int(s.enabled), now),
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
            (now, error[:300], now, source_id),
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
            "review_chat_id=NULL, review_message_id=NULL, review_sent_at=NULL, editing_version=NULL, "
            "approved_at=NULL, channel_published_at=NULL, channel_message_id=NULL, attempts=0, "
            "last_error=NULL, updated_at=? WHERE id=? AND status IN ('rejected', 'failed', 'rewritten', 'pending_review')",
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
                    source_id, source_name, source_weight, url, canonical_url, title, title_norm,
                    summary, language, category, image_url, published_at, fetched_at,
                    created_at, updated_at, status, unverified
                ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft.source_id, draft.source_name, draft.source_weight, draft.url, draft.canonical_url,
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
        weight: float, now: int | None = None,
    ) -> bool:
        now = now or now_ts()
        cur = self.db.execute(
            "INSERT OR IGNORE INTO item_sources(item_id, source_id, source_name, url, title, weight, added_at) "
            "VALUES(?, ?, ?, ?, ?, ?, ?)",
            (item_id, source_id, source_name, url, title, weight, now),
        )
        return bool(cur.rowcount)

    def item_sources(self, item_id: int) -> list[dict[str, Any]]:
        return [dict(r) for r in self.db.query_all(
            "SELECT * FROM item_sources WHERE item_id = ? ORDER BY weight DESC, added_at ASC, source_id ASC",
            (item_id,),
        )]

    def refresh_unverified(self, item_id: int, unverified_below: float) -> bool:
        """An item is verified if its main source or any secondary source is trusted."""
        row = self.db.query_one(
            "SELECT i.source_weight, "
            "  (SELECT MAX(weight) FROM item_sources s WHERE s.item_id = i.id) AS max_secondary "
            "FROM items i WHERE i.id = ?",
            (item_id,),
        )
        if not row:
            return False
        best = max(float(row["source_weight"] or 0), float(row["max_secondary"] or 0))
        unverified = best < unverified_below
        self.db.execute("UPDATE items SET unverified = ?, updated_at = ? WHERE id = ?",
                        (int(unverified), now_ts(), item_id))
        return unverified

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

    def get_unscored(self, limit: int) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT * FROM items WHERE status IN ('fresh', 'stale') AND score IS NULL "
            "ORDER BY stale ASC, published_at DESC LIMIT ?",
            (limit,),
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
                    "UPDATE items SET score=?, urgent=?, status=?, reject_reason='low_score', updated_at=? WHERE id=?",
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
                "UPDATE items SET score=?, urgent=?, status=?, updated_at=? WHERE id=?",
                (score, int(urgent), new_status, now, item_id),
            )
            return new_status

    def get_rewrite_candidates(self, limit: int = 20) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            """
            SELECT * FROM items
            WHERE status IN ('scored', 'stale') AND score IS NOT NULL
            ORDER BY urgent DESC, stale ASC, score DESC, published_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        return [dict(r) for r in rows]

    def count_today_in_review_or_published(self, start_ts: int, end_ts: int) -> int:
        """Non-urgent items that entered review today and were not rejected."""
        row = self.db.query_one(
            """
            SELECT COUNT(*) AS n FROM items
            WHERE review_sent_at IS NOT NULL AND review_sent_at >= ? AND review_sent_at < ?
              AND urgent = 0 AND status != 'rejected'
            """,
            (start_ts, end_ts),
        )
        return int(row["n"]) if row else 0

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
                "updated_at=?, last_error=NULL WHERE id=?",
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
                "updated_at=?, last_error=NULL WHERE id=?",
                (title, new_body, new_version, Status.PENDING_REVIEW.value, now, item_id),
            )
            conn.execute(
                "INSERT INTO item_versions(item_id, version, title_fa, body_fa, origin, created_at) "
                "VALUES(?, ?, ?, ?, 'admin_edit', ?)",
                (item_id, new_version, title, new_body, now),
            )
            return True, new_version, "ok"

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
    ) -> None:
        now = now or now_ts()
        self.db.execute(
            "UPDATE items SET review_chat_id=?, review_message_id=?, "
            "review_sent_at=COALESCE(review_sent_at, ?), updated_at=? WHERE id=?",
            (chat_id, message_id, now, now, item_id),
        )

    def get_unsent_reviews(self, limit: int = 10) -> list[dict[str, Any]]:
        rows = self.db.query_all(
            "SELECT * FROM items WHERE status = 'pending_review' AND title_fa IS NOT NULL "
            "AND review_message_id IS NULL ORDER BY updated_at ASC LIMIT ?",
            (limit,),
        )
        return [dict(r) for r in rows]

    def set_image(
        self, item_id: int, *, data: bytes | None, mime: str | None, source: str | None,
        ai: bool = False, now: int | None = None,
    ) -> None:
        self.db.execute(
            "UPDATE items SET image_bytes=?, image_mime=?, image_source=?, ai_image=?, updated_at=? WHERE id=?",
            (data, mime, source, int(ai), now or now_ts(), item_id),
        )

    def record_attempt_failure(
        self, item_id: int, error: str, *, max_attempts: int, now: int | None = None
    ) -> str | None:
        """Increment attempts; mark failed once the limit is hit. Returns new status."""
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
            conn.execute(
                "UPDATE items SET attempts=?, last_error=?, status=?, updated_at=? WHERE id=?",
                (attempts, error[:500], new_status, now, item_id),
            )
            return new_status

    # ------------------------------------------------------------------
    # review decisions
    # ------------------------------------------------------------------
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
        now: int | None = None,
    ) -> bool:
        """Admin rejection/cancellation. Adds URL+title to seen for the cooldown window."""
        now = now or now_ts()
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return False
            if version is not None and int(row["version"]) != int(version):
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
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE publish_log SET state=?, error=?, sent_at=NULL WHERE item_id=?",
                (state, error[:500], item_id),
            )
            conn.execute(
                "UPDATE items SET status=?, version=?, last_error=?, updated_at=? WHERE id=?",
                (Status.FAILED.value, version, error[:500], now, item_id),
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
