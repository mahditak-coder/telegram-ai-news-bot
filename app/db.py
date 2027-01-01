"""SQLite storage for telegram-ai-news-bot."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence
from urllib.parse import quote

SCHEMA_VERSION = 6

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 0.7,
    category TEXT,
    language TEXT,
    enabled INTEGER NOT NULL DEFAULT 1,
    last_ok_at INTEGER,
    last_error_at INTEGER,
    last_error TEXT,
    last_item_at INTEGER,
    last_entry_count INTEGER,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'media',
    editorial_priority INTEGER NOT NULL DEFAULT 2,
    topics TEXT NOT NULL DEFAULT '',
    platform TEXT NOT NULL DEFAULT '',
    fetch_method TEXT NOT NULL DEFAULT 'rss',
    interval_minutes INTEGER NOT NULL DEFAULT 0,
    timeout_seconds REAL NOT NULL DEFAULT 0,
    options_json TEXT NOT NULL DEFAULT '{}',
    notes TEXT NOT NULL DEFAULT '',
    in_config INTEGER NOT NULL DEFAULT 1,
    removed_at INTEGER
);

CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    source_weight REAL NOT NULL DEFAULT 0.7,
    source_type TEXT NOT NULL DEFAULT 'media',
    source_priority INTEGER NOT NULL DEFAULT 2,
    url TEXT NOT NULL,
    canonical_url TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    title_norm TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT 'en',
    category TEXT NOT NULL DEFAULT 'world',
    image_url TEXT,
    published_at INTEGER NOT NULL,
    fetched_at INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'fresh',
    score REAL,
    urgent INTEGER NOT NULL DEFAULT 0,
    stale INTEGER NOT NULL DEFAULT 0,
    unverified INTEGER NOT NULL DEFAULT 0,
    version INTEGER NOT NULL DEFAULT 1,
    title_fa TEXT,
    body_fa TEXT,
    image_bytes BLOB,
    image_mime TEXT,
    image_source TEXT,
    image_prompt TEXT,
    ai_image INTEGER NOT NULL DEFAULT 0,
    auto_review_version INTEGER,
    auto_review_verdict TEXT,
    auto_review_reason TEXT,
    auto_review_attempts INTEGER NOT NULL DEFAULT 0,
    auto_review_next_at INTEGER,
    auto_review_at INTEGER,
    reject_reason TEXT,
    review_chat_id INTEGER,
    review_message_id INTEGER,
    review_sent_at INTEGER,
    review_sending_at INTEGER,
    review_next_attempt_at INTEGER,
    review_attempts INTEGER NOT NULL DEFAULT 0,
    editing_version INTEGER,
    approved_at INTEGER,
    channel_published_at INTEGER,
    channel_message_id INTEGER,
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at INTEGER,
    last_error TEXT
);
CREATE INDEX IF NOT EXISTS idx_items_status ON items(status);
CREATE INDEX IF NOT EXISTS idx_items_published ON items(published_at);
CREATE INDEX IF NOT EXISTS idx_items_channel_published ON items(channel_published_at);
CREATE INDEX IF NOT EXISTS idx_items_title_norm ON items(title_norm);
CREATE INDEX IF NOT EXISTS idx_items_review_sent ON items(review_sent_at);

CREATE TABLE IF NOT EXISTS item_sources (
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    source_id TEXT NOT NULL,
    source_name TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT,
    weight REAL NOT NULL DEFAULT 0.7,
    added_at INTEGER NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'media',
    source_priority INTEGER NOT NULL DEFAULT 2,
    PRIMARY KEY (item_id, source_id, url)
);
CREATE INDEX IF NOT EXISTS idx_item_sources_item ON item_sources(item_id);

CREATE TABLE IF NOT EXISTS item_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    title_fa TEXT,
    body_fa TEXT,
    origin TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE (item_id, version)
);

CREATE TABLE IF NOT EXISTS seen (
    key TEXT PRIMARY KEY,
    item_id INTEGER,
    reason TEXT,
    expires_at INTEGER,
    created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_seen_expires ON seen(expires_at);

CREATE TABLE IF NOT EXISTS publish_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id INTEGER NOT NULL UNIQUE,
    version INTEGER NOT NULL,
    state TEXT NOT NULL,
    channel_id TEXT,
    channel_message_id INTEGER,
    claimed_at INTEGER NOT NULL,
    sent_at INTEGER,
    error TEXT
);

CREATE TABLE IF NOT EXISTS events_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts INTEGER NOT NULL,
    kind TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events_log(ts);
"""


def _column_names(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _add_column_if_missing(
    conn: sqlite3.Connection, table: str, column: str, definition: str
) -> None:
    if column not in _column_names(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _migrate_to_v2(conn: sqlite3.Connection) -> None:
    """Add review-delivery backoff/claim columns to existing databases."""
    _add_column_if_missing(conn, "items", "review_sending_at", "INTEGER")
    _add_column_if_missing(conn, "items", "review_next_attempt_at", "INTEGER")
    _add_column_if_missing(conn, "items", "review_attempts", "INTEGER NOT NULL DEFAULT 0")


def _migrate_to_v3(conn: sqlite3.Connection) -> None:
    """Additive source metadata + authority columns; never drops historical rows."""
    _add_column_if_missing(conn, "sources", "source_type", "TEXT NOT NULL DEFAULT 'media'")
    _add_column_if_missing(conn, "sources", "editorial_priority", "INTEGER NOT NULL DEFAULT 2")
    _add_column_if_missing(conn, "sources", "topics", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(conn, "sources", "platform", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(conn, "sources", "fetch_method", "TEXT NOT NULL DEFAULT 'rss'")
    _add_column_if_missing(conn, "sources", "interval_minutes", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "sources", "timeout_seconds", "REAL NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "sources", "options_json", "TEXT NOT NULL DEFAULT '{}'")
    _add_column_if_missing(conn, "sources", "notes", "TEXT NOT NULL DEFAULT ''")
    _add_column_if_missing(conn, "sources", "in_config", "INTEGER NOT NULL DEFAULT 1")
    _add_column_if_missing(conn, "sources", "removed_at", "INTEGER")
    _add_column_if_missing(conn, "items", "source_type", "TEXT NOT NULL DEFAULT 'media'")
    _add_column_if_missing(conn, "items", "source_priority", "INTEGER NOT NULL DEFAULT 2")
    _add_column_if_missing(conn, "item_sources", "source_type", "TEXT NOT NULL DEFAULT 'media'")
    _add_column_if_missing(conn, "item_sources", "source_priority", "INTEGER NOT NULL DEFAULT 2")


def _migrate_to_v4(conn: sqlite3.Connection) -> None:
    """Add persistent queue retry/backoff scheduling (additive only)."""
    _add_column_if_missing(conn, "items", "next_attempt_at", "INTEGER")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_items_next_attempt ON items(next_attempt_at)")


def _migrate_to_v5(conn: sqlite3.Connection) -> None:
    """Store the internal image-generation prompt for diagnostics (additive only)."""
    _add_column_if_missing(conn, "items", "image_prompt", "TEXT")


def _migrate_to_v6(conn: sqlite3.Connection) -> None:
    """Persist automatic editorial-review decisions per item version (additive only)."""
    _add_column_if_missing(conn, "items", "auto_review_version", "INTEGER")
    _add_column_if_missing(conn, "items", "auto_review_verdict", "TEXT")
    _add_column_if_missing(conn, "items", "auto_review_reason", "TEXT")
    _add_column_if_missing(conn, "items", "auto_review_attempts", "INTEGER NOT NULL DEFAULT 0")
    _add_column_if_missing(conn, "items", "auto_review_next_at", "INTEGER")
    _add_column_if_missing(conn, "items", "auto_review_at", "INTEGER")


MIGRATIONS = {
    2: _migrate_to_v2,
    3: _migrate_to_v3,
    4: _migrate_to_v4,
    5: _migrate_to_v5,
    6: _migrate_to_v6,
}


class Database:
    """Thread-safe SQLite wrapper using one connection and explicit transactions.

    WAL mode + busy_timeout allow safe concurrent access if a CLI command
    (e.g. ``doctor``) opens the database while the bot is running.
    """

    def __init__(self, path: str | Path, *, readonly: bool = False) -> None:
        self.path = str(path)
        self.readonly = bool(readonly)
        target = self.path
        use_uri = False
        if self.path != ":memory:":
            resolved = Path(self.path).expanduser().resolve()
            if self.readonly:
                # True read-only connection: never creates files, never changes
                # journal mode, never runs migrations or PRAGMAs that write.
                # For a WAL database with no live -wal/-shm sidecars, SQLite's
                # mode=ro would still create empty sidecar files on open/query;
                # using immutable=1 avoids any filesystem side effect because
                # there is no WAL content to read. When sidecars do exist (e.g.
                # the bot is running), use mode=ro so committed WAL data is read.
                target = f"file:{quote(str(resolved))}?mode=ro"
                if resolved.exists():
                    wal = resolved.with_name(resolved.name + "-wal")
                    shm = resolved.with_name(resolved.name + "-shm")
                    if not (wal.exists() and shm.exists()):
                        try:
                            with open(resolved, "rb") as fh:
                                header = fh.read(20)
                        except OSError:
                            header = b""
                        if len(header) >= 20 and header[18:20] == b"\x02\x02":
                            target += "&immutable=1"
                use_uri = True
            else:
                resolved.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            target, check_same_thread=False, timeout=10.0, uri=use_uri
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 10000")
        if self.readonly:
            self._conn.execute("PRAGMA query_only = ON")
        elif self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        self._in_tx = False
        if not self.readonly:
            self.migrate()

    # ------------------------------------------------------------------
    def migrate(self) -> None:
        """Create/upgrade the schema using PRAGMA user_version migrations."""
        if self.readonly:
            raise sqlite3.OperationalError("attempt to migrate a read-only database")
        with self._lock:
            # CREATE TABLE IF NOT EXISTS adds missing tables/indexes for fresh databases.
            self._conn.executescript(SCHEMA)
            # Serialize column migrations and version bump across processes (bot + doctor).
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
                for version in range(1, SCHEMA_VERSION + 1):
                    if version <= current:
                        continue
                    migration = MIGRATIONS.get(version)
                    if migration is not None:
                        migration(self._conn)
                if current < SCHEMA_VERSION:
                    self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run a write transaction atomically (BEGIN IMMEDIATE)."""
        if self.readonly:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        with self._lock:
            if self._in_tx:
                # Nested use joins the outer transaction.
                yield self._conn
                return
            self._in_tx = True
            try:
                self._conn.execute("BEGIN IMMEDIATE")
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            finally:
                self._in_tx = False

    def execute(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Cursor:
        if self.readonly:
            raise sqlite3.OperationalError("attempt to write a readonly database")
        with self._lock:
            cur = self._conn.execute(sql, params)
            if not self._in_tx:
                self._conn.commit()
            return cur

    def query_all(self, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def query_one(self, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def integrity_check(self) -> str:
        row = self.query_one("PRAGMA integrity_check")
        return str(row[0]) if row else "unknown"

    def close(self) -> None:
        with self._lock:
            self._conn.close()
