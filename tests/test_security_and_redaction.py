from __future__ import annotations

import hashlib
import sqlite3
import time

import httpcore
import httpx
import pytest

import app.sources as sources_mod
from app.config import SourceConfig
from app.db import Database
from app.redaction import REDACTED, redact_url, sanitize_text
from app.repository import Repository
from app.sources import (
    FeedError,
    URLSafetyError,
    _PinnedNetworkBackend,
    _fetch_bytes,
    _resolve_host_ips_cached,
    build_safe_client,
    build_safe_transport,
    validate_public_url,
    validate_public_url_static,
)
from conftest import insert_item, make_legacy_v2_db


BAD_STATIC_URLS = (
    "file:///etc/passwd",
    "ftp://example.test/feed",
    "gopher://example.test/feed",
    "javascript:alert(1)",
    "http://user:pass@public.test/feed",
    "http://user@public.test/feed",
    "http://localhost/feed",
    "https://foo.localhost/feed",
    "http://service.local/feed",
    "http://metadata/latest/meta-data",
    "http://127.0.0.1/feed",
    "http://10.0.0.5/feed",
    "http://172.16.0.5/feed",
    "http://192.168.1.5/feed",
    "http://169.254.169.254/latest/meta-data",
    "http://0.0.0.0/feed",
    "http://[::1]/feed",
    "http://[fc00::1]/feed",
    "http://[fe80::1]/feed",
    "http://[::ffff:127.0.0.1]/feed",
    "http://127.1/feed",
    "http://2130706433/feed",
    "http://0x7f000001/feed",
)


@pytest.mark.parametrize("url", BAD_STATIC_URLS)
def test_url_validation_rejects_unsafe_schemes_hosts_credentials_and_ips(url):
    with pytest.raises(URLSafetyError):
        validate_public_url_static(url)
    with pytest.raises(URLSafetyError):
        validate_public_url_static(url)


@pytest.mark.asyncio
async def test_validate_public_url_accepts_public_hosts_and_rejects_private_or_mixed_dns(monkeypatch):
    for url in (
        "https://public.test/feed",
        "https://93.184.216.34/feed",
        "https://[2606:4700:4700::1111]/feed",
    ):
        assert await validate_public_url(url) == url

    calls = {"n": 0}

    async def private_dns(host: str, port: int) -> list[str]:
        calls["n"] += 1
        return ["10.0.0.5"]

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", private_dns)
    with pytest.raises(URLSafetyError, match="non-public"):
        await validate_public_url("https://private-dns.test/feed")
    assert calls["n"] == 1

    async def mixed_dns(host: str, port: int) -> list[str]:
        return ["93.184.216.34", "192.168.0.10"]

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", mixed_dns)
    with pytest.raises(URLSafetyError, match="non-public"):
        await validate_public_url("https://mixed-dns.test/feed")

    async def broken_dns(host: str, port: int) -> list[str]:
        raise OSError("NXDOMAIN")

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", broken_dns)
    with pytest.raises(URLSafetyError, match="DNS lookup failed"):
        await validate_public_url("https://nxdomain.test/feed")

    async def empty_dns(host: str, port: int) -> list[str]:
        return []

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", empty_dns)
    with pytest.raises(URLSafetyError, match="DNS lookup failed"):
        await validate_public_url("https://empty-dns.test/feed")


class _FakeStream:
    pass


class _FakeBackend:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.sleeps: list[float] = []
        self.unix_calls: list[str] = []

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: object = None,
    ) -> _FakeStream:
        self.calls.append({
            "host": host, "port": port, "timeout": timeout,
            "local_address": local_address, "socket_options": socket_options,
        })
        return _FakeStream()

    async def connect_unix_socket(
        self, path: str, timeout: float | None = None, socket_options: object = None
    ) -> _FakeStream:
        self.unix_calls.append(path)
        return _FakeStream()

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)


@pytest.mark.asyncio
async def test_pinned_backend_connects_pinned_public_ip_and_blocks_literals(monkeypatch):
    backend = _PinnedNetworkBackend()
    fake = _FakeBackend()
    backend._backend = fake  # type: ignore[assignment]

    async def public_dns(host: str, port: int) -> list[str]:
        assert host == "pinned.test" and port == 443
        return ["93.184.216.34"]

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", public_dns)
    await backend.connect_tcp("pinned.test", 443, timeout=5.0, local_address=None)
    assert len(fake.calls) == 1
    assert fake.calls[0]["host"] == "93.184.216.34"
    assert fake.calls[0]["port"] == 443
    assert fake.calls[0]["timeout"] == 5.0

    # Public literal IPs do not need DNS and connect to themselves.
    fake.calls.clear()
    await backend.connect_tcp("93.184.216.34", 80, timeout=1.0)
    assert fake.calls[-1]["host"] == "93.184.216.34"
    assert fake.calls[-1]["port"] == 80
    await backend.connect_tcp("[2606:4700:4700::1111]", 443, timeout=1.0)
    assert fake.calls[-1]["host"] == "2606:4700:4700::1111"

    # Private / loopback / link-local / mapped IPv6 literals never reach the socket backend.
    before = len(fake.calls)
    for target in (
        "127.0.0.1", "10.0.0.5", "172.16.0.2", "192.168.1.9",
        "169.254.169.254", "0.0.0.0", "::1", "[::1]", "fe80::1",
        "fc00::1", "::ffff:10.0.0.1",
    ):
        with pytest.raises(URLSafetyError, match="non-public"):
            await backend.connect_tcp(target, 443, timeout=1.0)
    assert len(fake.calls) == before

    # A DNS answer containing any non-public address is rejected as a whole.
    async def mixed_dns(host: str, port: int) -> list[str]:
        return ["93.184.216.34", "10.0.0.5"]

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", mixed_dns)
    with pytest.raises(URLSafetyError, match="non-public"):
        await backend.connect_tcp("mixed.test", 443, timeout=1.0)
    assert len(fake.calls) == before

    async def broken_dns(host: str, port: int) -> list[str]:
        raise OSError("DNS down")

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", broken_dns)
    with pytest.raises(httpcore.ConnectError, match="DNS lookup failed"):
        await backend.connect_tcp("broken.test", 443, timeout=1.0)

    async def empty_dns(host: str, port: int) -> list[str]:
        return []

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", empty_dns)
    with pytest.raises(httpcore.ConnectError, match="DNS lookup failed"):
        await backend.connect_tcp("empty.test", 443, timeout=1.0)

    await backend.sleep(0.25)
    assert fake.sleeps == [0.25]
    with pytest.raises(httpcore.ConnectError, match="unix sockets are not allowed"):
        await backend.connect_unix_socket("/tmp/forbidden.sock")
    assert fake.unix_calls == []


@pytest.mark.asyncio
async def test_pinned_backend_closes_dns_rebinding_window_with_connect_time_resolution(monkeypatch):
    backend = _PinnedNetworkBackend()
    fake = _FakeBackend()
    backend._backend = fake  # type: ignore[assignment]
    calls = {"n": 0}

    async def rebinding_dns(host: str, port: int) -> list[str]:
        calls["n"] += 1
        assert host == "rebind.test"
        # Pre-flight validation resolves one public IP; the connect-time lookup
        # (potentially after a rebinding TTL change) returns a private address.
        return ["93.184.216.34"] if calls["n"] == 1 else ["10.0.0.5"]

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", rebinding_dns)
    await validate_public_url("https://rebind.test/feed")
    assert calls["n"] == 1
    with pytest.raises(URLSafetyError, match="non-public"):
        await backend.connect_tcp("rebind.test", 443, timeout=2.0)
    assert calls["n"] == 2
    assert fake.calls == []


@pytest.mark.asyncio
async def test_safe_transport_rejects_rebound_dns_at_connect_time(monkeypatch):
    calls: list[tuple[str, int]] = []

    async def rebinding_dns(host: str, port: int) -> list[str]:
        calls.append((host, port))
        return ["93.184.216.34"] if len(calls) == 1 else ["10.0.0.5"]

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", rebinding_dns)
    sources_mod._dns_cache.clear()
    client = build_safe_client(timeout=2.0)
    try:
        with pytest.raises(FeedError, match="blocked feed URL: blocked non-public host address"):
            await _fetch_bytes(
                client,
                "https://rebind-integration.test/feed",
                timeout=2.0,
                max_bytes=1000,
                headers={},
            )
    finally:
        await client.aclose()
        sources_mod._dns_cache.clear()
    # Pre-flight validation resolved public; pinned connect re-resolved and blocked private.
    assert calls == [("rebind-integration.test", 443), ("rebind-integration.test", 443)]


@pytest.mark.asyncio
async def test_build_safe_transport_and_client_install_pinned_backend():
    transport = build_safe_transport()
    try:
        pool = transport._pool
        assert isinstance(pool._network_backend, _PinnedNetworkBackend)
    finally:
        await transport.aclose()

    client = build_safe_client(timeout=1.0)
    try:
        inner = getattr(client, "_transport", None)
        assert isinstance(inner, httpx.AsyncHTTPTransport)
        assert isinstance(inner._pool._network_backend, _PinnedNetworkBackend)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_dns_cache_ttl_identity_invalidation_and_cap(monkeypatch):
    calls = {"a": 0, "b": 0}
    host = "cache-check.test"

    async def resolver_a(host_arg: str, port: int) -> list[str]:
        calls["a"] += 1
        return ["93.184.216.34"]

    monkeypatch.setattr(sources_mod, "_resolve_host_ips", resolver_a)
    sources_mod._dns_cache.pop((host, 443), None)
    try:
        assert await _resolve_host_ips_cached(host, 443) == ["93.184.216.34"]
        assert await _resolve_host_ips_cached(host, 443) == ["93.184.216.34"]
        assert calls["a"] == 1
        key = (host, 443)
        resolver, _expiry, addresses = sources_mod._dns_cache[key]
        sources_mod._dns_cache[key] = (resolver, 0.0, addresses)
        await _resolve_host_ips_cached(host, 443)
        assert calls["a"] == 2

        async def resolver_b(host_arg: str, port: int) -> list[str]:
            calls["b"] += 1
            return ["1.1.1.1"]

        monkeypatch.setattr(sources_mod, "_resolve_host_ips", resolver_b)
        assert await _resolve_host_ips_cached(host, 443) == ["1.1.1.1"]
        assert calls["b"] == 1

        # The cache is bounded and clears when it grows beyond 512 entries.
        sources_mod._dns_cache.clear()
        for i in range(513):
            sources_mod._dns_cache[("bulk.test", 10_000 + i)] = (
                resolver_b, time.monotonic() + 60.0, ["93.184.216.34"],
            )

        async def resolver_c(host_arg: str, port: int) -> list[str]:
            return ["93.184.216.34"]

        monkeypatch.setattr(sources_mod, "_resolve_host_ips", resolver_c)
        await _resolve_host_ips_cached("prune-check.test", 443)
        assert len(sources_mod._dns_cache) == 1
        assert ("prune-check.test", 443) in sources_mod._dns_cache
    finally:
        sources_mod._dns_cache.clear()


def test_redaction_strips_credentials_query_fragments_inline_tokens_and_known_secrets():
    secret = "123456:TEST-SECRET-TOKEN"
    api_key = "sk-test-secret-key-123456"
    redacted = redact_url("https://user:pass@[2606:4700:4700::1111]:8443/path?token=QUERYSECRET#frag")
    assert "user" not in redacted and "pass" not in redacted
    assert "QUERYSECRET" not in redacted and "frag" not in redacted
    assert "[2606:4700:4700::1111]:8443" in redacted
    assert redacted.count(REDACTED) >= 3

    text = sanitize_text(
        f"failed {secret} {api_key} url=https://api.test/feed?api_key=URLSECRET#frag "
        "inline token=INLINESECRET&other=kept",
        (secret, api_key),
    )
    assert secret not in text
    assert api_key not in text
    assert "URLSECRET" not in text
    assert "INLINESECRET" not in text
    assert "frag" not in text
    assert REDACTED in text


def test_repository_sanitizes_secrets_and_url_tokens_before_storing_errors(repo):
    secret = "123456:TEST-SECRET-TOKEN"
    api_key = "sk-test-secret-key-123456"
    r = Repository(repo.db, secrets=(secret, api_key))
    base = 1_800_000_000

    r.log_event("test", f"boom {secret} {api_key} https://ev.test/feed?token=EVENTLEAK", now=base)
    event = r.db.query_one("SELECT detail FROM events_log ORDER BY id DESC LIMIT 1")
    assert event is not None
    detail = event["detail"]
    assert secret not in detail and api_key not in detail and "EVENTLEAK" not in detail
    assert REDACTED in detail

    r.record_llm_error("scoring", f"failed {api_key} https://llm.test/v1?api_key=LLMLEAK", now=base)
    stored = r.get_setting("last_llm_error")
    assert stored is not None
    assert secret not in stored and api_key not in stored and "LLMLEAK" not in stored
    assert REDACTED in stored

    source = SourceConfig(
        id="leaky_source", name="Leaky Source", url="https://s1.test/feed",
        weight=0.8, enabled=True, fetch_method="rss",
    )
    r.sync_sources([source], now=base)
    r.record_source_failure("leaky_source", f"fetch failed {secret} https://s1.test/feed?token=SRCLEAK", now=base)
    src_row = r.db.query_one("SELECT last_error FROM sources WHERE id='leaky_source'")
    assert src_row is not None and src_row["last_error"]
    assert secret not in src_row["last_error"] and "SRCLEAK" not in src_row["last_error"]

    item_id = insert_item(
        r, url="https://example.com/err-1", title="Repository error redaction story one",
        published_at=base, fetched_at=base,
    )
    r.update_fields(item_id, {"last_error": f"error {api_key} https://item.test/?sig=ITEMLEAK"}, now=base)
    item = r.get_item(item_id)
    assert item is not None and item["last_error"]
    assert api_key not in item["last_error"] and "ITEMLEAK" not in item["last_error"]

    attempt_id = insert_item(
        r, url="https://example.com/err-2", title="Repository error redaction story two",
        published_at=base, fetched_at=base,
    )
    r.record_attempt_failure(
        attempt_id, f"attempt {secret} https://item.test/?token=ATTEMPTLEAK",
        max_attempts=4, now=base, base_seconds=3, max_seconds=10,
    )
    attempt_row = r.get_item(attempt_id)
    assert attempt_row is not None and attempt_row["last_error"]
    assert secret not in attempt_row["last_error"] and "ATTEMPTLEAK" not in attempt_row["last_error"]

    publish_id = insert_item(
        r, url="https://example.com/err-3", title="Repository error redaction story three",
        published_at=base, fetched_at=base,
    )
    r.db.execute(
        "INSERT INTO publish_log(item_id, version, state, claimed_at) VALUES(?, 1, 'claimed', ?)",
        (publish_id, base),
    )
    state = r.fail_publish(
        publish_id, 1, f"telegram failed {secret} https://tg.test/send?token=PUBLEAK",
        ambiguous=False, now=base,
    )
    assert state == "failed_confirmed"
    publish_row = r.db.query_one("SELECT error FROM publish_log WHERE item_id=?", (publish_id,))
    assert publish_row is not None and publish_row["error"]
    assert secret not in publish_row["error"] and "PUBLEAK" not in publish_row["error"]
    failed_item = r.get_item(publish_id)
    assert failed_item is not None and failed_item["last_error"]
    assert secret not in failed_item["last_error"] and "PUBLEAK" not in failed_item["last_error"]


def test_readonly_database_guards_and_no_filesystem_side_effects(tmp_path):
    path = tmp_path / "wal.sqlite3"
    db = Database(path)
    try:
        db.execute("INSERT INTO settings(key, value) VALUES('k', 'v')")
    finally:
        db.close()
    assert path.read_bytes()[18:20] == b"\x02\x02"  # WAL mode persisted in header
    before_files = sorted(p.name for p in tmp_path.iterdir())
    before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    before_mtime = path.stat().st_mtime_ns

    ro = Database(path, readonly=True)
    try:
        assert ro.query_one("SELECT value FROM settings WHERE key='k'")["value"] == "v"
        assert int(ro.query_one("PRAGMA user_version")[0]) == 5
        with pytest.raises(sqlite3.OperationalError, match="read-only"):
            ro.migrate()
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            ro.execute("INSERT INTO settings(key, value) VALUES('x', 'y')")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            with ro.transaction():
                pass
    finally:
        ro.close()

    # Opening/querying a closed WAL DB read-only must not create -wal/-shm or touch data.
    assert sorted(p.name for p in tmp_path.iterdir()) == before_files
    assert not (tmp_path / "wal.sqlite3-wal").exists()
    assert not (tmp_path / "wal.sqlite3-shm").exists()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before_hash
    assert path.stat().st_mtime_ns == before_mtime


def test_readonly_database_missing_file_is_not_created(tmp_path):
    missing = tmp_path / "missing" / "bot.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        Database(missing, readonly=True)
    assert not missing.exists()
    assert not missing.parent.exists()


def test_readonly_database_legacy_schema_is_not_migrated_and_stays_untouched(tmp_path):
    path = make_legacy_v2_db(
        tmp_path / "legacy.sqlite3",
        source_rows=[{"id": "legacy_source", "name": "Legacy Source"}],
        item_rows=[{"title": "Legacy row"}],
    )
    before_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    before_mtime = path.stat().st_mtime_ns
    before_files = sorted(p.name for p in tmp_path.iterdir())

    ro = Database(path, readonly=True)
    try:
        assert int(ro.query_one("PRAGMA user_version")[0]) == 2
        assert ro.query_one("SELECT title FROM items")["title"] == "Legacy row"
        assert ro.query_one("SELECT name FROM sources WHERE id='legacy_source'")["name"] == "Legacy Source"
        cols = {str(r[1]) for r in ro.query_all("PRAGMA table_info(items)")}
        assert "next_attempt_at" not in cols
        assert "image_prompt" not in cols
        with pytest.raises(sqlite3.OperationalError, match="read-only"):
            ro.migrate()
    finally:
        ro.close()

    assert sorted(p.name for p in tmp_path.iterdir()) == before_files
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before_hash
    assert path.stat().st_mtime_ns == before_mtime


def test_readonly_database_with_live_wal_sidecars_reads_committed_wal_rows(tmp_path):
    path = tmp_path / "live.sqlite3"
    writer = Database(path)
    try:
        writer.execute("INSERT INTO settings(key, value) VALUES('live', 'yes')")
        wal = tmp_path / "live.sqlite3-wal"
        shm = tmp_path / "live.sqlite3-shm"
        assert wal.exists() and shm.exists()
        ro = Database(path, readonly=True)
        try:
            row = ro.query_one("SELECT value FROM settings WHERE key='live'")
            assert row is not None and row["value"] == "yes"
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                ro.execute("DELETE FROM settings")
        finally:
            ro.close()
    finally:
        writer.close()
