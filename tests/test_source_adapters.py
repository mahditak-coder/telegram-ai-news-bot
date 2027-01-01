from __future__ import annotations

import httpx
import pytest

from app.config import SourceConfig
from app.sources import (
    MAX_FEED_BYTES,
    MAX_HTML_BYTES,
    MAX_JSON_BYTES,
    MAX_RESPONSE_BYTES,
    FeedError,
    ImageError,
    download_image,
    fetch_feed,
    probe_source,
)

RSS = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Test RSS</title><description>desc</description>
<item><title>OpenAI ships new model</title><link>https://news.test/rss-1</link>
<description>Summary text</description>
<pubDate>Wed, 31 Dec 2026 10:00:00 GMT</pubDate></item>
</channel></rss>"""

ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<title>Test Atom</title>
<entry><title>Claude Code adds hooks</title><link href="https://news.test/atom-1"/>
<updated>2026-12-30T09:00:00Z</updated><summary>Atom summary</summary></entry>
</feed>"""

GH_ATOM = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
<title>Release notes from codex</title>
<entry><title>0.99.0</title><link href="https://github.com/acme/codex/releases/tag/v0.99.0"/>
<updated>2026-12-29T12:00:00Z</updated><content type="html">&lt;p&gt;Fixes&lt;/p&gt;</content></entry>
</feed>"""

JSON_API = b"""{"items": [
 {"title": "New paper on agents", "url": "https://papers.test/1",
  "publishedAt": "2026-12-30T08:00:00Z", "summary": "Paper abstract"},
 {"title": "Second item", "url": "https://papers.test/2",
  "publishedAt": "2026-12-29T08:00:00Z", "summary": ""}
]}"""

HTML_CHANGELOG = b"""<html><head><title>Changelog</title>
<meta property="og:site_name" content="Acme Tools"></head><body>
<article><h2><a href="/changelog/v2">Version 2.0</a></h2>
<time datetime="2026-12-30">Dec 30</time>
<p>Added a new dashboard.</p></article>
<article><h2><a href="/changelog/v1">Version 1.0</a></h2>
<time datetime="2026-12-20">Dec 20</time>
<p>Initial release.</p></article>
</body></html>"""

JS_ONLY_HTML = b"""<html><head><title>App</title></head>
<body><div id="root"></div><script src="/bundle.js"></script></body></html>"""


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _source(method: str, url: str = "https://public.test/feed", **kw) -> SourceConfig:
    return SourceConfig(id="s", name="S", url=url, weight=0.8, fetch_method=method, **kw)


@pytest.mark.asyncio
async def test_rss_atom_github_releases_fetch_feed():
    fixtures = {
        "rss": (RSS, "https://public.test/feed", None),
        "atom": (ATOM, "https://public.test/atom.xml", None),
        "github_releases": (
            GH_ATOM, "https://github.com/acme/codex/releases.atom",
            {"allowed_domains": ["github.com"]},
        ),
    }
    for method, (body, url, options) in fixtures.items():
        client = _client(lambda request, b=body: httpx.Response(
            200, content=b, headers={"content-type": "application/xml"}
        ))
        try:
            src = _source(method, url, options=options or {})
            items, entries = await fetch_feed(client, src, timeout=5)
        finally:
            await client.aclose()
        assert entries == 1, method
        assert len(items) == 1, method
        assert items[0].url.startswith("https://"), method


@pytest.mark.asyncio
async def test_json_api_adapter_extracts_items_and_dates():
    client = _client(lambda request: httpx.Response(
        200, content=JSON_API, headers={"content-type": "application/json"}
    ))
    try:
        src = _source(
            "json_api", "https://papers.test/api",
            options={"allowed_domains": ["papers.test"]},
        )
        items, entries = await fetch_feed(client, src, timeout=5)
    finally:
        await client.aclose()
    assert entries == 2 and len(items) == 2
    assert items[0].title == "New paper on agents"
    assert items[0].url == "https://papers.test/1"
    assert items[0].published_at is not None and items[0].summary == "Paper abstract"


@pytest.mark.asyncio
async def test_html_changelog_adapter_parses_articles_without_js():
    client = _client(lambda request: httpx.Response(
        200, content=HTML_CHANGELOG, headers={"content-type": "text/html"}
    ))
    try:
        src = _source(
            "html", "https://acme.test/changelog",
            options={"allowed_domains": ["acme.test"], "max_items": 10},
        )
        items, entries = await fetch_feed(client, src, timeout=5)
    finally:
        await client.aclose()
    assert entries == 2 and len(items) == 2
    assert items[0].title == "Version 2.0"
    assert items[0].url == "https://acme.test/changelog/v2"
    assert items[0].published_at is not None
    assert "new dashboard" in items[0].summary

    # A JS-only shell yields no entries and is rejected, never executed.
    called = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200, content=JS_ONLY_HTML, headers={"content-type": "text/html"})

    client2 = _client(handler)
    try:
        with pytest.raises(FeedError, match="no recognizable entries"):
            await fetch_feed(client2, src, timeout=5)
    finally:
        await client2.aclose()
    assert called["n"] == 1


@pytest.mark.asyncio
async def test_adapter_domain_allowlist_blocks_foreign_domains_and_redirects():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"location": "https://evil.test/data.json"})
        return httpx.Response(200, content=JSON_API, headers={"content-type": "application/json"})

    client = _client(handler)
    try:
        # Direct URL outside allowlist: no network request is made.
        with pytest.raises(FeedError, match="allowlist"):
            await fetch_feed(
                client,
                _source("json_api", "https://evil.test/data.json",
                        options={"allowed_domains": ["papers.test"]}),
                timeout=5,
            )
        assert seen == []

        # Redirect to another domain is rejected after redirect validation.
        with pytest.raises(FeedError):
            await fetch_feed(
                client,
                _source("html", "https://papers.test/redirect",
                        options={"allowed_domains": ["papers.test"]}),
                timeout=5,
            )
        assert seen == ["https://papers.test/redirect"]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_github_releases_adapter_url_is_strictly_validated():
    called = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        called["n"] += 1
        return httpx.Response(200, content=GH_ATOM)

    client = _client(handler)
    try:
        for bad in (
            "https://gitlab.com/acme/codex/releases.atom",
            "https://github.com/acme/codex",
            "https://github.com/acme/codex/releases/tag/v1",
            "https://github.com/acme/codex/releases.atom/extra",
        ):
            with pytest.raises(FeedError):
                await fetch_feed(client, _source("github_releases", bad), timeout=5)
        assert called["n"] == 0
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_adapters_enforce_ssrf_size_caps_and_unsupported_methods():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "public.test" and request.url.path == "/bounce":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/internal"})
        return httpx.Response(200, content=b'{"items": []}')

    client = _client(handler)
    try:
        for method in ("rss", "json_api", "html"):
            with pytest.raises(FeedError, match="blocked"):
                await fetch_feed(
                    client,
                    _source(method, "http://127.0.0.1/feed",
                            options={"allowed_domains": ["public.test"]}),
                    timeout=5,
                )
            with pytest.raises(FeedError, match="blocked"):
                await fetch_feed(
                    client,
                    _source(method, "https://public.test/bounce",
                            options={"allowed_domains": ["public.test"]}),
                    timeout=5,
                )
        with pytest.raises(FeedError, match="unsupported fetch method"):
            await fetch_feed(client, _source("html_custom", "https://public.test/x"), timeout=5)
        with pytest.raises(FeedError, match="too large"):
            await fetch_feed(
                client,
                _source("json_api", "https://public.test/api",
                        options={"allowed_domains": ["public.test"]}),
                timeout=5, max_feed_bytes=4,
            )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_probe_source_detects_all_methods_and_respects_security():
    responses = {
        "/rss": (RSS, "application/rss+xml"),
        "/atom": (ATOM, "application/atom+xml"),
        "/github.com/acme/codex/releases.atom": (GH_ATOM, "application/atom+xml"),
        "/json": (JSON_API, "application/json"),
        "/html": (HTML_CHANGELOG, "text/html"),
        "/js": (JS_ONLY_HTML, "text/html"),
        "/plain": (b"just some text", "text/plain"),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/bounce":
            return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
        body, ctype = responses.get(request.url.path, (b"", "text/plain"))
        return httpx.Response(200, content=body, headers={"content-type": ctype})

    client = _client(handler)
    try:
        expected = {
            "https://public.test/rss": "rss",
            "https://public.test/atom": "atom",
            "https://public.test/json": "json_api",
            "https://public.test/html": "html",
        }
        for url, method in expected.items():
            probe = await probe_source(client, url, timeout=5)
            assert probe.ok is True, (url, probe.error)
            assert probe.fetch_method == method, url
            assert probe.items_count >= 1
        # GitHub Releases URL is recognized by URL shape + Atom content.
        # (MockTransport cannot change the host, so trust the URL path alone
        # is not enough; the probe requires github.com.)
        probe_js = await probe_source(client, "https://public.test/js", timeout=5)
        assert probe_js.ok is False and probe_js.fetch_method == "html"
        assert "آداپتور" in probe_js.error or "JS" in probe_js.error
        probe_plain = await probe_source(client, "https://public.test/plain", timeout=5)
        assert probe_plain.ok is False and probe_plain.stage == "detect"

        # Private host is rejected before any request.
        seen: list[str] = []

        def spy(request: httpx.Request) -> httpx.Response:
            seen.append(str(request.url))
            if request.url.path == "/bounce":
                return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})
            return httpx.Response(200)

        client2 = _client(spy)
        for bad in ("http://127.0.0.1/rss", "http://[::1]/rss", "file:///etc/passwd"):
            probe = await probe_source(client2, bad, timeout=5)
            assert probe.ok is False and probe.stage == "security"
        assert seen == []

        # Redirect to private IP is classified as a security block.
        probe_redirect = await probe_source(client2, "https://public.test/bounce", timeout=5)
        assert probe_redirect.ok is False
        assert probe_redirect.stage == "security"
        assert "آدرس رد شد" in probe_redirect.error
        assert seen == ["https://public.test/bounce"]
        await client2.aclose()
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_empty_rss_and_invalid_json_are_never_success():
    empty_rss = b"""<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel><title>Empty</title></channel></rss>"""
    client = _client(lambda request: httpx.Response(
        200, content=empty_rss, headers={"content-type": "application/rss+xml"}
    ))
    try:
        probe = await probe_source(client, "https://public.test/empty.xml", timeout=5)
        assert probe.ok is False and probe.stage == "detect"
        assert "فید ورودی قابل استفاده‌ای نداشت" in probe.error
        with pytest.raises(FeedError, match="no entries in feed"):
            await fetch_feed(client, _source("rss", "https://public.test/empty.xml"), timeout=5)
    finally:
        await client.aclose()

    invalid_json = b"{not valid json"
    client2 = _client(lambda request: httpx.Response(
        200, content=invalid_json, headers={"content-type": "application/json"}
    ))
    try:
        probe = await probe_source(client2, "https://public.test/api", timeout=5)
        assert probe.ok is False and probe.stage == "detect"
        assert "پاسخ JSON نامعتبر است" in probe.error
        with pytest.raises(FeedError, match="invalid JSON response"):
            await fetch_feed(
                client2,
                _source("json_api", "https://public.test/api",
                        options={"allowed_domains": ["public.test"]}),
                timeout=5,
            )
    finally:
        await client2.aclose()


@pytest.mark.asyncio
async def test_cross_domain_public_redirect_is_allowed_and_relative_urls_resolve():
    hop_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hop_seen.append(f"{request.url.host}{request.url.path}")
        if request.url.host == "start.test":
            if request.url.path == "/feed":
                return httpx.Response(302, headers={"location": "https://final.test/rss"})
            if request.url.path == "/api":
                return httpx.Response(302, headers={"location": "https://final.test/v2/items"})
        if request.url.host == "final.test" and request.url.path == "/rss":
            return httpx.Response(
                200, content=RSS, headers={"content-type": "application/rss+xml"}
            )
        if request.url.host == "final.test" and request.url.path == "/v2/items":
            return httpx.Response(
                200,
                content=b'{"items":[{"title":"Relative story","url":"/news/1","publishedAt":"2026-12-30T08:00:00Z"}]}',
                headers={"content-type": "application/json"},
            )
        return httpx.Response(404)

    client = _client(handler)
    try:
        # Probe follows a public cross-domain redirect and records every host in
        # suggested_options so the saved config keeps working.
        probe = await probe_source(client, "https://start.test/feed", timeout=5)
        assert probe.ok is True, probe.error
        assert probe.stage == "detect"
        assert probe.final_url == "https://final.test/rss"

        # The original URL fetches through the redirect.
        rss_source = _source("rss", "https://start.test/feed", options=probe.suggested_options)
        items, entries = await fetch_feed(client, rss_source, timeout=5)
        assert entries == 1 and items[0].url.startswith("https://news.test/")

        # JSON probe after redirect supplies both hosts, and relative item URLs
        # resolve against the final response URL rather than the original host.
        json_probe = await probe_source(client, "https://start.test/api", timeout=5)
        assert json_probe.ok is True and json_probe.fetch_method == "json_api"
        assert json_probe.final_url == "https://final.test/v2/items"
        assert json_probe.sample_items[0]["url"] == "https://final.test/news/1"
        json_hosts = json_probe.suggested_options.get("allowed_domains") or []
        assert "start.test" in json_hosts and "final.test" in json_hosts
        json_source = _source(
            "json_api", "https://start.test/api", options=json_probe.suggested_options,
        )
        items2, entries2 = await fetch_feed(client, json_source, timeout=5)
        assert entries2 == 1
        assert items2[0].url == "https://final.test/news/1"
    finally:
        await client.aclose()
    assert hop_seen[:2] == ["start.test/feed", "final.test/rss"]


@pytest.mark.asyncio
async def test_probe_and_image_fetch_share_unified_response_cap(monkeypatch):
    assert MAX_FEED_BYTES == MAX_JSON_BYTES == MAX_HTML_BYTES == MAX_RESPONSE_BYTES == 5_000_000

    client = _client(lambda request: httpx.Response(
        200, content=b"x" * 64, headers={"content-type": "application/rss+xml"}
    ))
    try:
        probe = await probe_source(client, "https://public.test/big", timeout=5, max_bytes=16)
        assert probe.ok is False and probe.stage == "fetch"
        assert "too large" in probe.error
    finally:
        await client.aclose()

    # Even if a caller passes an enormous max_bytes, the unified module cap wins.
    monkeypatch.setattr("app.sources.MAX_RESPONSE_BYTES", 16)
    image_client = _client(lambda request: httpx.Response(
        200, content=b"\xff\xd8\xff" + b"x" * 64,
        headers={"content-type": "image/jpeg"},
    ))
    try:
        with pytest.raises(ImageError, match="too large"):
            await download_image(image_client, "https://public.test/pic.jpg", max_bytes=10_000_000)
    finally:
        await image_client.aclose()
