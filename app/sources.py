"""RSS/Atom collection: only title, summary, link and image URL are read from feeds."""

from __future__ import annotations

import asyncio
import calendar
import html
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

import feedparser
import httpx

from .config import SourceConfig
from .dedup import normalize_title, normalize_url, passes_keyword_filter

log = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_IMG_RE = re.compile(r"""<img[^>]+src=["']([^"']+)["']""", re.IGNORECASE)
_SPACES_RE = re.compile(r"\s+")
_ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}


class FeedError(Exception):
    pass


class ImageError(Exception):
    pass


@dataclass
class FeedItem:
    title: str
    url: str
    canonical_url: str
    title_norm: str
    summary: str
    published_at: int | None
    image_url: str | None
    language: str


def clean_text(value: Any, max_chars: int | None = None) -> str:
    text = html.unescape(str(value or ""))
    text = _TAG_RE.sub(" ", text)
    text = html.unescape(text)
    text = _SPACES_RE.sub(" ", text).strip()
    if max_chars and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "…"
    return text


def _entry_image(entry: Any, raw_summary_html: str) -> str | None:
    # media:content
    for media in entry.get("media_content", []) or []:
        url = media.get("url")
        medium = str(media.get("medium") or "").lower()
        mime = str(media.get("type") or "").lower()
        if url and (medium in ("", "image") or mime.startswith("image/")):
            return str(url)
    # media:thumbnail
    for thumb in entry.get("media_thumbnail", []) or []:
        if thumb.get("url"):
            return str(thumb["url"])
    # links / enclosures
    for link in entry.get("links", []) or []:
        url = link.get("href")
        mime = str(link.get("type") or "").lower()
        rel = str(link.get("rel") or "").lower()
        if url and (mime.startswith("image/") or (rel == "enclosure" and mime.startswith("image/"))):
            return str(url)
    for enc in entry.get("enclosures", []) or []:
        url = enc.get("href") or enc.get("url")
        mime = str(enc.get("type") or "").lower()
        if url and (mime.startswith("image/") or not mime):
            return str(url)
    # <img> inside the summary HTML only (no article page is fetched)
    match = _IMG_RE.search(raw_summary_html or "")
    if match:
        return html.unescape(match.group(1))
    return None


def _entry_published(entry: Any) -> int | None:
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        value = entry.get(key)
        if value:
            try:
                return int(calendar.timegm(value))
            except (TypeError, ValueError, OverflowError):
                continue
    return None


def parse_feed(
    content: bytes, source: SourceConfig, *, max_summary_chars: int = 1400, now: int | None = None
) -> list[FeedItem]:
    parsed = feedparser.parse(content)
    entries = parsed.get("entries") or []
    if not entries and parsed.get("bozo"):
        raise FeedError(f"invalid feed: {parsed.get('bozo_exception', 'parse error')}")
    items: list[FeedItem] = []
    for entry in entries:
        title = clean_text(entry.get("title", ""))
        raw_link = str(entry.get("link") or "").strip()
        if not title or not raw_link.startswith(("http://", "https://")):
            continue
        raw_summary = ""
        if entry.get("summary"):
            raw_summary = str(entry.get("summary"))
        elif entry.get("description"):
            raw_summary = str(entry.get("description"))
        summary = clean_text(raw_summary, max_summary_chars)
        if not passes_keyword_filter(title, summary, source.include_keywords, source.exclude_keywords):
            continue
        published_at = _entry_published(entry)
        items.append(
            FeedItem(
                title=title,
                url=raw_link,
                canonical_url=normalize_url(raw_link),
                title_norm=normalize_title(title),
                summary=summary,
                published_at=published_at,
                image_url=_entry_image(entry, raw_summary),
                language=source.language,
            )
        )
    return items


async def fetch_feed(
    client: httpx.AsyncClient,
    source: SourceConfig,
    *,
    timeout: float = 25.0,
    max_summary_chars: int = 1400,
    now: int | None = None,
) -> tuple[list[FeedItem], int]:
    """Fetch and parse one feed. Returns (items, number_of_entries)."""
    feed_url = (source.url or "").strip()
    if not feed_url.startswith(("http://", "https://")):
        raise FeedError("invalid feed url (only http/https allowed)")
    response = None
    last_error: Exception | None = None
    for attempt in range(1, 3):
        try:
            response = await client.get(
                feed_url,
                timeout=timeout,
                follow_redirects=True,
                headers={"Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*"},
            )
        except httpx.HTTPError as exc:
            last_error = exc
            response = None
            if attempt < 2:
                await asyncio.sleep(1.0)
                continue
            raise FeedError(f"network error: {type(exc).__name__}: {exc}") from exc
        # Google News occasionally rate-limits Termux IPs with a transient 429/5xx.
        if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
            await asyncio.sleep(1.0)
            continue
        break
    if response is None:
        raise FeedError(f"network error: {type(last_error).__name__ if last_error else 'unknown'}")
    if response.status_code >= 400:
        raise FeedError(f"HTTP {response.status_code}")
    content = response.content
    if not content or len(content) < 40:
        raise FeedError("empty response")
    parsed = feedparser.parse(content)
    entry_count = len(parsed.get("entries") or [])
    if entry_count == 0:
        raise FeedError("no entries in feed")
    items = parse_feed(content, source, max_summary_chars=max_summary_chars, now=now)
    return items, entry_count


def sniff_image_mime(data: bytes) -> str | None:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


async def download_image(
    client: httpx.AsyncClient, url: str, *, max_bytes: int = 9_000_000, timeout: float = 20.0
) -> tuple[bytes, str]:
    """Download an image with a hard size cap and magic-byte validation."""
    if not url or not url.startswith(("http://", "https://")):
        raise ImageError("invalid image url")
    try:
        async with client.stream("GET", url, timeout=timeout, follow_redirects=True) as response:
            if response.status_code >= 400:
                raise ImageError(f"HTTP {response.status_code}")
            declared = response.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > max_bytes:
                raise ImageError("image too large")
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > max_bytes:
                    raise ImageError("image too large")
                chunks.append(chunk)
            data = b"".join(chunks)
    except httpx.HTTPError as exc:
        raise ImageError(f"network error: {type(exc).__name__}") from exc
    if not data:
        raise ImageError("empty image")
    mime = sniff_image_mime(data)
    if mime not in _ALLOWED_MIME:
        raise ImageError("unsupported image format")
    return data, mime
