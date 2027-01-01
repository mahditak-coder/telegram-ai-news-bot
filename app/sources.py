"""RSS/Atom collection: only title, summary, link and image URL are read from feeds."""

from __future__ import annotations

import asyncio
import calendar
import html
import ipaddress
import json
import logging
import re
import socket
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from typing import Any, Mapping
from urllib.parse import urljoin, urlsplit

import feedparser
import httpcore
import httpx

from .config import SourceConfig, source_method_supported
from .dedup import normalize_title, normalize_url, passes_keyword_filter
from .redaction import redact_url, sanitize_text

log = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_IMG_RE = re.compile(r"""<img[^>]+src=["']([^"']+)["']""", re.IGNORECASE)
_SPACES_RE = re.compile(r"\s+")
_ALLOWED_MIME = {"image/jpeg", "image/png", "image/webp"}
# One uniform response-size cap for probe/fetch/image/JSON/HTML adapters.
MAX_RESPONSE_BYTES = 5_000_000
MAX_FEED_BYTES = MAX_RESPONSE_BYTES
MAX_JSON_BYTES = MAX_RESPONSE_BYTES
MAX_HTML_BYTES = MAX_RESPONSE_BYTES
MAX_ADAPTER_ITEMS = 200
_MAX_REDIRECTS = 5
_DNS_CACHE_TTL_SECONDS = 60.0
_FEED_XML_RE = re.compile(rb"<(?:rss|feed|rdf:RDF)\b", re.IGNORECASE)
_GITHUB_RELEASES_PATH_RE = re.compile(r"^/[^/]+/[^/]+/releases\.atom$")
_GITHUB_REPO_PATH_RE = re.compile(r"^/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?$")
_HTML_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "iframe"}
_DATE_TEXT_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%m/%d/%y",
    "%b %d, %Y", "%B %d, %Y", "%b %d %Y", "%B %d %Y",
    "%d %b %Y", "%d %B %Y",
)
# key -> (resolver function, expires_at_monotonic, addresses)
_dns_cache: dict[tuple[str, int], tuple[Any, float, list[str]]] = {}


class FeedError(Exception):
    pass


class ImageError(Exception):
    pass


class URLSafetyError(Exception):
    """Raised when a URL is not safe to fetch (SSRF protection)."""


async def _resolve_host_ips(host: str, port: int) -> list[str]:
    infos = await asyncio.to_thread(socket.getaddrinfo, host, port, 0, socket.SOCK_STREAM)
    return [str(info[4][0]) for info in infos]


async def _resolve_host_ips_cached(host: str, port: int) -> list[str]:
    """Resolve DNS with a short cache to avoid repeated lookups per fetch."""
    resolver = _resolve_host_ips
    key = (host, port)
    now = time.monotonic()
    entry = _dns_cache.get(key)
    if entry is not None and entry[0] is resolver and entry[1] > now:
        return list(entry[2])
    addresses = await resolver(host, port)
    if len(_dns_cache) > 512:
        _dns_cache.clear()
    _dns_cache[key] = (resolver, now + _DNS_CACHE_TTL_SECONDS, list(addresses))
    return addresses


def _is_public_ip(value: str) -> bool:
    try:
        ip = ipaddress.ip_address(str(value).split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
        or ip.is_reserved or ip.is_unspecified or not ip.is_global
    ):
        return False
    return True


def _validate_public_url_parts(url: str) -> tuple[str, Any, str, int, str]:
    raw = str(url or "").strip()
    if not raw or len(raw) > 4096 or any(ord(ch) < 0x20 for ch in raw):
        raise URLSafetyError("invalid URL")
    try:
        parts = urlsplit(raw)
        host = (parts.hostname or "").strip().rstrip(".").lower()
        port = parts.port
    except ValueError as exc:
        raise URLSafetyError("invalid URL") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise URLSafetyError("only http/https URLs are allowed")
    if parts.username is not None or parts.password is not None:
        raise URLSafetyError("credentials in URL are not allowed")
    if not host:
        raise URLSafetyError("URL has no host")
    if "%" in host or "\\" in raw or any(ch.isspace() for ch in host):
        raise URLSafetyError("invalid host")
    if (
        host == "localhost"
        or host == "metadata"
        or host.endswith((".localhost", ".local", ".internal"))
    ):
        raise URLSafetyError("blocked host")
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        if not _is_public_ip(str(literal_ip)):
            raise URLSafetyError("blocked non-public IP address")
        if port is None:
            port = 443 if scheme == "https" else 80
        if not (1 <= port <= 65535):
            raise URLSafetyError("invalid port")
        return raw, parts, host, int(port), scheme
    # Legacy IPv4 spellings such as "127.1", "2130706433" or "0x7f000001"
    # resolve to an IP on the wire even though ipaddress.ip_address rejects
    # them as literals. Reject any non-public one at static validation time.
    try:
        packed_ipv4 = socket.inet_aton(host)
    except OSError:
        packed_ipv4 = None
    if packed_ipv4 is not None:
        legacy_ip = ipaddress.IPv4Address(packed_ipv4)
        if not _is_public_ip(str(legacy_ip)):
            raise URLSafetyError("blocked non-public IP address")
    if port is None:
        port = 443 if scheme == "https" else 80
    if not (1 <= port <= 65535):
        raise URLSafetyError("invalid port")
    return raw, parts, host, int(port), scheme


def validate_public_url_static(url: str) -> str:
    """Synchronous SSRF check: scheme, credentials, blocked hosts and literal IPs.

    Used for uniformly validating URLs before they are stored in config (CLI,
    Telegram, import/save_entries). DNS resolution is added by
    :func:`validate_public_url` for actual network fetches.
    """
    raw, _parts, _host, _port, _scheme = _validate_public_url_parts(url)
    return raw


def is_safe_http_url(url: str) -> bool:
    try:
        validate_public_url_static(url)
        return True
    except URLSafetyError:
        return False


async def validate_public_url(url: str) -> str:
    """Reject non-http(s), local/private/metadata hosts and DNS names resolving to them.

    Every redirect hop is validated with this function before it is requested.
    """
    raw, _parts, host, port, _scheme = _validate_public_url_parts(url)
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        return raw
    try:
        addresses = await _resolve_host_ips_cached(host, port)
    except Exception as exc:  # noqa: BLE001 - DNS errors are treated as unsafe/unreachable
        raise URLSafetyError("DNS lookup failed") from exc
    if not addresses:
        raise URLSafetyError("DNS lookup failed")
    if any(not _is_public_ip(addr) for addr in addresses):
        raise URLSafetyError("blocked non-public host address")
    return raw


class _PinnedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Resolve DNS at connect time, validate every address, then connect to a pinned IP.

    httpx/httpcore still performs TLS with the original hostname (SNI + certificate
    verification) and redirect validation remains in :func:`safe_stream`. This closes
    the DNS-rebinding window between the pre-flight URL validation and the TCP connect.
    """

    def __init__(self) -> None:
        from httpcore._backends.auto import AutoBackend

        self._backend: httpcore.AsyncNetworkBackend = AutoBackend()

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        target_host = str(host or "").strip().strip("[]")
        try:
            literal_ip = ipaddress.ip_address(target_host)
        except ValueError:
            literal_ip = None
        if literal_ip is not None:
            if not _is_public_ip(str(literal_ip)):
                raise URLSafetyError("blocked non-public host address")
            addresses = [str(literal_ip)]
        else:
            try:
                addresses = await _resolve_host_ips(target_host, int(port))
            except Exception as exc:  # noqa: BLE001
                raise httpcore.ConnectError("DNS lookup failed") from exc
            if not addresses:
                raise httpcore.ConnectError("DNS lookup failed")
            if any(not _is_public_ip(addr) for addr in addresses):
                raise URLSafetyError("blocked non-public host address")
        pinned = addresses[0]
        return await self._backend.connect_tcp(
            pinned,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )

    async def connect_unix_socket(
        self,
        path: str,
        timeout: float | None = None,
        socket_options: Any = None,
    ) -> httpcore.AsyncNetworkStream:
        raise httpcore.ConnectError("unix sockets are not allowed")

    async def sleep(self, seconds: float) -> None:
        await self._backend.sleep(seconds)


def build_safe_transport(
    *,
    verify: Any = True,
    trust_env: bool = False,
    limits: httpx.Limits | None = None,
    retries: int = 0,
) -> httpx.AsyncHTTPTransport:
    """Create an httpx transport whose TCP connections use the DNS-pinned backend."""
    transport = httpx.AsyncHTTPTransport(
        verify=verify,
        trust_env=trust_env,
        limits=limits or httpx.Limits(max_connections=100, max_keepalive_connections=20),
        retries=retries,
    )
    pool = getattr(transport, "_pool", None)
    if isinstance(pool, httpcore.AsyncConnectionPool):
        pool._network_backend = _PinnedNetworkBackend()  # noqa: SLF001 - pinned DNS hook
    return transport


def build_safe_client(
    *,
    timeout: float | httpx.Timeout = 25.0,
    headers: Mapping[str, str] | None = None,
    follow_redirects: bool = False,
    limits: httpx.Limits | None = None,
) -> httpx.AsyncClient:
    """Build a production HTTP client protected by SSRF checks + DNS pinning."""
    return httpx.AsyncClient(
        transport=build_safe_transport(limits=limits),
        timeout=timeout,
        headers=dict(headers or {}),
        follow_redirects=follow_redirects,
        trust_env=False,
    )


@asynccontextmanager
async def safe_stream(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float | None = None,
    max_redirects: int = _MAX_REDIRECTS,
    validator: Any = None,
    hop_log: list[str] | None = None,
):
    """Open a streaming request while validating every redirect hop against SSRF.

    ``validator`` (optional callable taking the URL) lets adapters enforce their
    domain allowlist on every hop *before* any request is sent.
    """
    current = str(url or "")
    for _ in range(max_redirects + 1):
        await validate_public_url(current)
        if validator is not None:
            validator(current)
        if hop_log is not None:
            hop_log.append(current)
        request = client.build_request(method, current, headers=headers, timeout=timeout)
        try:
            response = await client.send(request, stream=True, follow_redirects=False)
        except Exception as exc:
            cause: BaseException | None = exc
            seen: set[int] = set()
            while cause is not None and id(cause) not in seen:
                seen.add(id(cause))
                if isinstance(cause, URLSafetyError):
                    raise cause from exc
                cause = getattr(cause, "__cause__", None) or getattr(cause, "__context__", None)
            raise
        try:
            location = response.headers.get("location")
            if response.is_redirect and location:
                next_url = urljoin(str(response.url), location)
                await response.aclose()
                response = None
                current = next_url
                continue
            if 300 <= response.status_code < 400:
                raise URLSafetyError("redirect without location")
            yield response
            return
        finally:
            if response is not None:
                await response.aclose()
    raise URLSafetyError("too many redirects")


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


@dataclass
class SourceProbe:
    """Result of URL safety check + type detection + fetch preview."""

    url: str
    ok: bool = False
    stage: str = "init"
    error: str = ""
    final_url: str = ""
    status_code: int = 0
    content_type: str = ""
    bytes_len: int = 0
    fetch_method: str | None = None
    adapter_supported: bool = False
    suggested_name: str = ""
    feed_title: str = ""
    description: str = ""
    items_count: int = 0
    sample_items: list[dict[str, Any]] = field(default_factory=list)
    suggested_options: dict[str, Any] = field(default_factory=dict)
    latest_at: int | None = None


# ---------------------------------------------------------------------------
# Adapter safety helpers
# ---------------------------------------------------------------------------
def _validate_github_releases_url(url: str) -> None:
    parts = urlsplit(str(url or ""))
    host = (parts.hostname or "").lower()
    if host not in ("github.com", "www.github.com"):
        raise FeedError("github_releases adapter only allows github.com")
    if not _GITHUB_RELEASES_PATH_RE.match(parts.path or ""):
        raise FeedError("github_releases URL must look like https://github.com/owner/repo/releases.atom")


def _allowed_domains_for(source: SourceConfig) -> set[str]:
    raw: Any = None
    if isinstance(source.options, Mapping):
        raw = source.options.get("allowed_domains")
    domains: list[str] = []
    if isinstance(raw, str):
        domains = [part.strip().lower() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, (list, tuple)):
        domains = [str(part).strip().lower() for part in raw if str(part).strip()]
    if not domains:
        host = (urlsplit(source.url or "").hostname or "").lower()
        if host:
            domains = [host]
    return set(domains)


def _host_allowed(host: str, allowed: set[str]) -> bool:
    host = host.lower().rstrip(".")
    variants = {host}
    if host.startswith("www."):
        variants.add(host[4:])
    else:
        variants.add("www." + host)
    return bool(variants & allowed)


def _check_adapter_url(source: SourceConfig, url: str) -> None:
    host = (urlsplit(url or "").hostname or "").lower()
    allowed = _allowed_domains_for(source)
    if not host or not _host_allowed(host, allowed):
        raise FeedError("adapter domain allowlist blocked this URL")


# ---------------------------------------------------------------------------
# Generic limited fetch (SSRF-safe, redirect-validated, size-capped)
# ---------------------------------------------------------------------------
async def _fetch_bytes(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float,
    max_bytes: int,
    headers: dict[str, str],
    too_large_message: str = "feed too large",
    validator: Any = None,
    hop_log: list[str] | None = None,
) -> tuple[bytes, str, str]:
    limit = max(1, min(int(max_bytes), MAX_RESPONSE_BYTES))
    content: bytes | None = None
    last_error: Exception | None = None
    content_type = ""
    final_url = url
    for attempt in range(1, 3):
        retry_status: int | None = None
        try:
            async with safe_stream(
                client, "GET", url, timeout=timeout, headers=headers, validator=validator,
                hop_log=hop_log if attempt == 1 else None,
            ) as response:
                final_url = str(response.url)
                content_type = str(response.headers.get("content-type") or "")
                if response.status_code in (429, 500, 502, 503, 504):
                    if attempt >= 2:
                        raise FeedError(f"HTTP {response.status_code}")
                    retry_status = response.status_code
                elif response.status_code >= 400:
                    raise FeedError(f"HTTP {response.status_code}")
                else:
                    declared = response.headers.get("content-length")
                    if declared and declared.isdigit() and int(declared) > limit:
                        raise FeedError(too_large_message)
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > limit:
                            raise FeedError(too_large_message)
                        chunks.append(chunk)
                    content = b"".join(chunks)
        except URLSafetyError as exc:
            if str(exc) == "DNS lookup failed":
                last_error = exc
                if attempt < 2:
                    await asyncio.sleep(1.0)
                    continue
                raise FeedError("network error: DNS lookup failed") from exc
            raise FeedError(f"blocked feed URL: {exc}") from exc
        except FeedError:
            raise
        except httpx.HTTPError as exc:
            last_error = exc
            if attempt < 2:
                await asyncio.sleep(1.0)
                continue
            raise FeedError(
                sanitize_text(f"network error: {type(exc).__name__}: {exc}")
            ) from exc
        if retry_status is not None and attempt < 2:
            await asyncio.sleep(1.0)
            continue
        break
    if content is None:
        raise FeedError(
            sanitize_text(f"network error: {type(last_error).__name__ if last_error else 'unknown'}")
        )
    if not content or len(content) < 2:
        raise FeedError("empty response")
    return content, content_type, final_url


# ---------------------------------------------------------------------------
# JSON API adapter
# ---------------------------------------------------------------------------
def _dig(data: Any, path: str) -> Any:
    current = data
    for part in [p for p in str(path or "").split(".") if p]:
        if isinstance(current, Mapping):
            if part not in current:
                return None
            current = current[part]
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return current


def _parse_date_value(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        ts = int(value)
        if ts > 10_000_000_000:
            ts //= 1000
        return ts if ts > 0 else None
    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return _parse_date_value(int(text))
    try:
        iso = text.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp())
    except (TypeError, ValueError, IndexError, OverflowError):
        pass
    for fmt in _DATE_TEXT_FORMATS:
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp())
        except ValueError:
            continue
    return None


def _normalize_item_url(raw: str, base_url: str = "") -> str | None:
    value = str(raw or "").strip()
    if not value:
        return None
    if value.startswith(("http://", "https://")):
        return value
    if base_url and not value.lower().startswith(("javascript:", "data:", "file:", "mailto:")):
        joined = urljoin(base_url, value)
        if joined.startswith(("http://", "https://")):
            return joined
    return None


def _first_present(entry: Mapping[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = _dig(entry, key)
        if value not in (None, ""):
            return value
    return None


def _json_item_candidates(payload: Any, options: Mapping[str, Any]) -> list[Any]:
    explicit = options.get("items_path")
    if explicit is not None:
        found = _dig(payload, str(explicit)) if str(explicit) else payload
        return list(found) if isinstance(found, list) else []
    if isinstance(payload, list):
        return payload
    if isinstance(payload, Mapping):
        for key in ("items", "results", "data", "entries", "papers", "posts", "stories", "hits"):
            found = payload.get(key)
            if isinstance(found, list):
                return found
    return []


def _extract_json_items(
    payload: Any, options: Mapping[str, Any], source: SourceConfig, base_url: str
) -> list[dict[str, Any]]:
    entries = _json_item_candidates(payload, options)
    try:
        max_items = max(1, min(MAX_ADAPTER_ITEMS, int(options.get("max_items", 50))))
    except (TypeError, ValueError):
        max_items = 50
    out: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        title_raw = (
            _dig(entry, str(options["title_field"])) if options.get("title_field")
            else _first_present(entry, ("title", "name", "headline", "subject"))
        )
        title = clean_text(title_raw, 300)
        if not title:
            continue
        url_raw = (
            _dig(entry, str(options["url_field"])) if options.get("url_field")
            else _first_present(entry, ("url", "link", "html_url", "web_url"))
        )
        url: str | None = None
        template = options.get("url_template")
        if template and url_raw not in (None, ""):
            try:
                flat = dict(entry)
                if isinstance(entry.get("paper"), Mapping):
                    flat.update({k: v for k, v in entry["paper"].items() if k not in flat})
                built = str(template).format(value=url_raw, **flat)
            except (KeyError, ValueError, IndexError):
                built = ""
            url = _normalize_item_url(built, base_url)
        if not url and url_raw not in (None, ""):
            url = _normalize_item_url(str(url_raw), base_url)
        if not url or not is_safe_http_url(url):
            continue
        date_raw = (
            _dig(entry, str(options["date_field"])) if options.get("date_field")
            else _first_present(entry, ("publishedAt", "published_at", "published", "date",
                                        "createdAt", "created_at", "updatedAt", "updated_at"))
        )
        published_at = _parse_date_value(date_raw)
        if published_at is None and options.get("undated_as_now"):
            published_at = int(time.time())
        summary_raw = (
            _dig(entry, str(options["summary_field"])) if options.get("summary_field")
            else _first_present(entry, ("summary", "description", "excerpt", "abstract", "content"))
        )
        summary = clean_text(summary_raw, 1400)
        image_raw = _first_present(entry, ("image_url", "image", "thumbnail", "cover", "og_image"))
        image = _normalize_item_url(str(image_raw), base_url) if isinstance(image_raw, str) else None
        if image and not is_safe_http_url(image):
            image = None
        out.append({
            "title": title, "url": url, "published_at": published_at,
            "summary": summary, "image_url": image,
        })
        if len(out) >= max_items:
            break
    return out


def _parse_json_payload(
    content: bytes, source: SourceConfig, max_summary_chars: int, now: int | None,
    base_url: str | None = None,
) -> tuple[list[FeedItem], int]:
    try:
        payload = json.loads(content.decode("utf-8", errors="replace"))
    except (ValueError, TypeError) as exc:
        raise FeedError("invalid JSON response") from exc
    options = source.options if isinstance(source.options, Mapping) else {}
    raw_items = _extract_json_items(payload, options, source, base_url or source.url)
    items: list[FeedItem] = []
    for raw in raw_items:
        summary = raw["summary"]
        if max_summary_chars and len(summary) > max_summary_chars:
            summary = summary[:max_summary_chars].rstrip() + "…"
        if not passes_keyword_filter(raw["title"], summary, source.include_keywords, source.exclude_keywords):
            continue
        url = raw["url"]
        items.append(FeedItem(
            title=raw["title"], url=url, canonical_url=normalize_url(url),
            title_norm=normalize_title(raw["title"]), summary=summary,
            published_at=raw["published_at"], image_url=raw["image_url"],
            language=source.language,
        ))
    return items, len(raw_items)


# ---------------------------------------------------------------------------
# HTML changelog adapter (stdlib HTMLParser only; never executes JS)
# ---------------------------------------------------------------------------
class _HTMLMetaParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.site_name = ""
        self.description = ""
        self._in_title = False
        self._title_done = False
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr = {k.lower(): (v or "") for k, v in attrs}
        if tag in _HTML_SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag == "title" and not self._title_done:
            self._in_title = True
        elif tag == "meta":
            name = (attr.get("property") or attr.get("name") or "").lower()
            content = clean_text(attr.get("content"), 400)
            if name in ("og:site_name", "application-name") and content and not self.site_name:
                self.site_name = content
            elif name in ("description", "og:description") and content and not self.description:
                self.description = content

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _HTML_SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag == "title" and self._in_title:
            self._in_title = False
            self._title_done = True

    def handle_data(self, data: str) -> None:
        if self._in_title and not self._skip_depth:
            self.title += data


class _HTMLChangelogParser(HTMLParser):
    def __init__(
        self,
        *,
        mode: str = "generic",
        item_tag: str = "",
        item_class: str = "",
        max_items: int = 50,
    ) -> None:
        super().__init__(convert_charrefs=True)
        self.mode = mode
        self.item_tag = item_tag.lower().strip()
        self.item_class = item_class.lower().strip()
        self.max_items = max(1, min(MAX_ADAPTER_ITEMS, max_items))
        self.items: list[dict[str, Any]] = []
        self._skip_depth = 0
        self._block: dict[str, Any] | None = None
        self._block_tag = ""
        self._block_depth = 0

    # -- block management ------------------------------------------------
    def _start_block(self, tag: str, attrs: dict[str, str]) -> None:
        self._block = {
            "links": [], "headings": [], "times": [], "time_text": "",
            "text": [], "data_url": attrs.get("data-release-url") or attrs.get("data-href") or "",
            "image": "",
        }
        self._block_tag = tag
        self._block_depth = 1

    def _finish_block(self) -> None:
        block = self._block
        self._block = None
        self._block_tag = ""
        self._block_depth = 0
        if not block:
            return
        if len(self.items) >= self.max_items:
            return
        full_text = _SPACES_RE.sub(" ", " ".join(block["text"])).strip()
        url = ""
        raw_url = str(block.get("data_url") or "").strip()
        if raw_url and not raw_url.lower().startswith(("javascript:", "mailto:", "data:", "file:", "#")):
            url = raw_url
        if not url and self.mode == "github_trending":
            reserved = {"login", "signup", "features", "topics", "collections", "trending", "sponsors", "settings"}
            for href, _text in block["links"]:
                raw_href = str(href or "").strip()
                if not raw_href:
                    continue
                path = urlsplit(raw_href).path or ""
                m = _GITHUB_REPO_PATH_RE.match(path)
                if not m or m.group(1).lower() in reserved:
                    continue
                url = raw_href
                break
        if not url:
            for href, _text in block["links"]:
                raw_href = str(href or "").strip()
                if not raw_href:
                    continue
                low = raw_href.lower()
                if low.startswith(("javascript:", "mailto:", "data:", "file:", "#")):
                    continue
                url = raw_href
                break
        if not url:
            return
        title = ""
        if self.mode == "github_trending":
            match = _GITHUB_REPO_PATH_RE.match(urlsplit(url).path or "")
            if not match:
                return
            repo = f"{match.group(1)}/{match.group(2)}"
            if repo.split("/")[0].lower() in {"login", "signup", "features", "topics", "collections", "trending"}:
                return
            title = repo
            # Description is the paragraph text after the repo heading.
            desc_parts = [t for t in block["headings"] if t and t != repo]
            summary = " ".join(p for p in block["text"] if p).strip()
            summary = clean_text(summary, 500)
            # Trim the leading "owner / repo" repeated title if present.
            if summary.startswith(repo.replace("/", " / ")):
                summary = summary[len(repo.replace("/", " / ")):].strip()
            elif summary.startswith(repo):
                summary = summary[len(repo):].strip()
        else:
            title = " ".join(block["headings"][0].split()).strip() if block["headings"] else ""
            if not title:
                # Longest anchor text that is not a generic "read more" label.
                labels = [clean_text(t, 240) for _h, t in block["links"] if clean_text(t, 80)]
                labels = [t for t in labels if t.lower() not in {"read more", "learn more", "view", "details"}]
                if labels:
                    title = max(labels, key=len)
            if not title and full_text:
                title = full_text[:240]
            title = clean_text(title, 300)
            summary = full_text
            if summary.lower().startswith(title.lower()):
                summary = summary[len(title):].strip(" -–—·|:")
            summary = clean_text(summary, 1400)
        if not title:
            return
        published_at: int | None = None
        for raw_time in block["times"]:
            published_at = _parse_date_value(raw_time)
            if published_at:
                break
        if published_at is None and block["time_text"]:
            published_at = _parse_date_value(block["time_text"])
        image = block.get("image") or None
        if url in {i["url"] for i in self.items}:
            return
        self.items.append({
            "title": title, "url": url, "published_at": published_at,
            "summary": summary, "image_url": image,
        })

    # -- HTMLParser callbacks -------------------------------------------
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr = {k.lower(): (v or "") for k, v in attrs}
        if tag in _HTML_SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return

        if self._block is None:
            if self.mode == "github_trending":
                if tag == "article":
                    self._start_block(tag, attr)
                    return
            else:
                has_data_url = bool(attr.get("data-release-url") or attr.get("data-href"))
                custom_match = False
                if self.item_tag and tag == self.item_tag:
                    classes = attr.get("class", "").lower().split()
                    custom_match = not self.item_class or self.item_class in classes
                if tag == "article" or has_data_url or custom_match:
                    self._start_block(tag, attr)
                    return
        else:
            if tag == self._block_tag:
                self._block_depth += 1
            if tag == "a":
                self._block["links"].append([attr.get("href", ""), ""])
            elif tag in ("h1", "h2", "h3", "h4"):
                self._block["headings"].append("")
                self._block["_heading_idx"] = len(self._block["headings"]) - 1
            elif tag == "time":
                dt = attr.get("datetime") or attr.get("data-date") or ""
                if dt:
                    self._block["times"].append(dt)
                self._block["_in_time"] = True
            elif tag == "img" and not self._block.get("image"):
                src = attr.get("src") or attr.get("data-src") or ""
                if src:
                    self._block["image"] = _normalize_item_url(src, self.base_url_placeholder()) or ""
            elif tag == "p":
                self._block["text"].append(" ")

    def base_url_placeholder(self) -> str:
        return ""

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _HTML_SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._block is None:
            return
        if tag == "a" and self._block["links"]:
            pass
        elif tag in ("h1", "h2", "h3", "h4"):
            self._block.pop("_heading_idx", None)
        elif tag == "time":
            self._block["_in_time"] = False
            if not self._block["time_text"]:
                self._block["time_text"] = " ".join(self._block.get("_time_parts", [])).strip()
        if tag == self._block_tag:
            self._block_depth -= 1
            if self._block_depth <= 0:
                self._finish_block()

    def handle_data(self, data: str) -> None:
        if self._skip_depth or self._block is None:
            return
        text = data
        if self._block["links"]:
            # append data to the anchor currently being captured? We do not know
            # if it is still open; handle_endtag closes the last anchor text via
            # the dedicated buffer below instead.
            pass
        self._block["text"].append(text)
        if self._block.get("_heading_idx") is not None:
            idx = self._block["_heading_idx"]
            self._block["headings"][idx] += text
        if self._block.get("_in_time"):
            self._block.setdefault("_time_parts", []).append(text)
        if self._block.get("_in_anchor"):
            self._block["links"][-1][1] += text


class _HTMLChangelogParserV2(_HTMLChangelogParser):
    """Parser with proper anchor text capture (kept separate for clarity)."""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag_l = tag.lower()
        attr = {k.lower(): (v or "") for k, v in attrs}
        if self._block is None:
            super().handle_starttag(tag, attrs)
            if self._block is not None and tag_l == "a":
                self._block["_in_anchor"] = True
            elif self._block is not None:
                self._block.setdefault("_in_anchor", False)
            return
        # Keep skip/style handling identical to the base class.
        if tag_l in _HTML_SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag_l == self._block_tag:
            self._block_depth += 1
        if tag_l == "a":
            self._block["links"].append([attr.get("href", ""), ""])
            self._block["_in_anchor"] = True
        elif tag_l in ("h1", "h2", "h3", "h4"):
            self._block["headings"].append("")
            self._block["_heading_idx"] = len(self._block["headings"]) - 1
        elif tag_l == "time":
            dt = attr.get("datetime") or attr.get("data-date") or ""
            if dt:
                self._block["times"].append(dt)
            self._block["_in_time"] = True
        elif tag_l == "img" and not self._block.get("image"):
            src = attr.get("src") or attr.get("data-src") or ""
            if src:
                self._block["image"] = src
        elif tag_l == "p":
            self._block["text"].append(" ")

    def handle_endtag(self, tag: str) -> None:
        tag_l = tag.lower()
        if tag_l in _HTML_SKIP_TAGS:
            if self._skip_depth:
                self._skip_depth -= 1
            return
        if self._block is None:
            return
        if tag_l == "a":
            self._block["_in_anchor"] = False
        elif tag_l in ("h1", "h2", "h3", "h4"):
            self._block.pop("_heading_idx", None)
        elif tag_l == "time":
            self._block["_in_time"] = False
            if not self._block["time_text"]:
                self._block["time_text"] = " ".join(self._block.get("_time_parts", [])).strip()
        if tag_l == self._block_tag:
            self._block_depth -= 1
            if self._block_depth <= 0:
                self._finish_block()

    def handle_data(self, data: str) -> None:
        if self._skip_depth or self._block is None:
            return
        self._block["text"].append(data)
        if self._block.get("_heading_idx") is not None:
            idx = self._block["_heading_idx"]
            self._block["headings"][idx] += data
        if self._block.get("_in_time"):
            self._block.setdefault("_time_parts", []).append(data)
        if self._block.get("_in_anchor") and self._block["links"]:
            self._block["links"][-1][1] += data


def _parse_html_items(
    content: bytes, source: SourceConfig, max_summary_chars: int, now: int | None, base_url: str
) -> tuple[list[dict[str, Any]], str, str]:
    text = content.decode("utf-8", errors="replace")
    options = source.options if isinstance(source.options, Mapping) else {}
    mode = str(options.get("mode") or "generic")
    try:
        max_items = max(1, min(MAX_ADAPTER_ITEMS, int(options.get("max_items", 50))))
    except (TypeError, ValueError):
        max_items = 50
    parser = _HTMLChangelogParserV2(
        mode=mode,
        item_tag=str(options.get("item_tag") or ""),
        item_class=str(options.get("item_class") or ""),
        max_items=max_items,
    )
    parser.feed(text)
    parser.close()
    meta = _HTMLMetaParser()
    meta.feed(text)
    meta.close()
    items: list[dict[str, Any]] = []
    for raw in parser.items:
        url = _normalize_item_url(raw["url"], base_url)
        if not url or not is_safe_http_url(url):
            continue
        published_at = raw.get("published_at")
        if published_at is None and options.get("undated_as_now"):
            published_at = now if now is not None else int(time.time())
        summary = clean_text(raw.get("summary") or "", max_summary_chars)
        image = _normalize_item_url(raw.get("image_url") or "", base_url)
        if image and not is_safe_http_url(image):
            image = None
        items.append({
            "title": raw["title"], "url": url, "published_at": published_at,
            "summary": summary, "image_url": image,
        })
    return items, meta.title.strip(), meta.site_name.strip() or meta.description.strip()


def _parse_html_payload(
    content: bytes, source: SourceConfig, max_summary_chars: int, now: int | None, base_url: str
) -> tuple[list[FeedItem], int]:
    raw_items, _title, _meta = _parse_html_items(content, source, max_summary_chars, now, base_url)
    items: list[FeedItem] = []
    for raw in raw_items:
        if not passes_keyword_filter(raw["title"], raw["summary"], source.include_keywords, source.exclude_keywords):
            continue
        url = raw["url"]
        items.append(FeedItem(
            title=raw["title"], url=url, canonical_url=normalize_url(url),
            title_norm=normalize_title(raw["title"]), summary=raw["summary"],
            published_at=raw["published_at"], image_url=raw["image_url"],
            language=source.language,
        ))
    return items, len(raw_items)


def _redirect_hosts(raw_url: str, hop_log: list[str] | None, final_url: str) -> list[str]:
    hosts: list[str] = []
    for candidate in (raw_url, *(hop_log or []), final_url):
        host = (urlsplit(str(candidate or "")).hostname or "").lower().strip(".")
        if host and host not in hosts:
            hosts.append(host)
    return hosts


async def probe_source(
    client: httpx.AsyncClient,
    url: str,
    *,
    timeout: float = 25.0,
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> SourceProbe:
    """Security-check a URL, detect feed/API/HTML type and preview entries.

    Uses only ``safe_stream`` (SSRF guard + redirect validation + size cap) and
    applies the same parsing/usability rules as :func:`fetch_feed`.
    """
    probe = SourceProbe(url=str(url or "").strip(), stage="security")
    raw_url = probe.url
    try:
        validate_public_url_static(raw_url)
        await validate_public_url(raw_url)
    except URLSafetyError as exc:
        probe.error = f"آدرس رد شد: {exc}"
        return probe
    probe.stage = "fetch"
    headers = {
        "Accept": "application/rss+xml, application/atom+xml, application/json, "
                  "application/xml, text/xml, text/html, */*",
    }
    hop_log: list[str] = []
    try:
        content, content_type, final_url = await _fetch_bytes(
            client, raw_url, timeout=timeout,
            max_bytes=min(max(1, int(max_bytes)), MAX_RESPONSE_BYTES),
            headers=headers, hop_log=hop_log,
        )
    except FeedError as exc:
        message = sanitize_text(str(exc))
        if message.startswith("blocked feed URL"):
            # A redirect hop (or the pinned connect-time DNS check) failed the
            # security guard: classify as a security block so callers never
            # offer to save/enable the URL.
            probe.stage = "security"
            probe.error = message.replace("blocked feed URL: ", "آدرس رد شد: ", 1)
        else:
            probe.error = message
        return probe
    except Exception as exc:  # noqa: BLE001
        probe.error = sanitize_text(f"{type(exc).__name__}: {str(exc)[:160]}")
        return probe
    probe.final_url = final_url
    probe.content_type = content_type
    probe.bytes_len = len(content)
    probe.status_code = 200
    host = (urlsplit(final_url).hostname or "").lower()
    raw_host = (urlsplit(raw_url).hostname or "").lower()
    fallback_name = host.removeprefix("www.") or raw_url
    allowed_hosts = _redirect_hosts(raw_url, hop_log, final_url)
    probe.suggested_name = fallback_name
    probe.stage = "detect"
    probe.ok = False
    stripped = content.lstrip()[:1]
    ctype_low = content_type.lower()

    # 1) RSS / Atom / GitHub Releases via feedparser (parsed once, like fetch_feed)
    parsed = await asyncio.to_thread(feedparser.parse, content)
    entries = list(parsed.get("entries") or [])
    version = str(parsed.get("version") or "")
    looks_xml_feed = (
        bool(_FEED_XML_RE.search(content[:8192]))
        or "rss" in ctype_low or "atom" in ctype_low
        or bool(entries and version)
    )
    if looks_xml_feed:
        is_gh_release = (
            host in ("github.com", "www.github.com")
            and _GITHUB_RELEASES_PATH_RE.match(urlsplit(raw_url).path or "") is not None
        )
        if is_gh_release:
            method = "github_releases"
        elif version.startswith("atom"):
            method = "atom"
        else:
            method = "rss"
        feed = parsed.get("feed") or {}
        feed_title = clean_text(feed.get("title") or "", 200)
        probe.feed_title = feed_title
        probe.description = clean_text(feed.get("subtitle") or feed.get("description") or "", 300)
        probe.suggested_name = feed_title or fallback_name
        probe.fetch_method = method
        probe.adapter_supported = True
        probe.suggested_options = {}
        usable: list[FeedItem] = []
        if entries:
            stub = SourceConfig(
                id="probe", name="probe", url=raw_url,
                fetch_method=method, language="en",
            )
            try:
                usable = await asyncio.to_thread(
                    parse_feed, content, stub, parsed=parsed, max_summary_chars=1400
                )
            except FeedError as exc:
                probe.error = sanitize_text(str(exc))
                return probe
        elif parsed.get("bozo"):
            probe.error = sanitize_text(
                f"فید نامعتبر است: {parsed.get('bozo_exception', 'parse error')}"
            )
            return probe
        dates = [int(item.published_at) for item in usable if item.published_at]
        probe.items_count = len(usable)
        probe.sample_items = [
            {"title": item.title, "url": item.url, "published_at": item.published_at}
            for item in usable[:5]
        ]
        probe.latest_at = max(dates) if dates else None
        probe.ok = bool(usable)
        if not probe.ok:
            probe.error = "فید ورودی قابل استفاده‌ای نداشت"
        return probe

    # 2) JSON API
    looks_json = "json" in ctype_low or stripped in (b"{", b"[")
    if looks_json:
        probe.fetch_method = "json_api"
        try:
            payload = json.loads(content.decode("utf-8", errors="replace"))
        except (ValueError, TypeError):
            probe.error = "پاسخ JSON نامعتبر است"
            return probe
        options: dict[str, Any] = {"allowed_domains": allowed_hosts or [host or fallback_name]}
        if (
            raw_host in ("huggingface.co", "www.huggingface.co")
            and urlsplit(raw_url).path.rstrip("/") == "/api/daily_papers"
        ):
            options.update({
                "title_field": "title",
                "url_field": "paper.id",
                "url_template": "https://huggingface.co/papers/{value}",
                "date_field": "publishedAt",
                "summary_field": "summary",
                "max_items": 50,
            })
        stub = SourceConfig(id="probe", name="probe", url=raw_url, fetch_method="json_api",
                            options=options, language="en")
        raw_items = _extract_json_items(payload, options, stub, final_url)
        probe.adapter_supported = True
        probe.suggested_options = options
        probe.items_count = len(raw_items)
        probe.sample_items = [
            {"title": i["title"], "url": i["url"], "published_at": i["published_at"]}
            for i in raw_items[:5]
        ]
        dates = [i["published_at"] for i in raw_items if i.get("published_at")]
        probe.latest_at = max(dates) if dates else None
        probe.ok = len(raw_items) > 0
        if not probe.ok:
            probe.error = "JSON دریافت شد اما ساختار آیتم قابل تشخیص نبود؛ options لازم است"
        return probe

    # 3) HTML Changelog / GitHub Trending
    if "html" in ctype_low or stripped == b"<":
        options = {"allowed_domains": allowed_hosts or [raw_host or fallback_name]}
        if raw_host in ("github.com", "www.github.com") and urlsplit(raw_url).path.startswith("/trending"):
            options.update({"mode": "github_trending", "undated_as_now": True, "max_items": 30})
        stub = SourceConfig(id="probe", name="probe", url=raw_url, fetch_method="html",
                            options=options, language="en")
        raw_items, page_title, page_meta = await asyncio.to_thread(
            _parse_html_items, content, stub, 1400, int(time.time()), final_url
        )
        probe.fetch_method = "html"
        probe.adapter_supported = True
        probe.suggested_options = options
        probe.items_count = len(raw_items)
        probe.sample_items = [
            {"title": i["title"], "url": i["url"], "published_at": i["published_at"]}
            for i in raw_items[:5]
        ]
        dates = [i["published_at"] for i in raw_items if i.get("published_at")]
        probe.latest_at = max(dates) if dates else None
        if page_title:
            probe.feed_title = page_title
            probe.suggested_name = page_meta or page_title
        probe.ok = len(raw_items) > 0
        if not probe.ok:
            probe.error = (
                "الگوی HTML Changelog شناسایی نشد؛ صفحه ممکن است با JS رندر شود "
                "یا به آداپتور اختصاصی نیاز داشته باشد"
            )
        return probe

    probe.error = "نوع محتوا شناسایی نشد (نه فید، نه JSON و نه HTML معتبر)"
    return probe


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


def _safe_image_url(raw: Any, base_url: str = "") -> str | None:
    if not raw:
        return None
    value = _normalize_item_url(str(raw), base_url)
    if not value or not is_safe_http_url(value):
        return None
    return value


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
    content: bytes,
    source: SourceConfig,
    *,
    max_summary_chars: int = 1400,
    now: int | None = None,
    parsed: Any = None,
) -> list[FeedItem]:
    if parsed is None:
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
        if not is_safe_http_url(raw_link):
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
                image_url=_safe_image_url(_entry_image(entry, raw_summary), raw_link),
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
    max_feed_bytes: int = MAX_FEED_BYTES,
) -> tuple[list[FeedItem], int]:
    """Fetch and parse one source using its declared retrieval adapter.

    Every adapter goes through ``safe_stream``/``_fetch_bytes`` so SSRF guards,
    redirect validation, timeouts and the uniform response-size cap apply to
    probe and fetch alike. A response with zero usable items is a failure.
    """
    method = str(source.fetch_method or "rss").strip().lower()
    if not source_method_supported(method):
        raise FeedError(f"unsupported fetch method: {method}")
    feed_url = (source.url or "").strip()
    if not feed_url.startswith(("http://", "https://")):
        raise FeedError("invalid feed url (only http/https allowed)")
    try:
        validate_public_url_static(feed_url)
    except URLSafetyError as exc:
        raise FeedError(f"blocked feed URL: {exc}") from exc
    limit = max(1, min(int(max_feed_bytes), MAX_RESPONSE_BYTES))
    if method == "github_releases":
        _validate_github_releases_url(feed_url)
        _check_adapter_url(source, feed_url)

    if method in ("json_api", "html"):
        _check_adapter_url(source, feed_url)
        headers = {
            "Accept": (
                "application/json, */*" if method == "json_api"
                else "text/html, application/xhtml+xml, */*"
            )
        }
        allowed = _allowed_domains_for(source)

        def _allow_host(candidate_url: str) -> None:
            host = (urlsplit(candidate_url or "").hostname or "").lower()
            if not host or not _host_allowed(host, allowed):
                raise FeedError("adapter domain allowlist blocked redirect target")

        content, _content_type, final_url = await _fetch_bytes(
            client, feed_url, timeout=timeout, max_bytes=limit, headers=headers,
            too_large_message=("response too large" if method != "html" else "html page too large"),
            validator=_allow_host,
        )
        final_host = (urlsplit(final_url).hostname or "").lower()
        if not final_host or not _host_allowed(final_host, _allowed_domains_for(source)):
            raise FeedError("adapter domain allowlist blocked redirect target")
        if method == "json_api":
            items, entry_count = await asyncio.to_thread(
                _parse_json_payload, content, source, max_summary_chars, now, final_url
            )
            if entry_count == 0:
                raise FeedError("no entries in JSON response")
            if not items:
                raise FeedError("no usable entries in JSON response")
            return items, entry_count
        items, entry_count = await asyncio.to_thread(
            _parse_html_payload, content, source, max_summary_chars, now, final_url
        )
        if entry_count == 0:
            raise FeedError("no recognizable entries in HTML page")
        if not items:
            raise FeedError("no usable entries in HTML page")
        return items, entry_count

    # RSS / Atom / GitHub Releases (feedparser) — same streaming/retry rules.
    headers = {"Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*"}
    allowed_for_feed = _allowed_domains_for(source) if method == "github_releases" else set()

    def _feed_validator(candidate_url: str) -> None:
        if method != "github_releases":
            return
        host = (urlsplit(candidate_url or "").hostname or "").lower()
        if not host or not _host_allowed(host, allowed_for_feed):
            raise FeedError("adapter domain allowlist blocked redirect target")

    content, content_type, final_url = await _fetch_bytes(
        client, feed_url, timeout=timeout, max_bytes=limit, headers=headers,
        validator=_feed_validator,
    )
    if method == "github_releases":
        final_host = (urlsplit(final_url).hostname or "").lower()
        if not final_host or not _host_allowed(final_host, allowed_for_feed):
            raise FeedError("adapter domain allowlist blocked redirect target")

    parsed = await asyncio.to_thread(feedparser.parse, content)
    entries = list(parsed.get("entries") or [])
    entry_count = len(entries)
    version = str(parsed.get("version") or "")
    looks_feed = (
        bool(_FEED_XML_RE.search(content[:8192]))
        or "rss" in content_type.lower() or "atom" in content_type.lower()
        or bool(entry_count and version)
    )
    if not looks_feed:
        raise FeedError("response is not a recognized feed")
    if entry_count == 0:
        if parsed.get("bozo"):
            raise FeedError(sanitize_text(
                f"invalid feed: {parsed.get('bozo_exception', 'parse error')}"
            ))
        raise FeedError("no entries in feed")
    items = await asyncio.to_thread(
        parse_feed, content, source, max_summary_chars=max_summary_chars,
        now=now, parsed=parsed,
    )
    if not items:
        raise FeedError("no usable entries in feed")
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
    client: httpx.AsyncClient, url: str, *, max_bytes: int = MAX_RESPONSE_BYTES, timeout: float = 20.0
) -> tuple[bytes, str]:
    """Download an image with SSRF protection, a hard size cap and magic-byte validation."""
    if client is None:
        raise ImageError("http client unavailable")
    if not url or not url.startswith(("http://", "https://")):
        raise ImageError("invalid image url")
    try:
        validate_public_url_static(url)
    except URLSafetyError as exc:
        raise ImageError(f"blocked image URL: {exc}") from exc
    limit = max(1, min(int(max_bytes), MAX_RESPONSE_BYTES))
    try:
        async with safe_stream(client, "GET", url, timeout=timeout) as response:
            if response.status_code >= 400:
                raise ImageError(f"HTTP {response.status_code}")
            declared = response.headers.get("content-length")
            if declared and declared.isdigit() and int(declared) > limit:
                raise ImageError("image too large")
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > limit:
                    raise ImageError("image too large")
                chunks.append(chunk)
            data = b"".join(chunks)
    except URLSafetyError as exc:
        raise ImageError(f"blocked image URL: {exc}") from exc
    except httpx.HTTPError as exc:
        raise ImageError(sanitize_text(f"network error: {type(exc).__name__}")) from exc
    if not data:
        raise ImageError("empty image")
    mime = sniff_image_mime(data)
    if mime not in _ALLOWED_MIME:
        raise ImageError("unsupported image format")
    return data, mime
