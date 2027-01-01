"""Original feed images, og:image fallback for important items, and optional AI images."""

from __future__ import annotations

import base64
import html
import logging
import re
from typing import Any, Mapping
from urllib.parse import urljoin

import httpx

from .config import ImageGenConfig, Settings
from .post import is_http_url
from .sources import MAX_RESPONSE_BYTES, ImageError, download_image, safe_stream, sniff_image_mime

log = logging.getLogger(__name__)

_META_TAG_RE = re.compile(r"<meta\b[^>]*>", re.IGNORECASE | re.DOTALL)
_ATTR_RE = re.compile(
    r"""([a-zA-Z:_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>`=]+))""",
    re.DOTALL,
)


def build_image_prompt(item: Mapping[str, Any]) -> str:
    title = str(item.get("title_fa") or item.get("title") or "").strip()
    summary = str(item.get("summary") or "").strip()[:600]
    return (
        "Editorial technology news illustration. Scene inspired by this story: "
        f"{title}. Context: {summary}. "
        "Modern, clean, cinematic lighting, high quality, no text, no letters, no numbers, "
        "no logos, no watermarks, no UI screenshots."
    )


def extract_og_image(page_html: str, base_url: str = "") -> str | None:
    """Extract the first valid http/https og:image URL from HTML (kept only in memory)."""
    for tag_match in _META_TAG_RE.finditer(page_html or ""):
        tag = tag_match.group(0)
        attrs: dict[str, str] = {}
        for attr_match in _ATTR_RE.finditer(tag):
            key = attr_match.group(1).lower()
            value = attr_match.group(2) or attr_match.group(3) or attr_match.group(4) or ""
            attrs[key] = html.unescape(value.strip())
        prop = (attrs.get("property") or attrs.get("name") or "").lower()
        if prop not in ("og:image", "og:image:url", "og:image:secure_url"):
            continue
        content = attrs.get("content", "").strip()
        if not content:
            continue
        candidate = urljoin(base_url, content) if base_url else content
        if is_http_url(candidate):
            return candidate
    return None


async def fetch_og_image(
    client: httpx.AsyncClient,
    article_url: str,
    *,
    timeout: float = 10.0,
    max_bytes: int = 300_000,
    request_headers: Mapping[str, str] | None = None,
) -> str | None:
    """Fetch only the first ``max_bytes`` of an article page and return its og:image URL.

    The page HTML is never stored or logged; only the extracted image URL is returned.
    Any network/parse problem simply returns None.
    """
    if not is_http_url(article_url):
        return None
    headers = {"Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1"}
    if request_headers:
        headers.update({str(k): str(v) for k, v in request_headers.items()})
    effective_limit = max(1, min(int(max_bytes), MAX_RESPONSE_BYTES))
    try:
        async with safe_stream(
            client, "GET", article_url, timeout=timeout, headers=headers
        ) as response:
            if response.status_code >= 400:
                return None
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                if not chunk:
                    continue
                remaining = effective_limit - total
                if remaining <= 0:
                    break
                piece = chunk[:remaining]
                chunks.append(piece)
                total += len(piece)
                if total >= effective_limit:
                    break
            final_url = str(response.url or article_url)
        page = b"".join(chunks).decode("utf-8", errors="ignore")
        return extract_og_image(page, final_url)
    except Exception as exc:  # noqa: BLE001 - image fallback must never break processing
        log.info("og:image fetch failed url_host=%s: %s", _host(article_url), type(exc).__name__)
        return None


def _host(url: str) -> str:
    try:
        from urllib.parse import urlsplit

        return urlsplit(url).netloc[:80]
    except Exception:  # noqa: BLE001
        return "?"


def is_important(item: Mapping[str, Any], min_score: float) -> bool:
    if item.get("urgent"):
        return True
    try:
        score = float(item.get("score"))
    except (TypeError, ValueError):
        return False
    return score >= float(min_score)


async def generate_image(
    gen: ImageGenConfig,
    prompt: str,
    *,
    client: httpx.AsyncClient | None = None,
) -> tuple[bytes, str]:
    """Call an OpenAI-compatible /images/generations endpoint. Returns (bytes, mime)."""
    if not gen.enabled:
        raise ImageError(gen.disabled_reason or "image generation disabled")
    url = f"{gen.base_url.rstrip('/')}/images/generations"
    headers = {"Authorization": f"Bearer {gen.api_key}", "Content-Type": "application/json"}
    base_payload: dict[str, Any] = {
        "model": gen.model,
        "prompt": prompt,
        "n": 1,
        "size": gen.size,
    }
    own_client = client is None
    if client is not None:
        http = client
    else:
        from .sources import build_safe_client

        http = build_safe_client(timeout=gen.timeout_seconds, follow_redirects=True)
    try:
        response = None
        for payload in ({**base_payload, "response_format": "b64_json"}, base_payload):
            response = await http.post(url, headers=headers, json=payload, timeout=gen.timeout_seconds)
            if response.status_code < 400:
                break
            if response.status_code not in (400, 422):
                break
        assert response is not None
        if response.status_code >= 400:
            raise ImageError(f"image API HTTP {response.status_code}")
        data = response.json()
        entries = data.get("data") or []
        if not entries:
            raise ImageError("image API returned no data")
        first = entries[0]
        if first.get("b64_json"):
            raw = base64.b64decode(first["b64_json"])
            mime = sniff_image_mime(raw)
            if not mime:
                raise ImageError("generated image format not supported")
            return raw, mime
        image_url = first.get("url")
        if image_url:
            return await download_image(http, image_url, timeout=gen.timeout_seconds)
        raise ImageError("image API response has neither b64_json nor url")
    except ImageError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ImageError(f"image generation failed: {type(exc).__name__}") from exc
    finally:
        if own_client:
            await http.aclose()


async def prepare_image(
    repo: Any,
    settings: Settings,
    item: Mapping[str, Any],
    client: httpx.AsyncClient,
    *,
    force_generate: bool = False,
) -> str | None:
    """Attach an image when possible.

    Order: original feed image -> og:image page fallback (important items only) ->
    optional AI-generated image. Failures never raise; the item just goes out without
    an image. Returns "original" | "og" | "generated" | None.
    """
    item_id = int(item["id"])
    if item.get("image_bytes") and not force_generate:
        return str(item.get("image_source") or "original")

    if settings.images_enabled and not force_generate:
        # 1) Original image from the feed (downloaded and uploaded, never linked).
        if item.get("image_url"):
            try:
                data, mime = await download_image(
                    client,
                    str(item["image_url"]),
                    max_bytes=settings.image_max_bytes,
                    timeout=settings.image_download_timeout_seconds,
                )
                repo.set_image(item_id, data=data, mime=mime, source="original", ai=False)
                log.info("image attached item=%s source=original bytes=%d", item_id, len(data))
                return "original"
            except ImageError as exc:
                log.info("original image unavailable item=%s: %s", item_id, exc)

        # 2) og:image fallback for important items only (page HTML is never stored).
        if (
            settings.image_og_enabled
            and is_important(item, settings.image_og_min_score)
            and is_http_url(item.get("url"))
        ):
            og_url = await fetch_og_image(
                client,
                str(item["url"]),
                timeout=settings.image_og_timeout_seconds,
                max_bytes=settings.image_og_max_bytes,
                request_headers={"User-Agent": settings.user_agent},
            )
            if og_url:
                try:
                    data, mime = await download_image(
                        client,
                        og_url,
                        max_bytes=settings.image_max_bytes,
                        timeout=settings.image_download_timeout_seconds,
                    )
                    repo.set_image(item_id, data=data, mime=mime, source="og", ai=False)
                    log.info("image attached item=%s source=og bytes=%d", item_id, len(data))
                    return "og"
                except ImageError as exc:
                    log.info("og:image download unavailable item=%s: %s", item_id, exc)

    # 3) AI-generated image only when a provider key is configured and enabled.
    if settings.image_gen.enabled:
        try:
            raw, mime = await generate_image(settings.image_gen, build_image_prompt(item))
            if len(raw) > settings.image_max_bytes:
                raise ImageError("generated image too large")
            repo.set_image(item_id, data=raw, mime=mime, source="generated", ai=True)
            log.info("image attached item=%s source=generated bytes=%d", item_id, len(raw))
            return "generated"
        except ImageError as exc:
            log.info("generated image unavailable item=%s: %s", item_id, exc)

    return None
