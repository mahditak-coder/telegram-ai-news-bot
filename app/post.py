"""Building Telegram post/card text and enforcing caption/text length limits."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

from .config import DEFAULT_CHANNEL_HANDLE
from .timeutil import format_local

AI_IMAGE_LABEL = "🤖 تصویر ساخته‌شده با هوش مصنوعی"
UNVERIFIED_LABEL = "⚠️ تأییدنشده"
CARD_SEPARATOR = "┈┈┈┈┈┈┈┈┈┈┈┈┈┈"

_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


@dataclass
class Delivery:
    mode: str          # "photo" or "text"
    html: str
    plain: str
    length: int
    has_photo: bool


def esc(text: Any) -> str:
    return html.escape(str(text or ""), quote=False)


def esc_attr(text: Any) -> str:
    return html.escape(str(text or ""), quote=True)


def fa_digits(value: Any) -> str:
    return str(value if value is not None else "").translate(_FA_DIGITS)


def is_http_url(value: Any) -> bool:
    """Only absolute http/https links are ever rendered/submitted."""
    try:
        parts = urlsplit(str(value or "").strip())
    except ValueError:
        return False
    return parts.scheme.lower() in ("http", "https") and bool(parts.netloc)


def _source_names(item: Mapping[str, Any], sources: Iterable[Mapping[str, Any]]) -> list[str]:
    names: list[str] = []
    main = str(item.get("source_name") or "").strip()
    if main:
        names.append(main)
    for s in sources:
        name = str(s.get("source_name") or "").strip()
        if name and name not in names and s.get("source_id") != item.get("source_id"):
            names.append(name)
    return names


def _normalize_handle(channel_handle: Any) -> str:
    text = str(channel_handle or "").strip()
    if text and not text.startswith("@"):
        text = "@" + text
    return text


def footer_plain(
    item: Mapping[str, Any],
    *,
    channel_handle: str = DEFAULT_CHANNEL_HANDLE,
) -> list[str]:
    """Footer for public channel posts.

    Deliberately contains no news-source names or photo credits: the public
    template is minimal (optional safety labels, separator, channel handle).
    Source names stay visible only on the private admin review card.
    """
    lines: list[str] = []
    if item.get("unverified"):
        lines.append(UNVERIFIED_LABEL)
    if item.get("ai_image"):
        lines.append(AI_IMAGE_LABEL)
    handle = _normalize_handle(channel_handle)
    if handle:
        if lines:
            lines.append("")
        lines.append(CARD_SEPARATOR)
        lines.append(f"📡 {handle}")
    return lines


def _truncate_to_fit(text: str, max_len: int) -> str:
    if max_len <= 0:
        return ""
    if len(text) <= max_len:
        return text
    if max_len == 1:
        return "…"
    cut = text[: max_len - 1]
    # Prefer cutting at a sentence or word boundary.
    for sep in (". ", "! ", "? ", "؟ ", "؛ ", "\n", " "):
        idx = cut.rfind(sep)
        if idx >= int(len(cut) * 0.6):
            cut = cut[: idx + (1 if sep in (". ", "! ", "? ", "؟ ", "؛ ") else 0)]
            break
    return cut.rstrip() + "…"


def normalize_paragraphs_text(text: Any) -> str:
    """Canonical paragraph form shared by public posts and admin review cards.

    Blank lines delimit paragraphs; soft line wraps inside a paragraph fold into
    a single space so wrapped model/admin text does not become extra paragraphs.
    """
    raw = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    blocks = re.split(r"\n[ \t]*\n(?:[ \t]*\n)*", raw)
    parts: list[str] = []
    for block in blocks:
        part = " ".join(p.strip() for p in block.split("\n") if p.strip())
        if part:
            parts.append(part)
    return "\n\n".join(parts)


def _title_body(item: Mapping[str, Any]) -> tuple[str, str]:
    title = str(item.get("title_fa") or item.get("title") or "").strip()
    body = normalize_paragraphs_text(item.get("body_fa") or "")
    return title, body


def _assemble_plain(title: str, body: str, footers: list[str]) -> str:
    parts = [title]
    if body:
        parts.append(body)
    if footers:
        parts.append("\n".join(footers))
    return "\n\n".join(p for p in parts if p)


def _assemble_html(title: str, body: str, footers: list[str]) -> str:
    parts = [f"<b>{esc(title)}</b>"]
    if body:
        parts.append(esc(body))
    if footers:
        parts.append(esc("\n".join(footers)))
    return "\n\n".join(p for p in parts if p)


def format_post(
    item: Mapping[str, Any],
    sources: Iterable[Mapping[str, Any]] = (),
    *,
    photo_caption_limit: int = 1024,
    text_limit: int = 4096,
    channel_handle: str = DEFAULT_CHANNEL_HANDLE,
) -> Delivery:
    """Return the public channel post ready to send.

    The public template is minimal: bold title, body, optional safety labels,
    a separator and the channel handle. ``sources`` and source names are never
    rendered in public posts (they remain available on the admin review card).

    Rule: with a photo the caption must fit ``photo_caption_limit`` (Telegram 1024).
    If the text is longer, the post is sent without the photo (up to ``text_limit``).
    """
    del sources  # accepted for call-site compatibility; never rendered publicly
    title, body = _title_body(item)
    has_photo = bool(item.get("image_bytes"))

    footers = footer_plain(item, channel_handle=channel_handle)
    plain = _assemble_plain(title, body, footers)
    mode = "photo" if (has_photo and len(plain) <= photo_caption_limit) else "text"

    if len(plain) > text_limit:
        # Shrink the body so the full post fits the text limit.
        foot_text = "\n\n" + "\n".join(footers) if footers else ""
        reserve = len(title) + len(foot_text) + 6  # separators + ellipsis
        body = _truncate_to_fit(body, max(0, text_limit - reserve))
        plain = _assemble_plain(title, body, footers)
        while len(plain) > text_limit and len(body) > 0:
            body = _truncate_to_fit(body, len(body) - max(1, len(plain) - text_limit))
            plain = _assemble_plain(title, body, footers)

    html_text = _assemble_html(title, body, footers)
    return Delivery(mode=mode, html=html_text, plain=plain, length=len(plain), has_photo=has_photo)


def _paragraphs_html(body: str) -> str:
    """Escape body text and put a blank line between paragraphs."""
    raw_parts = [p.strip() for p in re.split(r"\n+", body or "") if p.strip()]
    return "\n\n".join(esc(p) for p in raw_parts)


def _score_text(score: Any) -> str:
    if score is None:
        return "—"
    try:
        value = float(score)
    except (TypeError, ValueError):
        return "—"
    text = f"{value:.1f}".rstrip("0").rstrip(".")
    return fa_digits(text)


def format_card(
    item: Mapping[str, Any],
    sources: Iterable[Mapping[str, Any]] = (),
    *,
    text_limit: int = 4096,
    extra_header: str = "",
    timezone: str = "Asia/Tehran",
) -> str:
    """HTML review card shown to the admin (parsed with parse_mode='HTML').

    Every dynamic value is escaped; the source link is rendered only for http/https URLs.
    """
    sources = list(sources)
    names = _source_names(item, sources)
    title_raw, body_raw = _title_body(item)

    plain_header = extra_header.strip() if extra_header else "📝 پیش‌نویس خبر"
    header_html = esc(plain_header) if extra_header else "📝 <b>پیش‌نویس خبر</b>"
    badges: list[str] = []
    if item.get("urgent"):
        badges.append("🔴 فوری")
    if item.get("stale"):
        badges.append("⏳ کهنه")
    if badges:
        header_html += "  ·  " + "  ·  ".join(badges)
        plain_header += "  ·  " + "  ·  ".join(badges)
    link_url = str(item.get("url") or "").strip()
    if not is_http_url(link_url):
        link_url = ""

    score_line = f"⭐ امتیاز: {_score_text(item.get('score'))} از ۱۰"
    id_line = f"🆔 خبر #{fa_digits(item.get('id', ''))}"
    source_line = f"🏷 منبع: {esc('، '.join(names))}" if names else "🏷 منبع: —"
    time_line = ""
    try:
        published_ts = int(item.get("published_at") or 0)
    except (TypeError, ValueError):
        published_ts = 0
    if published_ts > 0:
        time_line = f"🕒 زمان خبر: {fa_digits(format_local(published_ts, timezone))}"

    def render(title_text: str, body_text: str, *, include_link: bool = True) -> str:
        parts: list[str] = [header_html]
        title_html = f"<b>{esc(title_text)}</b>" if title_text else ""
        if title_html:
            parts.append(title_html)
        body_html = _paragraphs_html(body_text)
        if body_html:
            parts.append(body_html)
        footer_lines = [CARD_SEPARATOR, source_line]
        if time_line:
            footer_lines.append(time_line)
        if include_link and link_url:
            footer_lines.append(f'🔗 <a href="{esc_attr(link_url)}">لینک خبر اصلی</a>')
        footer_lines.append(f"{score_line}  ·  {id_line}")
        parts.append("\n".join(footer_lines))
        return "\n\n".join(parts)

    card = render(title_raw, body_raw)
    if len(card) > text_limit:
        # Shrink the raw body/title text (never slice rendered HTML) until it fits.
        body_text = body_raw
        while len(card) > text_limit and body_text:
            excess = len(card) - text_limit
            new_len = max(0, len(body_text) - max(8, excess + 8))
            cut = _truncate_to_fit(body_text, new_len)
            if cut == body_text:
                break
            body_text = cut
            card = render(title_raw, body_text)
        title_text = title_raw
        while len(card) > text_limit and title_text:
            excess = len(card) - text_limit
            title_text = _truncate_to_fit(title_text, max(0, len(title_text) - max(8, excess + 8)))
            card = render(title_text, body_text)
        if len(card) > text_limit:
            card = render("", body_text, include_link=False)
        if len(card) > text_limit:
            # Extremely defensive fallback: plain escaped text (no tags can be broken).
            plain_fallback = (
                f"{plain_header}\n\n{title_text}\n\n{body_text}\n\n"
                f"{'، '.join(names)}\n{score_line}\n{id_line}"
            )
            card = esc(plain_fallback[:text_limit])
    return card
