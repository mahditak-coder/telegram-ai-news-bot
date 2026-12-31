"""Building Telegram post/card text and enforcing caption/text length limits."""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

AI_IMAGE_LABEL = "🤖 تصویر ساخته‌شده با هوش مصنوعی"
UNVERIFIED_LABEL = "⚠️ تأییدنشده (منبع با اعتبار پایین)"


@dataclass
class Delivery:
    mode: str          # "photo" or "text"
    html: str
    plain: str
    length: int
    has_photo: bool


def esc(text: Any) -> str:
    return html.escape(str(text or ""), quote=False)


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


def footer_plain(item: Mapping[str, Any], sources: Iterable[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    names = _source_names(item, sources)
    if names:
        lines.append("📌 منبع: " + "، ".join(names))
    if item.get("unverified"):
        lines.append(UNVERIFIED_LABEL)
    if item.get("ai_image"):
        lines.append(AI_IMAGE_LABEL)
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


def _title_body(item: Mapping[str, Any]) -> tuple[str, str]:
    title = str(item.get("title_fa") or item.get("title") or "").strip()
    body = str(item.get("body_fa") or "").strip()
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
    return "\n\n".join(parts)


def format_post(
    item: Mapping[str, Any],
    sources: Iterable[Mapping[str, Any]] = (),
    *,
    photo_caption_limit: int = 1024,
    text_limit: int = 4096,
) -> Delivery:
    """Return the post ready to send.

    Rule: with a photo the caption must fit ``photo_caption_limit`` (Telegram 1024).
    If the text is longer, the post is sent without the photo (up to ``text_limit``).
    """
    sources = list(sources)
    title, body = _title_body(item)
    footers = footer_plain(item, sources)
    has_photo = bool(item.get("image_bytes"))

    plain = _assemble_plain(title, body, footers)
    if len(plain) > text_limit:
        # Shrink the body so the full post fits the text limit.
        foot_text = "\n\n" + "\n".join(footers) if footers else ""
        reserve = len(title) + len(foot_text) + 6  # separators + ellipsis
        body = _truncate_to_fit(body, max(0, text_limit - reserve))
        plain = _assemble_plain(title, body, footers)
        while len(plain) > text_limit and len(body) > 0:
            body = _truncate_to_fit(body, len(body) - max(1, len(plain) - text_limit))
            plain = _assemble_plain(title, body, footers)

    mode = "photo" if (has_photo and len(plain) <= photo_caption_limit) else "text"
    html_text = _assemble_html(title, body, footers)
    return Delivery(mode=mode, html=html_text, plain=plain, length=len(plain), has_photo=has_photo)


def format_card(
    item: Mapping[str, Any],
    sources: Iterable[Mapping[str, Any]] = (),
    *,
    text_limit: int = 4096,
    extra_header: str = "",
) -> str:
    """Plain-text review card shown to the admin (Telegram text message)."""
    title, body = _title_body(item)
    footers = footer_plain(item, sources)
    header_lines = []
    score = item.get("score")
    score_txt = f"{float(score):.1f}" if score is not None else "—"
    flags = []
    if item.get("urgent"):
        flags.append("🚨 فوری")
    if item.get("stale"):
        flags.append("⏳ کهنه")
    flag_txt = (" | " + " ".join(flags)) if flags else ""
    header_lines.append(
        f"🆕 خبر #{item.get('id')} | امتیاز: {score_txt}{flag_txt} | نسخه: {item.get('version', 1)}"
    )
    if item.get("image_bytes"):
        img = "تصویر ساخته‌شده با AI" if item.get("ai_image") else "عکس اصلی"
        header_lines.append(f"🖼 {img} ضمیمه می‌شود")
    header_lines.append("➖➖➖➖➖➖➖➖")
    header = "\n".join(header_lines)
    card = header + "\n" + _assemble_plain(title, body, footers)
    if extra_header:
        card = extra_header + "\n" + card
    if len(card) > text_limit:
        reserve = len(header) + 2 + (len(extra_header) + 1 if extra_header else 0)
        body = _truncate_to_fit(body, max(0, len(body) - (len(card) - text_limit)))
        card = (extra_header + "\n" if extra_header else "") + header + "\n" + _assemble_plain(title, body, footers)
        # Hard cap (never exceed Telegram's limit).
        if len(card) > text_limit:
            card = card[: text_limit - 1].rstrip() + "…"
    return card
