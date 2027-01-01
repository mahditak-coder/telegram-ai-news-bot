"""Building Telegram post/card text and enforcing caption/text length limits."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping
from urllib.parse import urlsplit

from .config import DEFAULT_CHANNEL_HANDLE
from .timeutil import format_local

UNVERIFIED_LABEL = "⚠️ تأییدنشده"
CARD_SEPARATOR = "┈┈┈┈┈┈ ✨ ┈┈┈┈┈┈"
DEFAULT_TOPIC_EMOJI = "📰"
DEFAULT_HASHTAG = "#فناوری"
REMOVED_LOW_SCORE_HEADER = "🗑 حذف‌شده به‌خاطر امتیاز پایین"

_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_EMOJI_RE = re.compile(
    "[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF]"
)


@dataclass(frozen=True)
class _TopicRule:
    key: str
    emoji: str
    hashtag: str
    pattern: re.Pattern[str]


# Order matters for ties: security first (so a breach story that also mentions
# AI is tagged as security), then other concrete topics, then AI and Iran.
_TOPIC_RULES: tuple[_TopicRule, ...] = (
    _TopicRule(
        "security", "🔐", "#امنیت_سایبری",
        re.compile(
            r"امنیت|آسیب[\u200c ]?پذیر|نشت|هک|حمله|بدافزار|فیشینگ|رمزنگاری|رمز عبور|"
            r"(?<![a-z0-9])(?:security|vulnerab\w*|breach\w*|leak\w*|hack\w*|malware|"
            r"ransomware|phishing|cyber\w*|cve)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "robotics", "🦾", "#رباتیک",
        re.compile(
            r"ربات|هیومانوئید|"
            r"(?<![a-z0-9])(?:robot\w*|humanoid\w*|optimus)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "mobile", "📱", "#موبایل",
        re.compile(
            r"موبایل|گوشی|اندروید|آیفون|آی[\u200c ]?او[\u200c ]?اس|گلکسی|سامسونگ|"
            r"(?<![a-z0-9])(?:iphone|android|galaxy|samsung|pixel|ios)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "hardware", "⚙️", "#سخت‌افزار",
        re.compile(
            r"سخت[\u200c ]?افزار|تراشه|پردازنده|کارت گرافیک|لپ[\u200c ]?تاپ|رایانه|"
            r"(?<![a-z0-9])(?:chip\w*|gpu\w*|cpu\w*|nvidia|amd|intel|laptop\w*|"
            r"semiconductor\w*|hardware)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "open_source", "🧩", "#متن‌باز",
        re.compile(
            r"متن[\u200c ]?باز|لایسنس|"
            r"(?<![a-z0-9])(?:open[\s-]?source|github|gitlab|deer-flow)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "research", "🔬", "#پژوهش",
        re.compile(
            r"پژوهش|تحقیق|مطالعه|دانشگاه|دانشمند|آزمایشگاه|"
            r"(?<![a-z0-9])(?:research\w*|study|studies|scientist\w*|university|paper\w*|"
            r"arxiv|benchmark\w*)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "business", "📈", "#کسب‌وکار",
        re.compile(
            r"استارتاپ|سرمایه[\u200c ]?گذاری|خرید|ادغام|بازار|درآمد|سود|میلیون|میلیارد|"
            r"(?<![a-z0-9])(?:startup\w*|funding|acquisition\w*|revenue|ipo|valuation|"
            r"billion|million)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "gaming", "🎮", "#بازی",
        re.compile(
            r"بازی|گیم|پلی[\u200c ]?استیشن|ایکس[\u200c ]?باکس|"
            r"(?<![a-z0-9])(?:gaming|playstation|xbox|nintendo|steam|game\w*)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "video", "🎬", "#ویدیو",
        re.compile(
            r"ویدیو|فیلم|دوربین|سینمایی|تصویربرداری|"
            r"(?<![a-z0-9])(?:video\w*|camera\w*|cinema\w*|film\w*)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "ai", "🤖", "#هوش_مصنوعی",
        re.compile(
            r"هوش مصنوعی|مدل|ایجنت|عامل هوشمند|یادگیری ماشین|شبکه عصبی|"
            r"چت[\u200c ]?بات|اوپن[\u200c ]?ای[\u200c ]?آی|"
            r"(?<![a-z0-9])(?:ai|artificial intelligence|llm|gpt\w*|chatgpt|openai|"
            r"anthropic|claude|gemini|copilot|agent\w*|machine learning|ollama)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
    _TopicRule(
        "iran", "🇮🇷", "#ایران",
        re.compile(
            r"ایران|ایرانی|تهران|"
            r"(?<![a-z0-9])(?:iran\w*|tehran)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
)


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


def _public_link_url(item: Mapping[str, Any]) -> str:
    url = str(item.get("url") or "").strip()
    return url if is_http_url(url) else ""


def _public_footer(
    item: Mapping[str, Any],
    *,
    channel_handle: str = DEFAULT_CHANNEL_HANDLE,
) -> tuple[list[str], list[str]]:
    """Build matching plain and HTML footers for public channel posts.

    The public footer keeps news-source names, photo credits and AI-image
    labels hidden. It may include one compact, clickable word ("منبع") that
    opens the original article when the item has a valid http/https URL.
    """
    plain: list[str] = []
    rendered: list[str] = []
    if item.get("unverified"):
        plain.append(UNVERIFIED_LABEL)
        rendered.append(esc(UNVERIFIED_LABEL))

    link_url = _public_link_url(item)
    handle = _normalize_handle(channel_handle)
    block_plain: list[str] = []
    block_html: list[str] = []
    if link_url:
        block_plain.append("🔗 منبع")
        block_html.append(f'🔗 <a href="{esc_attr(link_url)}">منبع</a>')
    if handle:
        block_plain.append(f"📡 {handle}")
        block_html.append(f"📡 {esc(handle)}")

    if block_plain:
        if plain:
            plain.append("")
            rendered.append("")
        plain.append(CARD_SEPARATOR)
        rendered.append(esc(CARD_SEPARATOR))
        plain.extend(block_plain)
        rendered.extend(block_html)
    return plain, rendered


def footer_plain(
    item: Mapping[str, Any],
    *,
    channel_handle: str = DEFAULT_CHANNEL_HANDLE,
) -> list[str]:
    """Plain footer for public channel posts (the HTML form is built alongside)."""
    plain, _ = _public_footer(item, channel_handle=channel_handle)
    return plain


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


def _matched_topics(
    item: Mapping[str, Any], title: str, body: str
) -> list[_TopicRule]:
    scored: list[tuple[int, int, _TopicRule]] = []
    for index, rule in enumerate(_TOPIC_RULES):
        score = (
            sum(1 for _ in rule.pattern.finditer(title)) * 3
            + sum(1 for _ in rule.pattern.finditer(body))
        )
        if rule.key == "iran" and str(item.get("category") or "").lower() == "iran":
            score += 1
        if score > 0:
            scored.append((score, -index, rule))
    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    return [rule for _, _, rule in scored[:2]]


def _hashtag_line(item: Mapping[str, Any], title: str, body: str) -> str:
    topics = _matched_topics(item, title, body)
    if not topics:
        return DEFAULT_HASHTAG
    return " ".join(topic.hashtag for topic in topics)


def topic_keys(item: Mapping[str, Any]) -> list[str]:
    """Matched topic keys for an item (used by hashtags and image scene fallback)."""
    title, body = _title_body(item)
    return [rule.key for rule in _matched_topics(item, title, body)]


def _title_body(item: Mapping[str, Any]) -> tuple[str, str]:
    raw_title = str(item.get("title_fa") or item.get("title") or "").strip()
    body = normalize_paragraphs_text(item.get("body_fa") or "")
    title = raw_title
    if raw_title and not _EMOJI_RE.search(raw_title):
        topics = _matched_topics(item, raw_title, body)
        emoji = topics[0].emoji if topics else DEFAULT_TOPIC_EMOJI
        title = f"{emoji} {raw_title}"
    return title, body


def _body_html(body: str) -> str:
    """Render body paragraphs as Telegram HTML; first paragraph is a summary quote."""
    paragraphs = [p for p in normalize_paragraphs_text(body).split("\n\n") if p.strip()]
    if not paragraphs:
        return ""
    rendered = [f"<blockquote>{esc(paragraphs[0])}</blockquote>"]
    rendered.extend(esc(p) for p in paragraphs[1:])
    return "\n\n".join(rendered)


def _assemble_plain(title: str, body: str, hashtags: str, footers: list[str]) -> str:
    parts = [title]
    if body:
        parts.append(body)
    if hashtags:
        parts.append(hashtags)
    if footers:
        parts.append("\n".join(footers))
    return "\n\n".join(p for p in parts if p)


def _assemble_html(title: str, body: str, hashtags: str, footers: list[str]) -> str:
    """Assemble HTML; footer lines are pre-escaped and may contain safe anchors."""
    parts = [f"<b>{esc(title)}</b>"]
    body_html = _body_html(body)
    if body_html:
        parts.append(body_html)
    if hashtags:
        parts.append(esc(hashtags))
    if footers:
        parts.append("\n".join(footers))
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

    The public template is rich but clean: bold title with a topic emoji,
    summary paragraph in a blockquote, remaining paragraphs, 1-2 topic
    hashtags, optional safety labels, a decorated separator, an optional
    compact clickable "منبع" link to the original article and the channel
    handle. News-source names are never rendered in public posts (they remain
    available on the admin review card).

    Rule: with a photo the caption must fit ``photo_caption_limit`` (Telegram 1024).
    If the text is longer, the post is sent without the photo (up to ``text_limit``).
    """
    del sources  # accepted for call-site compatibility; never rendered publicly
    title, body = _title_body(item)
    hashtags = _hashtag_line(item, title, body)
    # Public posts only ever attach generated illustrations, never feed/og photos.
    has_photo = (
        bool(item.get("image_bytes"))
        and bool(item.get("ai_image"))
        and item.get("image_source") == "generated"
    )

    footers, footers_html = _public_footer(item, channel_handle=channel_handle)
    plain = _assemble_plain(title, body, hashtags, footers)
    mode = "photo" if (has_photo and len(plain) <= photo_caption_limit) else "text"

    if len(plain) > text_limit:
        # Shrink the body so the full post fits the text limit.
        foot_text = "\n\n" + "\n".join(footers) if footers else ""
        tags_text = "\n\n" + hashtags if hashtags else ""
        reserve = len(title) + len(tags_text) + len(foot_text) + 6  # separators + ellipsis
        body = _truncate_to_fit(body, max(0, text_limit - reserve))
        plain = _assemble_plain(title, body, hashtags, footers)
        while len(plain) > text_limit and len(body) > 0:
            body = _truncate_to_fit(body, len(body) - max(1, len(plain) - text_limit))
            plain = _assemble_plain(title, body, hashtags, footers)

    html_text = _assemble_html(title, body, hashtags, footers_html)
    return Delivery(mode=mode, html=html_text, plain=plain, length=len(plain), has_photo=has_photo)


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
    hashtags = _hashtag_line(item, title_raw, body_raw)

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
        body_html = _body_html(body_text)
        if body_html:
            parts.append(body_html)
        if hashtags:
            parts.append(esc(hashtags))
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
