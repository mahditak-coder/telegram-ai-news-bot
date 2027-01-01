"""URL/title normalisation and duplicate detection."""

from __future__ import annotations

import html
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Iterable, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "yclid", "oc", "ref", "ref_src", "ref_url",
    "igshid", "mc_cid", "mc_eid", "_ga", "_gl", "spm", "cmpid", "guccounter",
}

STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by",
    "from", "is", "are", "was", "were", "be", "as", "its", "it", "this", "that", "new",
    "after", "over", "into", "about", "how", "why", "what", "will", "has", "have",
    # Persian
    "و", "در", "به", "از", "که", "این", "آن", "با", "برای", "را", "تا", "بر", "یک",
    "می", "شود", "شد", "است", "هست", "های", "ها", "هم", "یا", "اما", "پس", "چه",
    "چرا", "چگونه", "بعد", "پیش", "روی", "بین", "شده", "کرد", "کند", "دارد", "دارند",
}

_ARABIC_MAP = str.maketrans({
    "ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ۀ": "ه",
    "أ": "ا", "إ": "ا", "آ": "ا", "ؤ": "و", "ئ": "ی",
    "٠": "0", "١": "1", "٢": "2", "٣": "3", "٤": "4", "٥": "5", "٦": "6", "٧": "7", "٨": "8", "٩": "9",
    "۰": "0", "۱": "1", "۲": "2", "۳": "3", "۴": "4", "۵": "5", "۶": "6", "۷": "7", "۸": "8", "۹": "9",
})

_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_NON_WORD = re.compile(r"[^\w\s]+", re.UNICODE)
_SPACES = re.compile(r"\s+")


def normalize_url(url: str) -> str:
    """Canonical URL: no tracking params, no fragment, sorted query, no trailing slash."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return url
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    if (scheme == "http" and host.endswith(":80")) or (scheme == "https" and host.endswith(":443")):
        host = host.rsplit(":", 1)[0]
    query_pairs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not (k.lower().startswith("utm_") or k.lower() in TRACKING_PARAMS)
    ]
    query_pairs.sort()
    path = re.sub(r"/{2,}", "/", parts.path or "/")
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")
    if not path:
        path = "/"
    return urlunsplit((scheme, host, path, urlencode(query_pairs), ""))


def normalize_title(title: str) -> str:
    """Normalise title text for comparisons (case, Arabic/Persian letters, punctuation)."""
    text = html.unescape(title or "")
    text = unicodedata.normalize("NFKC", text).translate(_ARABIC_MAP)
    text = _DIACRITICS.sub("", text)
    text = text.casefold()
    text = _NON_WORD.sub(" ", text)
    text = _SPACES.sub(" ", text).strip()
    return text


def normalize_match_text(text: str) -> str:
    """Like normalize_title but keeps ZWNJ as space for Persian keyword matching."""
    text = html.unescape(text or "").replace("\u200c", " ")
    return normalize_title(text)


def title_tokens(normalized_title: str) -> set[str]:
    return {t for t in normalized_title.split() if len(t) >= 2 and t not in STOPWORDS}


def title_similarity(a_norm: str, b_norm: str) -> float:
    """Similarity in [0, 1] from string ratio and token Jaccard overlap."""
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0
    ratio = SequenceMatcher(None, a_norm, b_norm).ratio()
    ta, tb = title_tokens(a_norm), title_tokens(b_norm)
    if ta and tb:
        jaccard = len(ta & tb) / len(ta | tb)
        # Containment helps when one title adds a short suffix/prefix.
        containment = len(ta & tb) / min(len(ta), len(tb))
        token_score = max(jaccard, containment * 0.9 if len(ta & tb) >= 3 else 0.0)
    else:
        token_score = 0.0
    return max(ratio, token_score)


def find_duplicate(
    canonical_url: str,
    title_norm: str,
    existing: Iterable[Mapping[str, Any]],
    threshold: float = 0.82,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """Find an existing item matching by URL, exact title, or similar title.

    Returns (matched_item, kind) where kind is 'url' | 'title' | 'similar' | None.
    """
    canonical_url = normalize_url(canonical_url)
    best: Mapping[str, Any] | None = None
    best_score = 0.0
    for item in existing:
        if canonical_url and item.get("canonical_url") == canonical_url:
            return item, "url"
    for item in existing:
        other_norm = str(item.get("title_norm") or normalize_title(str(item.get("title") or "")))
        if title_norm and other_norm == title_norm:
            return item, "title"
    if not title_norm:
        return None, None
    for item in existing:
        other_norm = str(item.get("title_norm") or normalize_title(str(item.get("title") or "")))
        score = title_similarity(title_norm, other_norm)
        if score >= threshold and score > best_score:
            best, best_score = item, score
    if best is not None:
        return best, "similar"
    return None, None


def passes_keyword_filter(title: str, summary: str, include: Iterable[str], exclude: Iterable[str]) -> bool:
    """For general feeds (IRNA/ISNA): keep items mentioning at least one tech keyword."""
    text = normalize_match_text(f"{title} {summary}")
    include_list = [normalize_match_text(k) for k in include if k]
    exclude_list = [normalize_match_text(k) for k in exclude if k]
    if any(k and k in text for k in exclude_list):
        return False
    if include_list:
        return any(k in text for k in include_list)
    return True


# ---------------------------------------------------------------------------
# Cross-language duplicate detection (English <-> Persian)
# ---------------------------------------------------------------------------
# Canonical entity ids and their aliases in English/Persian. Both sides are
# normalised with normalize_match_text before matching so ZWNJ/Arabic letters
# and punctuation do not matter.
_ENTITY_ALIASES_RAW: dict[str, tuple[str, ...]] = {
    "openai": ("openai", "open ai", "chatgpt", "اوپن‌ای‌آی", "اوپنای‌آی", "اوپنای", "اوپن ای آی"),
    "google": ("google", "alphabet", "گوگل", "آلفابت"),
    "microsoft": ("microsoft", "msft", "مایکروسافت"),
    "apple": ("apple", "اپل", "ایپل"),
    "meta": ("meta", "facebook", "متا", "فیسبوک", "فیس بوک"),
    "anthropic": ("anthropic", "آنتروپیک", "انتروپیک"),
    "samsung": ("samsung", "سامسونگ"),
    "nvidia": ("nvidia", "انویدیا", "انویدا"),
    "tesla": ("tesla", "تسلا"),
    "amazon": ("amazon", "aws", "آمازون"),
    "xai": ("xai", "x ai", "ایکس ای", "ایکسای"),
    "intel": ("intel", "اینتل"),
    "amd": ("amd", "ای ام دی", "ای‌ام‌دی"),
    "qualcomm": ("qualcomm", "کوالکام"),
    "huawei": ("huawei", "هواوی"),
    "xiaomi": ("xiaomi", "شیائومی"),
    "sony": ("sony", "سونی"),
    "ibm": ("ibm", "آی بی ام", "آی‌بی‌ام"),
    "oracle": ("oracle", "اوراکل"),
    "tsmc": ("tsmc", "تی اس ام سی", "تی‌اس‌ام‌سی"),
    "deepseek": ("deepseek", "دیپسیک", "دیپ سیک"),
    "mistral": ("mistral", "میسترال"),
    "perplexity": ("perplexity", "پرپلکسیتی"),
    "tiktok": ("tiktok", "تیک تاک", "تیک‌تاک"),
    "telegram": ("telegram", "تلگرام"),
    "whatsapp": ("whatsapp", "واتساپ", "واتس اپ"),
    "youtube": ("youtube", "یوتیوب"),
    "twitter": ("twitter", "توییتر"),
    "spacex": ("spacex", "اسپیس ایکس", "اسپیس‌ایکس"),
    "starlink": ("starlink", "استارلینک"),
    "instagram": ("instagram", "اینستاگرام"),
    "gpt": ("gpt", "chatgpt", "جی پی تی", "جی‌پی‌تی", "جیپیتی", "چت جی پی تی", "چت‌جی‌پی‌تی"),
    "gemini": ("gemini", "جمینای", "جمنای"),
    "claude": ("claude", "کلود"),
    "llama": ("llama", "لاما"),
    "grok": ("grok", "گروک"),
    "copilot": ("copilot", "کوپایلت", "کوپیلوت"),
    "iphone": ("iphone", "آیفون", "ایفون"),
    "android": ("android", "اندروید"),
    "windows": ("windows", "ویندوز"),
    "galaxy": ("galaxy", "گلکسی"),
    "pixel": ("pixel", "پیکسل"),
    "siri": ("siri", "سیری"),
    "alexa": ("alexa", "الکسا"),
    "snapchat": ("snapchat", "اسنپ چت"),
    # AI/dev tools and platforms (for same-event clustering across sources/languages)
    "github": ("github", "گیت‌هاب", "گیت هاب", "گیتهاب"),
    "gitlab": ("gitlab", "گیت‌لب", "گیت لب"),
    "codex": ("codex", "openai codex", "کدکس"),
    "claude_code": ("claude code", "claude-code", "کلود کد", "کلاد کد"),
    "cursor": ("cursor", "کرسر", "کرسر ide"),
    "windsurf": ("windsurf", "ویندسرف"),
    "opencode": ("opencode", "open code", "اوپن کد"),
    "cline": ("cline", "کلاین"),
    "aider": ("aider", "ایدر"),
    "openhands": ("openhands", "open hands", "اوپن هندز"),
    "lovable": ("lovable", "لاوبل", "لاوبابل"),
    "bolt": ("bolt.new", "bolt new", "بولت"),
    "replit": ("replit", "ریپلیت"),
    "v0": ("v0", "v0.dev", "وی صفر"),
    "flutterflow": ("flutterflow", "فلاترفلو", "فلاتر فلو"),
    "comfyui": ("comfyui", "comfy ui", "کامفی یو آی", "کامفی‌یو‌آی"),
    "elevenlabs": ("elevenlabs", "eleven labs", "الون لبز", "ایلون لبز"),
    "runway": ("runway", "ران‌وی", "ران وی"),
    "suno": ("suno", "سونو"),
    "huggingface": ("huggingface", "hugging face", "هاگینگ فیس", "هاگینگ‌فیس"),
    "langchain": ("langchain", "لنگ چین", "لنگ‌چین"),
    "crewai": ("crewai", "crew ai", "کرو ای آی"),
    "dify": ("dify", "دیفای"),
    "openwebui": ("open webui", "open-webui", "openwebui", "اوپن وب یو آی"),
    "n8n": ("n8n", "ان ایت ان"),
    "ollama": ("ollama", "اولاما", "الاما"),
    "nextjs": ("next.js", "nextjs", "نکست جی اس", "نکست‌جی‌اس"),
    "vercel": ("vercel", "ورسل"),
    "supabase": ("supabase", "سوپابیس", "سوپا بیس"),
    "figma": ("figma", "فیگما"),
    "shopify": ("shopify", "شاپیفای"),
    "woocommerce": ("woocommerce", "ووکامرس", "وو کامرس"),
    "wordpress": ("wordpress", "وردپرس"),
    "tailwind": ("tailwind", "تیلویند", "تیل‌ویند"),
    "prisma": ("prisma", "پریسما"),
    "cloudflare": ("cloudflare", "کلادفلر", "کلادفلر"),
    "docker": ("docker", "داکر"),
    "playwright": ("playwright", "پلی‌رایت", "پلی رایت"),
    "unity": ("unity", "یونیتی", "یونیتی"),
    "unreal": ("unreal engine", "unreal", "آنریل", "آنریل انجین"),
    "godot": ("godot", "گودو", "گادو"),
    "android_studio": ("android studio", "اندروید استودیو"),
    "flutter": ("flutter", "فلاتر"),
    "ios": ("ios", "آی‌او‌اس", "آی او اس"),
    "chrome": ("chrome", "کروم"),
}

_TOPIC_ALIASES_RAW: dict[str, tuple[str, ...]] = {
    "ai": ("ai", "artificial intelligence", "هوش مصنوعی", "هوشمصنوعی", "هوش‌مصنوعی"),
    "model": ("model", "models", "llm", "language model", "مدل", "مدل زبانی", "مدل زبانی بزرگ"),
    "chip": ("chip", "chips", "semiconductor", "تراشه", "نیمه رسانا", "نیمه‌رسانا"),
    "security": (
        "security", "cyber", "cybersecurity", "breach", "hack", "hacked", "vulnerability",
        "امنیت", "سایبری", "آسیب‌پذیری", "آسیب پذیری", "هک", "نفوذ", "نشت داده",
    ),
    "phone": ("phone", "smartphone", "mobile", "گوشی", "موبایل", "تلفن همراه"),
    "robot": ("robot", "robotics", "ربات", "رباتیک"),
    "cloud": ("cloud", "cloud computing", "ابر", "رایانش ابری"),
    "data": ("data", "داده", "دیتا"),
    "funding": ("funding", "investment", "invest", "سرمایه‌گذاری", "سرمایه گذاری", "جذب سرمایه"),
    "startup": ("startup", "startups", "استارتاپ", "استارت‌آپ", "استارت آپ"),
    "regulation": (
        "regulation", "law", "lawsuit", "court", "مقررات", "قانون", "دادگاه", "شکایت", "تنظیم‌گری", "تنظیم گری",
    ),
    "acquisition": ("acquisition", "acquire", "acquires", "buyout", "خرید", "ادغام", "مالکیت"),
    "satellite": ("satellite", "satellites", "space", "ماهواره", "فضا", "فضایی"),
    "ev": ("electric vehicle", "electric vehicles", "ev", "evs", "خودروی برقی", "خودرو برقی", "خودروی الکتریکی"),
    "launch": (
        "launch", "launches", "launched", "release", "releases", "released", "unveil", "unveils", "unveiled",
        "رونمایی", "معرفی", "عرضه", "منتشر", "انتشار",
    ),
    "update": ("update", "updates", "upgrade", "upgrades", "به‌روزرسانی", "به روزرسانی", "ارتقا"),
    "open_source": ("open source", "open-source", "متن باز", "اوپن سورس"),
    "earnings": ("earnings", "revenue", "profits", "درآمد", "سود", "فروش"),
    "layoff": ("layoff", "layoffs", "اخراج", "تعدیل نیرو"),
    "energy": ("energy", "battery", "batteries", "انرژی", "باتری"),
    "health": ("health", "medical", "سلامت", "پزشکی"),
    "developer": ("developer", "developers", "api", "توسعه‌دهنده", "توسعه دهنده", "برنامه‌نویس"),
    "image": ("image", "images", "photo", "vision", "تصویر", "عکس"),
    "video": ("video", "videos", "ویدیو", "ویدئو"),
    "search": ("search", "جستجو", "جست‌وجو", "جست و جو"),
    "education": ("education", "school", "university", "آموزش", "دانشگاه", "مدرسه"),
    "government": ("government", "federal", "دولت", "فدرال", "کنگره", "congress"),
    "agent": ("agent", "agents", "agentic", "ایجنت", "عامل هوشمند", "عامل‌های هوشمند"),
    "coding": ("coding", "programming", "code editor", "ide", "کدنویسی", "برنامه نویسی", "برنامه‌نویسی"),
    "design": ("design", "ui", "ux", "طراحی", "رابط کاربری"),
    "game": ("game", "games", "gaming", "بازی", "بازی‌سازی"),
    "audio": ("audio", "voice", "speech", "tts", "صدا", "صوتی", "گفتار"),
    "music": ("music", "song", "songs", "موسیقی", "آهنگ"),
}


def _normalize_alias(value: str) -> str:
    return normalize_match_text(value)


def _build_alias_tables() -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, str]]:
    ent_alias: dict[str, str] = {}
    ent_token: dict[str, str] = {}
    for canonical, aliases in _ENTITY_ALIASES_RAW.items():
        cid = f"ent:{canonical}"
        for alias in (canonical, *aliases):
            norm = _normalize_alias(alias)
            if not norm:
                continue
            ent_alias[norm] = cid
            if " " not in norm:
                ent_token[norm] = cid
    topic_alias: dict[str, str] = {}
    topic_token: dict[str, str] = {}
    for canonical, aliases in _TOPIC_ALIASES_RAW.items():
        cid = f"topic:{canonical}"
        for alias in aliases:
            norm = _normalize_alias(alias)
            if not norm:
                continue
            topic_alias[norm] = cid
            if " " not in norm:
                topic_token[norm] = cid
    return ent_alias, ent_token, topic_alias, topic_token


_ENT_ALIASES, _ENT_TOKENS, _TOPIC_ALIASES, _TOPIC_TOKENS = _build_alias_tables()
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:[-+._][A-Za-z0-9]+)*")


def _phrase_in_padded(padded: str, phrase: str) -> bool:
    if not phrase:
        return False
    if " " in phrase:
        return f" {phrase} " in padded
    if phrase.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", padded) is not None
    return f" {phrase} " in padded


def extract_cross_language_concepts(text: str) -> tuple[set[str], set[str]]:
    """Extract canonical entities and topic concepts from English or Persian text."""
    raw = str(text or "")
    normalized = normalize_match_text(raw)
    padded = f" {normalized} "
    entities: set[str] = set()
    topics: set[str] = set()

    for phrase, cid in _ENT_ALIASES.items():
        if _phrase_in_padded(padded, phrase):
            entities.add(cid)
    for phrase, cid in _TOPIC_ALIASES.items():
        if _phrase_in_padded(padded, phrase):
            topics.add(cid)

    # Proper nouns / product names written in Latin anywhere in the text
    # (e.g. "OpenAI" in an English title or "GPT-5" in a Persian title).
    for match in _LATIN_WORD_RE.finditer(raw):
        token = match.group(0)
        if not (any(ch.isupper() for ch in token[1:]) or any(ch.isdigit() for ch in token)):
            continue
        for part in normalized_part_tokens(token):
            if len(part) < 2 or part in STOPWORDS:
                continue
            if part in _ENT_TOKENS:
                entities.add(_ENT_TOKENS[part])
            elif part in _TOPIC_TOKENS:
                topics.add(_TOPIC_TOKENS[part])
            elif part.isdigit():
                continue
            elif len(part) >= 3:
                entities.add(f"ent:{part}")
    return entities, topics


def normalized_part_tokens(token: str) -> list[str]:
    return [t for t in normalize_match_text(token).split() if t]


def cross_language_shared(
    new_language: str, new_title: str, new_summary: str,
    other_language: str, other_title: str, other_summary: str,
) -> tuple[set[str], set[str]]:
    """Shared entity/topic concepts between two items in different languages."""
    if not new_language or not other_language or new_language == other_language:
        return set(), set()
    new_ent, new_top = extract_cross_language_concepts(f"{new_title}\n{new_summary[:600]}")
    other_ent, other_top = extract_cross_language_concepts(f"{other_title}\n{other_summary[:600]}")
    return new_ent & other_ent, new_top & other_top


def find_cross_language_duplicate(
    language: str,
    title: str,
    summary: str,
    existing: Iterable[Mapping[str, Any]],
    day_start_ts: int,
    *,
    min_entities: int = 2,
    min_shared: int = 3,
) -> tuple[Mapping[str, Any] | None, dict[str, Any]]:
    """Match a new item with today's item from another language source.

    A match requires either at least two shared company/product entities, or at
    least three shared concepts (with at least one entity, or three shared topics).
    Returns (matched_item, info) where info contains the shared concepts.
    """
    new_ent, new_top = extract_cross_language_concepts(f"{title}\n{str(summary or '')[:600]}")
    best: Mapping[str, Any] | None = None
    best_info: dict[str, Any] = {}
    best_key = (0, 0)
    if not new_ent and not new_top:
        return None, {}
    for item in existing:
        other_lang = str(item.get("language") or "")
        if not other_lang or other_lang == language:
            continue
        ts = int(item.get("fetched_at") or item.get("created_at") or 0)
        if ts < day_start_ts:
            continue
        other_ent, other_top = extract_cross_language_concepts(
            f"{item.get('title') or ''}\n{str(item.get('summary') or '')[:600]}"
        )
        shared_ent = new_ent & other_ent
        shared_top = new_top & other_top
        total = len(shared_ent) + len(shared_top)
        is_dup = (
            len(shared_ent) >= min_entities
            or (len(shared_ent) >= 1 and total >= min_shared)
            or len(shared_top) >= 3
        )
        if not is_dup:
            continue
        key = (len(shared_ent), total)
        if key > best_key:
            best = item
            best_key = key
            best_info = {
                "shared_entities": sorted(shared_ent),
                "shared_topics": sorted(shared_top),
                "total": total,
            }
    return best, best_info
