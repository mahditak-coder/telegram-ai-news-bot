from __future__ import annotations

from app.post import CARD_SEPARATOR, format_card, format_post


def make_item(**over):
    item = {
        "id": 7,
        "source_id": "techcrunch",
        "source_name": "TechCrunch",
        "title": "OpenAI launches new model",
        "title_fa": "اوپن‌ای‌آی مدل تازه‌ای معرفی کرد",
        "body_fa": "اوپن‌ای‌آی از یک مدل جدید رونمایی کرد که سریع‌تر از نسخهٔ قبل است.",
        "summary": "OpenAI launched a new model.",
        "url": "https://techcrunch.com/news/openai-model?utm_source=x&a=1",
        "score": 8.5,
        "urgent": False,
        "stale": False,
        "unverified": False,
        "ai_image": True,
        "image_source": "generated",
        "image_bytes": b"fake-image-bytes",
        "version": 1,
    }
    item.update(over)
    return item


SOURCES = [
    {"source_id": "theverge", "source_name": "The Verge", "url": "https://theverge.com/x", "title": "t"},
]


def test_short_post_with_photo_fits_caption_limit():
    item = make_item()
    d = format_post(item, SOURCES)
    assert d.mode == "photo"
    assert d.has_photo is True
    assert d.length == len(d.plain) <= 1024
    assert "<b>" in d.html and "</b>" in d.html
    # Rich public template: emoji title, summary quote, hashtags, separator, handle.
    assert d.plain.startswith("🤖 اوپن‌ای‌آی مدل تازه‌ای معرفی کرد\n\n")
    assert "<blockquote>" in d.html and "</blockquote>" in d.html
    assert "#هوش_مصنوعی" in d.plain
    assert CARD_SEPARATOR in d.plain and "✨" in CARD_SEPARATOR
    assert d.plain.endswith("📡 @DigiVerc")
    # No news-source names or legacy source/photo-credit lines in public posts.
    assert "TechCrunch" not in d.plain and "The Verge" not in d.plain
    assert "TechCrunch" not in d.html and "The Verge" not in d.html
    assert "📌 منبع" not in d.plain and "📷 عکس" not in d.plain
    assert "تصویر ساخته‌شده با هوش مصنوعی" not in d.plain
    # The long original URL stays hidden behind one compact clickable word.
    assert f"{CARD_SEPARATOR}\n🔗 منبع\n📡 @DigiVerc" in d.plain
    assert "https://techcrunch.com" not in d.plain
    assert (
        '<a href="https://techcrunch.com/news/openai-model?utm_source=x&amp;a=1">منبع</a>'
        in d.html
    )


def test_text_longer_than_1024_is_sent_without_photo():
    item = make_item(body_fa="این یک جملهٔ خبری است. " * 60)  # ~1380 chars
    d = format_post(item, SOURCES)
    assert d.has_photo is True
    assert d.mode == "text"
    assert 1024 < d.length <= 4096
    assert "TechCrunch" not in d.plain and "The Verge" not in d.plain
    assert d.plain.endswith("📡 @DigiVerc")


def test_exactly_1024_still_uses_photo_and_one_more_switches_to_text():
    base = format_post(make_item(body_fa=""), SOURCES)
    assert base.mode == "photo"
    assert base.plain.endswith("📡 @DigiVerc")
    # Build a body that makes the total plain text exactly 1024 characters.
    # A non-empty body adds a blank-line separator ("\n\n") between title and body.
    filler_needed = 1024 - base.length - 2
    item = make_item(body_fa="ا" * filler_needed)
    d = format_post(item, SOURCES)
    assert d.length == 1024
    assert d.mode == "photo"
    assert "📡 @DigiVerc" in d.plain

    item2 = make_item(body_fa="ا" * (filler_needed + 1))
    d2 = format_post(item2, SOURCES)
    assert d2.mode == "text"
    assert d2.has_photo is True
    assert "📷 عکس" not in d2.plain and "📌 منبع" not in d2.plain
    assert d2.length <= 4096
    assert d2.plain.endswith("📡 @DigiVerc")


def test_very_long_text_is_truncated_to_4096_and_keeps_channel_footer():
    item = make_item(body_fa="این یک متن بسیار طولانی برای آزمایش محدودیت تلگرام است. " * 150)
    d = format_post(item, SOURCES)
    assert d.mode == "text"
    assert d.length <= 4096
    assert d.plain.endswith("📡 @DigiVerc")
    assert "…" in d.plain
    assert "TechCrunch" not in d.plain and "The Verge" not in d.plain
    assert "📌 منبع" not in d.plain
    # HTML must be valid-ish and escaped.
    assert "<b>" in d.html and d.html.count("<b>") == 1


def test_without_image_short_text_is_sent_as_text():
    d = format_post(make_item(image_bytes=None), SOURCES)
    assert d.mode == "text"
    assert d.has_photo is False
    assert "📡 @DigiVerc" in d.plain


def test_ai_image_has_no_public_label_and_unverified_label_and_escaping_work():
    item = make_item(ai_image=True, unverified=True, title_fa="عنوان <خطرناک> & تست", body_fa="متن با <b> تگ")
    d = format_post(item, [])
    assert "🤖 تصویر ساخته‌شده با هوش مصنوعی" not in d.plain
    assert "تصویر ساخته‌شده با هوش مصنوعی" not in d.plain
    assert "⚠️ تأییدنشده" in d.plain
    assert "TechCrunch" not in d.plain
    assert "&lt;خطرناک&gt;" in d.html
    assert "&amp;" in d.html
    assert "<b> تگ" not in d.html
    assert d.plain.endswith("📡 @DigiVerc")


def test_source_or_og_images_are_never_used_in_public_posts():
    for source in ("original", "og", None):
        item = make_item(image_bytes=b"source-image", ai_image=False, image_source=source)
        d = format_post(item, SOURCES)
        assert d.mode == "text" and d.has_photo is False
        assert "<b>" in d.html

    # Even a row with ai_image set but no bytes falls back to text.
    no_bytes = make_item(image_bytes=None, ai_image=True, image_source="generated")
    assert format_post(no_bytes, SOURCES).mode == "text"

    # A mismatched ai_image flag on a legacy source image is still never published.
    mismatch = make_item(image_bytes=b"legacy", ai_image=True, image_source="original")
    assert format_post(mismatch, SOURCES).mode == "text"


def test_channel_handle_is_configurable_normalized_and_html_escaped():
    d = format_post(make_item(image_bytes=None), SOURCES, channel_handle="Digi<Ver>&c")
    assert d.plain.endswith("📡 @Digi<Ver>&c")
    assert "📡 @Digi&lt;Ver&gt;&amp;c" in d.html
    # An empty handle drops the signature but keeps the compact source link.
    d2 = format_post(make_item(image_bytes=None, unverified=False, ai_image=False), SOURCES, channel_handle="")
    assert "📡" not in d2.plain
    assert d2.plain.endswith(f"{CARD_SEPARATOR}\n🔗 منبع")
    # With neither a handle nor a source URL, the separator block is omitted.
    d3 = format_post(
        make_item(image_bytes=None, unverified=False, ai_image=False, url=""),
        SOURCES,
        channel_handle="",
    )
    assert "┈┈" not in d3.plain and "📡" not in d3.plain and "🔗 منبع" not in d3.plain


def test_public_source_link_is_one_compact_word_and_rejects_unsafe_urls():
    for bad_url in ("javascript:alert(1)", "ftp://example.com/x", "not-a-url", "", None):
        d = format_post(make_item(url=bad_url), SOURCES)
        assert "🔗 منبع" not in d.plain
        assert "<a " not in d.html
        assert "javascript:" not in d.html

    # Quotes and ampersands in a valid URL are escaped inside the href only.
    item = make_item(url='https://news.test/a?x=1&y="z"')
    d = format_post(item, SOURCES)
    assert "🔗 منبع" in d.plain
    assert 'https://news.test/a?x=1&amp;y=&quot;z&quot;' in d.html
    assert "https://news.test" not in d.plain
    assert ">منبع</a>" in d.html


def test_review_card_never_exceeds_4096_even_with_header_and_long_body():
    item = make_item(body_fa="متن طولانی " * 1200, score=9.0, urgent=True)
    card = format_card(item, SOURCES, text_limit=4096, extra_header="✅ منتشر شد\n" * 5)
    assert len(card) <= 4096
    assert "خبر #۷" in card
    assert "فوری" in card
