from __future__ import annotations

from app.post import CARD_SEPARATOR, format_card, format_post
from app.review import review_keyboard


def make_card_item(**over):
    item = {
        "id": 12,
        "source_id": "techcrunch",
        "source_name": "TechCrunch",
        "title": "OpenAI launches a new model",
        "title_fa": "اوپن‌ای‌آی مدل تازه‌ای معرفی کرد",
        "body_fa": "پاراگراف اول دربارهٔ مدل تازه است.\n\nپاراگراف دوم دربارهٔ زمان عرضه است.",
        "summary": "OpenAI launched a new model.",
        "url": "https://techcrunch.com/news?utm_source=x&a=1",
        "score": 8.0,
        "urgent": False,
        "stale": False,
        "unverified": False,
        "ai_image": False,
        "image_bytes": None,
        "image_source": None,
        "version": 1,
    }
    item.update(over)
    return item


SOURCES = [
    {"source_id": "theverge", "source_name": "The Verge", "url": "https://theverge.com/x", "title": "t"},
]


def test_review_card_layout_status_title_paragraphs_source_link_score_id():
    card = format_card(make_card_item(urgent=True), SOURCES)
    lines = card.split("\n")
    assert lines[0] == "📝 <b>پیش‌نویس خبر</b>  ·  🔴 فوری"
    assert "<b>🤖 اوپن‌ای‌آی مدل تازه‌ای معرفی کرد</b>" in card
    assert "<blockquote>پاراگراف اول دربارهٔ مدل تازه است.</blockquote>" in card
    assert "\n\nپاراگراف دوم دربارهٔ زمان عرضه است." in card
    assert CARD_SEPARATOR in card and "✨" in CARD_SEPARATOR
    assert "#هوش_مصنوعی" in card
    assert "🏷 منبع: TechCrunch، The Verge" in card
    assert '<a href="https://techcrunch.com/news?utm_source=x&amp;a=1">لینک خبر اصلی</a>' in card
    assert "⭐ امتیاز: ۸ از ۱۰" in card
    assert card.rstrip().endswith("🆔 خبر #۱۲")
    # clean, minimal card: source comes before score and item id at the very end
    assert card.index("🏷 منبع") < card.index("⭐ امتیاز") < card.index("🆔 خبر")


def test_review_card_escapes_html_and_only_renders_http_links():
    item = make_card_item(
        title_fa="عنوان <b>خطرناک</b> & تست",
        body_fa="متن با <script>alert(1)</script> و & علامت",
        url="javascript:alert(1)",
        score=8.5,
        stale=True,
    )
    card = format_card(item, SOURCES)
    assert "&lt;b&gt;خطرناک&lt;/b&gt;" in card
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in card
    assert "<script>" not in card and "<b>خطرناک</b>" not in card
    assert "&amp;" in card
    assert "<a " not in card and "javascript:" not in card
    assert "⏳ کهنه" in card
    assert "⭐ امتیاز: ۸.۵ از ۱۰" in card


def test_review_card_status_header_keeps_urgent_marker_and_escapes_header():
    card = format_card(
        make_card_item(urgent=True), SOURCES, extra_header="✅ منتشر شد <تست>"
    )
    assert card.split("\n", 1)[0] == "✅ منتشر شد &lt;تست&gt;  ·  🔴 فوری"
    assert "فوری" in card


def test_review_keyboard_has_clean_short_labels_in_required_rows():
    kb = review_keyboard(7, 2)
    rows = [[btn.text for btn in row] for row in kb.inline_keyboard]
    assert rows == [
        ["✅ تأیید و انتشار"],
        ["✏️ ویرایش", "🔄 بازنویسی"],
        ["❌ رد", "🚫 انصراف"],
    ]
    callbacks = [[btn.callback_data for btn in row] for row in kb.inline_keyboard]
    assert callbacks == [
        ["rv:approve:7:2"],
        ["rv:edit:7:2", "rv:rewrite:7:2"],
        ["rv:reject:7:2", "rv:cancel:7:2"],
    ]


def test_public_post_omits_source_names_and_compact_link_is_clickable_for_photos():
    item = make_card_item(
        image_bytes=b"fake-image", image_source="generated", ai_image=True,
    )
    d = format_post(item, SOURCES)
    assert d.mode == "photo"
    assert "📌 منبع" not in d.plain and "📷 عکس" not in d.plain
    assert "تصویر ساخته‌شده با هوش مصنوعی" not in d.plain
    assert "TechCrunch" not in d.plain and "The Verge" not in d.plain
    assert "TechCrunch" not in d.html and "The Verge" not in d.html
    # One-word footer link; the long URL exists only inside the HTML href.
    assert "🔗 منبع" in d.plain
    assert "https://techcrunch.com" not in d.plain
    assert '<a href="https://techcrunch.com/news?utm_source=x&amp;a=1">منبع</a>' in d.html
    assert "📡 @DigiVerc" in d.plain


def test_source_and_og_images_are_not_rendered_as_public_photos():
    for source in ("original", "og"):
        item = make_card_item(image_bytes=b"fake-image", image_source=source, ai_image=False)
        d = format_post(item, SOURCES)
        assert d.mode == "text" and d.has_photo is False
        assert "📌 منبع" not in d.plain and "TechCrunch" not in d.plain


def test_public_post_and_review_card_share_identical_title_body_and_paragraphs():
    body = (
        "پاراگراف اول خلاصهٔ اصل خبر است.\n"
        "ادامهٔ خلاصه در همان پاراگراف.\n\n"
        "پاراگراف دوم با جزئیات بیشتر دربارهٔ OpenAI و عدد ۲۰.\n\n"
        "پاراگراف سوم نتیجه و اهمیت خبر را توضیح می‌دهد."
    )
    expected = (
        "پاراگراف اول خلاصهٔ اصل خبر است. ادامهٔ خلاصه در همان پاراگراف.\n\n"
        "پاراگراف دوم با جزئیات بیشتر دربارهٔ OpenAI و عدد ۲۰.\n\n"
        "پاراگراف سوم نتیجه و اهمیت خبر را توضیح می‌دهد."
    )
    item = make_card_item(body_fa=body, image_bytes=None)
    d = format_post(item, SOURCES)
    card = format_card(item, SOURCES)

    display_title = f"🤖 {item['title_fa']}"
    expected_html = (
        "<blockquote>پاراگراف اول خلاصهٔ اصل خبر است. ادامهٔ خلاصه در همان پاراگراف.</blockquote>\n\n"
        "پاراگراف دوم با جزئیات بیشتر دربارهٔ OpenAI و عدد ۲۰.\n\n"
        "پاراگراف سوم نتیجه و اهمیت خبر را توضیح می‌دهد."
    )
    assert d.plain == (
        f"{display_title}\n\n{expected}\n\n#هوش_مصنوعی\n\n"
        f"{CARD_SEPARATOR}\n🔗 منبع\n📡 @DigiVerc"
    )
    assert d.plain.startswith(display_title + "\n\n" + expected)
    assert f"<b>{display_title}</b>" in d.html and expected_html in d.html
    assert "<blockquote>" in d.html and "#هوش_مصنوعی" in d.html
    assert '<a href="https://techcrunch.com/news?utm_source=x&amp;a=1">منبع</a>' in d.html
    # Review card has the same title/body text and paragraphing; only admin metadata differs.
    assert f"<b>{display_title}</b>" in card and expected_html in card
    assert f"\n\n#هوش_مصنوعی\n\n{CARD_SEPARATOR}" in card
    assert "🏷 منبع: TechCrunch، The Verge" in card
    assert "TechCrunch" not in d.plain and "🏷 منبع" not in d.plain
    assert "OpenAI" in d.plain and "OpenAI" in card and "۲۰" in d.plain and "۲۰" in card

    item_orig = make_card_item(image_bytes=b"fake-image", image_source="original", ai_image=False)
    orig_post = format_post(item_orig, SOURCES)
    assert orig_post.mode == "text" and orig_post.has_photo is False
    assert "📷 عکس" not in orig_post.plain and "TechCrunch" not in orig_post.plain

    item_ai = make_card_item(image_bytes=b"fake-image", image_source="generated", ai_image=True)
    ai_post = format_post(item_ai, SOURCES)
    assert ai_post.mode == "photo"
    assert "📷 عکس" not in ai_post.plain
    assert "TechCrunch" not in ai_post.plain
    assert "تصویر ساخته‌شده با هوش مصنوعی" not in ai_post.plain

    # Admin review card intentionally keeps source names for editorial review.
    card = format_card(item, SOURCES)
    assert "🏷 منبع: TechCrunch، The Verge" in card


def test_rich_post_adds_topic_emoji_hashtags_and_quotes_summary():
    body = (
        "پژوهشگران یک آسیب‌پذیری تازه در کتابخانه‌ای پرکاربرد پیدا کرده‌اند.\n\n"
        "این آسیب‌پذیری می‌تواند به اجرای کد از راه دور منجر شود و نشت داده را ممکن کند.\n\n"
        "نسخهٔ اصلاح‌شده منتشر شده و به تیم‌ها توصیه شده سریع به‌روزرسانی کنند."
    )
    item = make_card_item(
        title_fa="آسیب‌پذیری تازه در کتابخانه جاوااسکریپت",
        body_fa=body,
        image_bytes=None,
    )
    d = format_post(item, SOURCES)
    card = format_card(item, SOURCES)
    assert d.plain.startswith("🔐 آسیب‌پذیری تازه در کتابخانه جاوااسکریپت\n\n")
    assert d.html.startswith("<b>🔐 آسیب‌پذیری تازه در کتابخانه جاوااسکریپت</b>")
    assert "<blockquote>پژوهشگران یک آسیب‌پذیری تازه در کتابخانه‌ای پرکاربرد پیدا کرده‌اند.</blockquote>" in d.html
    assert "#امنیت_سایبری" in d.plain
    assert d.plain.index("#امنیت_سایبری") > d.plain.index("نسخهٔ اصلاح‌شده")
    assert CARD_SEPARATOR in d.plain
    # The review card shares the exact same title, quote and hashtags.
    assert "<b>🔐 آسیب‌پذیری تازه در کتابخانه جاوااسکریپت</b>" in card
    assert "<blockquote>پژوهشگران یک آسیب‌پذیری تازه در کتابخانه‌ای پرکاربرد پیدا کرده‌اند.</blockquote>" in card
    assert "#امنیت_سایبری" in card
    assert "TechCrunch" not in d.plain and "TechCrunch" in card

    # A title that already has an emoji is preserved (never doubled).
    item_emoji = make_card_item(
        title_fa="🔐 خبر امنیتی تازه",
        body_fa="خلاصهٔ خبر امنیتی.\n\nپاراگراف دوم دربارهٔ امنیت است.",
    )
    d_emoji = format_post(item_emoji, SOURCES)
    assert d_emoji.plain.startswith("🔐 خبر امنیتی تازه\n\n")
    assert "🔐 🔐" not in d_emoji.plain

    # Unknown/generic topics get a neutral fallback emoji and hashtag.
    item_generic = make_card_item(
        title_fa="خبر تازه امروز",
        body_fa="خلاصهٔ یک خبر عمومی.\n\nپاراگراف دوم دربارهٔ جزئیات است.",
    )
    d_generic = format_post(item_generic, SOURCES)
    assert d_generic.plain.startswith("📰 خبر تازه امروز\n\n")
    assert "#فناوری" in d_generic.plain


def test_rich_post_hashtags_are_limited_to_two_topics():
    item = make_card_item(
        title_fa="گوشی جدید سامسونگ با هوش مصنوعی و امنیت بهتر",
        body_fa=(
            "سامسونگ از گوشی تازه‌ای با قابلیت‌های هوش مصنوعی رونمایی کرد.\n\n"
            "این گوشی امنیت داده را بهبود می‌دهد و مدل زبانی تازه‌ای دارد."
        ),
    )
    d = format_post(item, SOURCES)
    tag_lines = [line for line in d.plain.splitlines() if line.startswith("#")]
    assert len(tag_lines) == 1
    tags = tag_lines[0].split()
    assert len(tags) == 2
    assert all(tag.startswith("#") for tag in tags)
    assert "#موبایل" in tags and "#هوش_مصنوعی" in tags
