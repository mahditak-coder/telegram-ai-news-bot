from __future__ import annotations

from app.post import format_card, format_post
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
    assert "<b>اوپن‌ای‌آی مدل تازه‌ای معرفی کرد</b>" in card
    assert "پاراگراف اول دربارهٔ مدل تازه است.\n\nپاراگراف دوم دربارهٔ زمان عرضه است." in card
    assert "┈┈┈┈┈┈┈┈┈┈┈┈┈┈" in card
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


def test_public_post_omits_source_credits_for_all_image_modes_but_review_card_keeps_them():
    item = make_card_item(image_bytes=b"fake-image", image_source="og")
    d = format_post(item, SOURCES)
    assert d.mode == "photo"
    assert "📌 منبع" not in d.plain and "📷 عکس" not in d.plain
    assert "TechCrunch" not in d.plain and "The Verge" not in d.plain
    assert "TechCrunch" not in d.html and "The Verge" not in d.html
    assert "📡 @DigiVerc" in d.plain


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

    assert d.plain == f"{item['title_fa']}\n\n{expected}\n\n┈┈┈┈┈┈┈┈┈┈┈┈┈┈\n📡 @DigiVerc"
    assert d.plain.startswith(item["title_fa"] + "\n\n" + expected)
    # Review card has the same title/body text and paragraphing; only admin metadata differs.
    assert f"<b>{item['title_fa']}</b>\n\n{expected}" in card
    assert "🏷 منبع: TechCrunch، The Verge" in card
    assert "TechCrunch" not in d.plain and "🏷 منبع" not in d.plain
    assert "OpenAI" in d.plain and "OpenAI" in card and "۲۰" in d.plain and "۲۰" in card

    item_orig = make_card_item(image_bytes=b"fake-image", image_source="original")
    orig_post = format_post(item_orig, SOURCES)
    assert orig_post.mode == "photo"
    assert "📷 عکس" not in orig_post.plain and "TechCrunch" not in orig_post.plain

    item_ai = make_card_item(image_bytes=b"fake-image", image_source="generated", ai_image=True)
    ai_post = format_post(item_ai, SOURCES)
    assert "📷 عکس" not in ai_post.plain
    assert "TechCrunch" not in ai_post.plain
    assert "🤖 تصویر ساخته‌شده با هوش مصنوعی" in ai_post.plain

    # Admin review card intentionally keeps source names for editorial review.
    card = format_card(item, SOURCES)
    assert "🏷 منبع: TechCrunch، The Verge" in card
