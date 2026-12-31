from __future__ import annotations

from app.dedup import (
    find_duplicate,
    normalize_title,
    normalize_url,
    passes_keyword_filter,
    title_similarity,
)
from app.repository import Status, seen_keys
from conftest import insert_item, make_draft


def test_normalize_url_strips_tracking_and_fragment():
    a = normalize_url("https://www.TechCrunch.com/2026/12/31/openai-launch/?utm_source=x&utm_medium=y&b=2&a=1#comments")
    b = normalize_url("https://techcrunch.com/2026/12/31/openai-launch?a=1&b=2")
    assert a == b
    assert "utm_" not in a
    assert "#" not in a
    assert normalize_url("http://example.com/") == "http://example.com/"
    assert normalize_url("https://example.com/path/") == "https://example.com/path"


def test_normalize_title_handles_persian_arabic_and_punctuation():
    assert normalize_title("هوش مصنوعي جديد!") == normalize_title("هوش  مصنوعی جدید؟")
    assert normalize_title("OpenAI’s NEW Model!") == normalize_title("openai's new model")
    assert normalize_title("") == ""


def test_title_similarity_and_duplicate_detection():
    a = normalize_title("OpenAI launches GPT-5 model for developers")
    b = normalize_title("OpenAI launches GPT-5 model for developers!")
    c = normalize_title("Apple reports quarterly earnings")
    assert title_similarity(a, b) == 1.0
    assert title_similarity(a, c) < 0.5

    existing = [
        {"id": 1, "canonical_url": "https://a.com/news", "title": "OpenAI launches GPT-5 model for developers",
         "title_norm": a, "status": Status.FRESH.value},
        {"id": 2, "canonical_url": "https://b.com/other", "title": "Something completely different",
         "title_norm": normalize_title("Something completely different"), "status": Status.FRESH.value},
    ]
    match, kind = find_duplicate("https://a.com/news?utm_source=x", normalize_title("Other title"), existing)
    assert match is not None and match["id"] == 1 and kind == "url"

    match, kind = find_duplicate("https://c.com/x", normalize_title("OpenAI launches GPT-5 model for developer!"), existing)
    assert match is not None and match["id"] == 1 and kind == "similar"

    match, kind = find_duplicate("https://c.com/x", normalize_title("Olympus Mons volcano on Mars"), existing)
    assert match is None and kind is None


def test_event_cluster_identical_event_from_two_sources():
    a = normalize_title("Google releases Gemini 4 with better reasoning")
    b = normalize_title("Google releases Gemini 4 with better reasoning capabilities")
    assert title_similarity(a, b) >= 0.82


def test_keyword_filter_for_general_iranian_feeds():
    include = ["هوش مصنوعی", "فناوری", "استارتاپ"]
    assert passes_keyword_filter("خبرگزاری: رونمایی از یک مدل هوش مصنوعی ایرانی", "", include, [])
    assert passes_keyword_filter("رشد ۲۰ درصدی فناوری‌های نوین", "", include, [])
    assert not passes_keyword_filter("نتایج بازی فوتبال دیشب", "ورزشگاه آزادی", include, [])
    assert not passes_keyword_filter("فناوری موشکی جدید", "", include, ["موشکی"])


def test_rejected_items_enter_cooldown_and_expire(repo):
    now = 1_800_000_000
    item_id = insert_item(repo, now=now)
    item = repo.get_item(item_id)
    keys = seen_keys(item["canonical_url"], item["title_norm"])
    assert repo.reject_item(item_id, 1, "rejected_by_admin", cooldown_until=now + 7 * 86400, now=now)
    assert repo.is_seen(keys, now + 86400)
    assert repo.is_seen(keys, now + 7 * 86400 - 1)
    assert not repo.is_seen(keys, now + 7 * 86400 + 1)
    repo.cleanup_seen(now + 7 * 86400 + 1)
    assert not repo.is_seen(keys, now + 7 * 86400 + 2)


def test_auto_rejected_low_score_is_seen_for_cooldown(repo):
    now = 1_800_000_000
    item_id = insert_item(repo, now=now)
    item = repo.get_item(item_id)
    new_status = repo.set_score(item_id, 2.0, False, min_score=4.0, cooldown_days=7, now=now)
    assert new_status == Status.REJECTED.value
    keys = seen_keys(item["canonical_url"], item["title_norm"])
    assert repo.is_seen(keys, now + 3600)
    assert not repo.is_seen(keys, now + 8 * 86400)
