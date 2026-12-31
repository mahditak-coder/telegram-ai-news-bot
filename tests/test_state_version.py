from __future__ import annotations

import pytest

from app.repository import InvalidTransition, Status
from conftest import insert_item


def test_state_machine_allows_valid_and_blocks_invalid_transitions(repo):
    item_id = insert_item(repo)
    assert repo.get_item(item_id)["status"] == Status.FRESH.value
    assert repo.transition(item_id, Status.SCORED.value) is True
    assert repo.transition(item_id, Status.REJECTED.value) is True
    # rejected is terminal
    with pytest.raises(InvalidTransition):
        repo.transition(item_id, Status.PENDING_REVIEW.value)
    assert repo.transition(item_id, Status.PUBLISHED.value, expected_statuses=(Status.PENDING_REVIEW.value,)) is False


def test_rewrite_and_new_version_are_recorded(repo):
    item_id = insert_item(repo)
    repo.set_score(item_id, 8.0, False, min_score=4.0)
    assert repo.transition(item_id, Status.REWRITTEN.value) is True
    v1 = repo.save_rewrite(item_id, "عنوان اول", "متن اول خبر", origin="rewrite", new_version=False)
    assert v1 == 1
    item = repo.get_item(item_id)
    assert item["status"] == Status.PENDING_REVIEW.value
    assert item["version"] == 1

    v2 = repo.save_rewrite(item_id, "عنوان دوم", "متن دوم خبر", origin="rewrite_again", new_version=True,
                           expected_version=1)
    assert v2 == 2
    item = repo.get_item(item_id)
    assert item["version"] == 2
    assert item["title_fa"] == "عنوان دوم"
    versions = repo.db.query_all("SELECT version, origin FROM item_versions WHERE item_id=? ORDER BY version", (item_id,))
    assert [(r["version"], r["origin"]) for r in versions] == [(1, "rewrite"), (2, "rewrite_again")]


def test_admin_edit_uses_optimistic_version_lock(repo):
    item_id = insert_item(repo)
    repo.set_score(item_id, 8.0, False, min_score=4.0)
    repo.transition(item_id, Status.REWRITTEN.value)
    repo.save_rewrite(item_id, "عنوان", "متن اولیه", origin="rewrite")
    ok, version, _ = repo.start_editing(item_id, 1, chat_id=555)
    assert ok and version == "ok"
    assert repo.get_item(item_id)["status"] == Status.EDITING.value

    # A concurrent rewrite-again bumps the version while the admin is typing.
    v2 = repo.save_rewrite(item_id, "عنوان تازه", "متن بازنویسی‌شده", origin="rewrite_again",
                           new_version=True, expected_version=1)
    assert v2 == 2
    # The admin's edit was based on version 1, so it must be rejected (no lost update).
    ok, new_version, reason = repo.apply_admin_edit(item_id, expected_version=1, new_body="متن ویرایش‌شدهٔ من")
    assert ok is False and new_version is None and reason == "version_conflict"
    assert repo.get_item(item_id)["body_fa"] == "متن بازنویسی‌شده"

    # Editing the current version works and produces version 3.
    ok, new_version, reason = repo.apply_admin_edit(item_id, expected_version=2, new_body="متن ویرایش‌شدهٔ من")
    assert ok is True and new_version == 3 and reason == "ok"
    item = repo.get_item(item_id)
    assert item["version"] == 3
    assert item["body_fa"] == "متن ویرایش‌شدهٔ من"
    assert item["status"] == Status.PENDING_REVIEW.value
    row = repo.db.query_one("SELECT origin, body_fa FROM item_versions WHERE item_id=? AND version=3", (item_id,))
    assert row["origin"] == "admin_edit"
    assert row["body_fa"] == "متن ویرایش‌شدهٔ من"


def test_start_editing_requires_current_version_and_releases_previous_item(repo):
    ids = []
    for i in range(2):
        item_id = insert_item(repo, url=f"https://example.com/{i}", title=f"News title number {i} about AI")
        repo.set_score(item_id, 8.0, False, min_score=4.0)
        repo.transition(item_id, Status.REWRITTEN.value)
        repo.save_rewrite(item_id, f"عنوان {i}", f"متن خبر شماره {i}", origin="rewrite")
        ids.append(item_id)
    assert repo.start_editing(ids[0], 1, chat_id=42)[0] is True
    # Starting to edit another item releases the first one back to pending_review.
    ok, reason, released = repo.start_editing(ids[1], 1, chat_id=42)
    assert ok and reason == "ok" and released == [ids[0]]
    assert repo.get_item(ids[0])["status"] == Status.PENDING_REVIEW.value
    assert repo.get_item(ids[1])["status"] == Status.EDITING.value
    assert repo.get_editing_item(42)["id"] == ids[1]
    # Stale version is rejected.
    ok, reason, _ = repo.start_editing(ids[1], 99, chat_id=42)
    assert not ok and reason == "version_conflict"


def test_approve_requires_pending_review_and_matching_version(repo):
    item_id = insert_item(repo)
    repo.set_score(item_id, 8.0, False, min_score=4.0)
    repo.transition(item_id, Status.REWRITTEN.value)
    repo.save_rewrite(item_id, "عنوان", "متن خبر کامل", origin="rewrite")
    assert repo.approve(item_id, 99) is False
    assert repo.approve(item_id, 1) is True
    assert repo.get_item(item_id)["status"] == Status.APPROVED.value
    assert repo.approve(item_id, 1) is False  # second approve must not pass
