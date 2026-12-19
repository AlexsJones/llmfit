#!/usr/bin/env python3
"""No-network tests for the uncensored-tag sweep in scrape_hf_models."""

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scrape_hf_models as shm  # noqa: E402
from scrape_hf_models import (  # noqa: E402
    UNCENSORED_TAGS,
    fetch_uncensored_tagged_ids,
    mark_uncensored,
    preserve_existing_metadata,
)


def test_uncensored_tags_nonempty():
    assert UNCENSORED_TAGS
    for tag in UNCENSORED_TAGS:
        assert isinstance(tag, str) and tag


def test_mark_uncensored_flags_and_never_removes():
    models = [
        {"name": "org/Uncensored-One", "uncensored": False},
        {"name": "org/Already-Flagged", "uncensored": True},
        {"name": "org/Plain-Model"},
    ]
    tagged_ids = {"org/uncensored-one", "org/plain-model"}
    count = mark_uncensored(models, tagged_ids)
    assert count == 2  # Uncensored-One and Plain-Model newly flagged
    assert models[0]["uncensored"] is True
    assert models[1]["uncensored"] is True  # never removed
    assert models[2].get("uncensored") is True  # plain-model in tagged ids


def test_mark_uncensored_case_insensitive():
    models = [{"name": "ORG/UNCENSORED-ONE"}]
    assert mark_uncensored(models, {"org/uncensored-one"}) == 1
    assert models[0]["uncensored"] is True


def test_mark_uncensored_skips_already_flagged():
    models = [{"name": "org/Already-Flagged", "uncensored": True}]
    assert mark_uncensored(models, {"org/already-flagged"}) == 0
    assert models[0]["uncensored"] is True


def test_build_first_page_url_includes_tag():
    url = shm._build_first_page_url("text-generation", "downloads", 100, tag="uncensored")
    assert "&filter=uncensored" in url
    url_no_tag = shm._build_first_page_url("text-generation", "downloads", 100)
    assert "filter=" not in url_no_tag


def test_fetch_uncensored_tagged_ids_paginates_and_dedupes():
    seen_urls = []

    def fake_page(url):
        seen_urls.append(url)
        if url == "url2":
            return ([{"id": "org/A-Model"}, {"id": "org/C-Model"}], None)
        return ([{"id": "org/A-Model"}, {"id": "org/B-Model"}], "url2")

    with patch.object(shm, "_fetch_models_page", side_effect=fake_page):
        ids = fetch_uncensored_tagged_ids()
    assert ids == {"org/a-model", "org/b-model", "org/c-model"}
    # One initial page per tag, plus a follow-up page when the first page
    # carries a next link — confirms pagination runs across tags.
    assert len(seen_urls) > len(UNCENSORED_TAGS)


def test_fetch_uncensored_tagged_ids_per_tag_exception_continues():
    failing_tag, working_tag = UNCENSORED_TAGS[0], UNCENSORED_TAGS[1]

    def fake_page(url):
        if f"filter={failing_tag}&" in url:
            raise RuntimeError("boom")
        if f"filter={working_tag}&" in url:
            return ([{"id": "org/Tagged-Model"}], None)
        return ([], None)

    with patch.object(shm, "_fetch_models_page", side_effect=fake_page):
        ids = fetch_uncensored_tagged_ids()
    assert ids == {"org/tagged-model"}


def test_fetch_uncensored_tagged_ids_caps_pages_per_tag():
    calls = []

    def endless(url):
        calls.append(url)
        return ([{"id": f"org/M{len(calls)}"}], "next")

    with patch.object(shm, "_fetch_models_page", side_effect=endless):
        fetch_uncensored_tagged_ids(max_pages_per_tag=3)
    assert len(calls) == 3 * len(UNCENSORED_TAGS)


def test_preserve_existing_metadata_copies_uncensored():
    old = {"uncensored": True}
    fresh = {}
    restored = preserve_existing_metadata(old, fresh)
    assert "uncensored" in restored
    assert fresh["uncensored"] is True


def test_preserve_existing_metadata_does_not_recopy_when_present():
    old = {"uncensored": True}
    fresh = {"uncensored": True}
    restored = preserve_existing_metadata(old, fresh)
    assert "uncensored" not in restored
    assert fresh["uncensored"] is True
