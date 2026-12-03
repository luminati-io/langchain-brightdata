"""Shared test setup. Every test runs offline with a fake API key."""

import pytest

from langchain_brightdata import brightdata_search_scrapers

FAKE_API_KEY = "test-key"


@pytest.fixture(autouse=True)
def fake_api_key(monkeypatch: pytest.MonkeyPatch) -> str:
    """Replace any real BRIGHT_DATA_API_KEY on this machine with a fake one."""
    monkeypatch.setenv("BRIGHT_DATA_API_KEY", FAKE_API_KEY)
    return FAKE_API_KEY


@pytest.fixture(autouse=True)
def no_catalogue_in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts with no scraper catalogue in memory.

    BrightDataRunScraper names inputs and fields from the catalogue that a search in the
    same process loaded, so a test must not see the one an earlier test left behind.
    """
    monkeypatch.setitem(brightdata_search_scrapers._LOADED, "described", None)
