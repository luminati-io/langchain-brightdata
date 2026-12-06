"""BrightDataWebScraperAPI is gone, and importing it says what to use instead."""

import pytest

import langchain_brightdata


@pytest.mark.parametrize("name", ["BrightDataWebScraperAPI", "BrightDataWebScraperAPIWrapper"])
def test_a_removed_name_points_to_the_two_scraper_tools(name):
    with pytest.raises(ImportError) as error:
        getattr(langchain_brightdata, name)

    assert str(error.value) == (
        f"{name} was removed from langchain-brightdata. Use BrightDataSearchScrapers "
        "to find a scraper and BrightDataRunScraper to run it."
    )
    assert name not in langchain_brightdata.__all__
    # The tools the message names are ones that can be imported.
    assert {"BrightDataSearchScrapers", "BrightDataRunScraper"} <= set(langchain_brightdata.__all__)


def test_importing_the_removed_tool_fails_with_the_same_message():
    with pytest.raises(ImportError, match="BrightDataSearchScrapers to find a scraper"):
        from langchain_brightdata import BrightDataWebScraperAPI  # noqa: F401


@pytest.mark.parametrize("name", ["BrightDataUnlocker", "BrightDataUnlockerAPIWrapper"])
def test_the_unlocker_names_keep_their_own_message(name):
    # Every removed name is in one table in __init__.py, each with its own advice.
    with pytest.raises(ImportError) as error:
        getattr(langchain_brightdata, name)

    assert str(error.value) == (
        f"{name} was removed from langchain-brightdata. Use BrightDataWebFetch, "
        "which reads pages with only an API key and needs no zone."
    )
