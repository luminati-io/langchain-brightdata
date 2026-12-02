"""BrightDataUnlocker is gone, and importing it says what to use instead."""

import pytest

import langchain_brightdata


@pytest.mark.parametrize("name", ["BrightDataUnlocker", "BrightDataUnlockerAPIWrapper"])
def test_a_removed_name_points_to_web_fetch(name):
    with pytest.raises(ImportError, match="BrightDataWebFetch"):
        getattr(langchain_brightdata, name)

    assert name not in langchain_brightdata.__all__


def test_importing_the_removed_tool_fails_with_the_same_message():
    with pytest.raises(ImportError, match="BrightDataWebFetch"):
        from langchain_brightdata import BrightDataUnlocker  # noqa: F401


def test_other_missing_names_are_plain_attribute_errors():
    with pytest.raises(AttributeError):
        langchain_brightdata.NoSuchThing
