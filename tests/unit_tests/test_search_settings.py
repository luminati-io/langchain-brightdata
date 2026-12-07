"""Every search setting does what it says, or the caller is told.

Found on 2026-12-01 by installing the package in a clean folder and calling the live API:
- settings given when the tool is created (engine, country, language) were ignored,
  because defaults written on the input schema overrode them;
- the default output was JSON on one langchain-core version and HTML on another;
- a second try was sent 15 seconds after Bright Data said to wait at least 60;
- a Google jobs reply with no listings in it was returned as a success;
- an unknown device was dropped silently.
"""

import json

import pytest
import responses

from langchain_brightdata import BrightDataSERP, _utilities

REQUEST_URL = "https://api.brightdata.com/request"
RESULTS = json.dumps({"general": {}, "organic": [{"link": "https://brightdata.com/"}]})
# What the tool returns for that reply: the results, and the names of the parts left out,
# as compact JSON.
RETURNED = json.dumps(
    {"organic": [{"link": "https://brightdata.com/"}], "omitted": ["general"]},
    separators=(",", ":"),
)
BLOCKED = (
    "This query recently failed and cannot be attempted at this time. Please try again "
    "later, after a minimum of {seconds} seconds."
)


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        yield mock


@pytest.fixture
def waits(monkeypatch):
    slept = []
    monkeypatch.setattr(_utilities.time, "sleep", slept.append)
    return slept


def sent(rsps, call=0):
    return json.loads(rsps.calls[call].request.body)


def blocked(seconds):
    return {
        "body": BLOCKED.format(seconds=seconds),
        "status": 429,
        "headers": {"x-brd-err-code": "failed_query_rejected"},
    }


# --- settings given when the tool is created ---------------------------------------


def test_settings_on_the_tool_are_used_when_the_call_names_none(rsps):
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)
    tool = BrightDataSERP(search_engine="bing", country="de", language="fr", device_type="mobile")

    tool.invoke({"query": "pizza"})

    assert sent(rsps) == {
        "zone": "serp",
        "url": "https://www.bing.com/search?q=pizza&cc=de&setLang=fr&brd_json=1&brd_mobile=1",
        "format": "raw",
        "data_format": "json",
        "country": "de",
    }


def test_a_setting_in_the_call_wins_over_the_tool(rsps):
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)
    tool = BrightDataSERP(search_engine="bing", country="de")

    tool.invoke({"query": "pizza", "search_engine": "google", "country": "jp"})

    assert sent(rsps)["url"] == "https://www.google.com/search?q=pizza&gl=jp&hl=en&brd_json=1"


def test_a_plain_call_is_google_us_english_parsed(rsps):
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    BrightDataSERP().invoke({"query": "pizza"})

    assert sent(rsps)["url"] == "https://www.google.com/search?q=pizza&gl=us&hl=en&brd_json=1"


def test_raw_html_is_asked_for_on_the_tool_and_never_in_the_call(rsps):
    rsps.add(responses.POST, REQUEST_URL, body="<html>results</html>", status=200)

    BrightDataSERP(parse_results=False).invoke({"query": "pizza"})
    refused = BrightDataSERP().invoke({"query": "pizza", "parse_results": False})

    assert "brd_json" not in sent(rsps, 0)["url"]
    assert refused.startswith("parse_results=False cannot be set in a search call")
    assert len(rsps.calls) == 1


def test_the_model_is_offered_no_default_that_would_override_the_tool():
    properties = BrightDataSERP().args_schema.model_json_schema()["properties"]

    for name in ("search_engine", "country", "language", "search_type", "device_type", "start"):
        assert properties[name].get("default") is None, name


# --- the second try ------------------------------------------------------------------


def test_a_block_of_60_seconds_is_not_tried_again_after_15(rsps, waits):
    rsps.add(responses.POST, REQUEST_URL, **blocked(60))

    shown = BrightDataSERP().invoke({"query": "pizza"})

    assert len(rsps.calls) == 1 and waits == []
    assert "was not retried" in shown
    assert "search again after 60 seconds" in shown


def test_a_block_of_15_seconds_is_waited_out_and_tried_again(rsps, waits):
    rsps.add(responses.POST, REQUEST_URL, **blocked(15))
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    assert BrightDataSERP().invoke({"query": "pizza"}) == RETURNED
    assert waits == [15]


def test_the_error_names_the_wait_bright_data_gave_on_the_second_try(rsps, waits):
    rsps.add(responses.POST, REQUEST_URL, body="", status=502)
    rsps.add(responses.POST, REQUEST_URL, **blocked(60))

    shown = BrightDataSERP().invoke({"query": "pizza"})

    assert "failed after 2 tries" in shown
    assert "search again after 60 seconds" in shown and "after 15 seconds" not in shown


# --- a reply with no results in it -------------------------------------------------


def test_a_parsed_reply_with_only_the_page_frame_is_an_error(rsps):
    frame = json.dumps({"general": {"search_type": "jobs"}, "input": {}, "navigation": [{}]})
    rsps.add(responses.POST, REQUEST_URL, body=frame, status=200)

    shown = BrightDataSERP().invoke({"query": "nurse jobs", "search_type": "jobs"})

    assert shown == (
        'Google returned a page with no results in it for "nurse jobs" with search_type '
        '"jobs". Try other words, or leave search_type empty.'
    )


@pytest.mark.parametrize(
    "reply",
    [
        {"general": {}, "organic": []},  # the engine answered: no match is still an answer
        {"general": {}, "knowledge": {"title": "Everest"}},
        {"general": {}, "images": [{"link": "https://a.example/1.png"}]},
    ],
)
def test_a_reply_with_any_result_part_is_returned(rsps, reply):
    rsps.add(responses.POST, REQUEST_URL, body=json.dumps(reply), status=200)

    assert BrightDataSERP(reply_format="full").invoke({"query": "pizza"}) == json.dumps(reply)


def test_raw_html_is_never_read_for_results(rsps):
    rsps.add(responses.POST, REQUEST_URL, body='{"general": {}}', status=200)

    assert BrightDataSERP(parse_results=False).invoke({"query": "pizza"}) == '{"general": {}}'


# --- values the tool cannot send -------------------------------------------------------


@pytest.mark.parametrize("device", ["tablet", "ipad", "phone"])
def test_an_unknown_device_is_refused_before_any_call(rsps, device):
    shown = BrightDataSERP().invoke({"query": "pizza", "device_type": device})

    assert len(rsps.calls) == 0
    assert shown == (
        f'device_type must be "mobile", "ios" or "android", or empty for a desktop. Got "{device}".'
    )


def test_desktop_is_the_same_as_no_device(rsps):
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    BrightDataSERP().invoke({"query": "pizza", "device_type": "desktop"})

    assert "brd_mobile" not in sent(rsps)["url"]


@pytest.mark.parametrize("engine", ["google", "bing"])
@pytest.mark.parametrize(
    "setting, value, said",
    [
        ("country", "us&num=100", "country must be a two-letter country code"),
        ("country", "germany", "country must be a two-letter country code"),
        ("language", "en&brd_mobile=1", "language must be a language code"),
        ("language", "english language", "language must be a language code"),
    ],
)
def test_a_country_or_language_that_is_not_a_code_is_refused(rsps, engine, setting, value, said):
    shown = BrightDataSERP().invoke({"query": "pizza", "search_engine": engine, setting: value})

    assert len(rsps.calls) == 0
    assert said in shown and f'Got "{value}".' in shown


@pytest.mark.parametrize("language", ["en", "he", "pt-BR", "zh-CN", "fil", "es-419"])
def test_real_language_codes_are_sent(rsps, language):
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    BrightDataSERP().invoke({"query": "pizza", "language": language})

    assert f"hl={language}" in sent(rsps)["url"]


@pytest.mark.parametrize("search_type", ["news", "images", "vid", "a&b=1"])
def test_a_search_type_the_tool_does_not_offer_is_refused(rsps, search_type):
    # Sent as it was, "news" cost two paid calls and 144 seconds before it failed.
    shown = BrightDataSERP().invoke({"query": "pizza", "search_type": search_type})

    assert len(rsps.calls) == 0
    assert shown == (
        'search_type must be "isch" (images), "shop" (shopping), "nws" (news) or "jobs", '
        f'or empty for a web search. Got "{search_type}".'
    )


def test_the_error_keeps_the_reason_of_the_first_try(rsps, waits):
    # Seen live: a captcha, then the second try met the block that the captcha set.
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body="",
        status=502,
        headers={"x-brd-err-code": "captcha", "x-brd-error": "redirect location was rejected"},
    )
    rsps.add(responses.POST, REQUEST_URL, **blocked(60))

    shown = BrightDataSERP().invoke({"query": "pizza"})

    assert "redirect location was rejected" in shown
    assert "and to the second try:" in shown and "minimum of 60 seconds" in shown
    assert "search again after 60 seconds" in shown
