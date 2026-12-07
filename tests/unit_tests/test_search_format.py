"""A parsed search names its format in the request, so a zone's setting cannot empty it.

Found on 0.3.0rc1 (2026-12-07) with real searches through a zone whose "Default response
format" in Bright Data's control panel was Markdown. The tool asked for parsed results with
brd_json=1 in the address only. Bright Data's documentation says that overrides the zone's
format (https://docs.brightdata.com/products/serp-api/features). It did not: the reply was a
parsed page with no results in it, for Google and for Bing, and the tool answered "Try
other words". The same request with "data_format": "json" in its body brought the full
results back, for both engines, and changed nothing on a zone with the usual setting.

Two things are pinned here:
- every parsed search carries "data_format": "json" in its body, on every try;
- a reply that still comes back unread (no results and not even the query) says so, names
  the zone, and does not send the caller after other words.
"""

import asyncio
import json
import sys

import pytest
import responses

from langchain_brightdata import BrightDataSERP, BrightDataSERPAPIWrapper, _utilities

REQUEST_URL = "https://api.brightdata.com/request"
ZONE_URL = "https://api.brightdata.com/zone"
RESULTS = json.dumps(
    {
        "general": {"query": "pizza"},
        "organic": [{"link": "https://brightdata.com/", "title": "Bright Data"}],
    }
)
BLOCKED_FOR_15 = {
    "body": (
        "This query recently failed and cannot be attempted at this time. Please try again "
        "later, after a minimum of 15 seconds."
    ),
    "status": 429,
    "headers": {"x-brd-err-code": "failed_query_rejected"},
}

# The two replies of 2026-12-07 from the zone set to Markdown, to the character. Only the
# request id is replaced: it holds the customer id.
UNREAD_GOOGLE = (
    '{"general":{"search_engine":"google","mobile":false,"basic_view":false,'
    '"timestamp":"2026-12-07T11:19:29.597Z"},"input":{"original_url":'
    '"https://www.google.com/search?q=langchain&gl=us&hl=en&brd_json=1",'
    '"request_id":"<request id>"}}'
)
UNREAD_BING = (
    '{"general":{"search_engine":"bing","mobile":false,"search_type":"text",'
    '"timestamp":"2026-12-07T11:51:13.903Z"}}'
)
UNREAD = [("google", "Google", UNREAD_GOOGLE), ("bing", "Bing", UNREAD_BING)]


def not_read(engine_name, zone="serp"):
    return (
        'Bright Data returned an empty page for "langchain": it holds no results and not '
        f"even the query, so {engine_name}'s page was not read. Other words will not help. "
        f'Check the settings of the zone "{zone}" at https://brightdata.com/cp/zones.'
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


def results(rsps, times=1):
    for _ in range(times):
        rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)


def searches(rsps):
    """The body of every search request that was sent, in order."""
    return [json.loads(call.request.body) for call in rsps.calls if call.request.url == REQUEST_URL]


# --- the request ---------------------------------------------------------------------


@pytest.mark.parametrize("engine", ["google", "bing"])
def test_a_parsed_search_names_json_in_its_request(rsps, engine):
    results(rsps)

    BrightDataSERP().invoke({"query": "pizza", "search_engine": engine})

    (body,) = searches(rsps)
    assert body["data_format"] == "json"
    # brd_json=1 stays in the address: Bright Data's own MCP server sends both.
    assert "brd_json=1" in body["url"]


@pytest.mark.parametrize(
    "settings",
    [
        {"search_type": "isch"},
        {"search_type": "shop"},
        {"search_type": "nws"},
        {"search_type": "jobs"},
        {"device_type": "mobile"},
        {"start": 10},
        {"country": "de", "language": "fr"},
        {"search_engine": "bing", "start": 11},
        {"search_engine": "bing", "device_type": "ios"},
    ],
    ids=str,
)
def test_every_kind_of_parsed_search_names_it(rsps, settings):
    results(rsps)

    BrightDataSERP().invoke({"query": "pizza", **settings})

    (body,) = searches(rsps)
    assert body["data_format"] == "json"


@pytest.mark.parametrize(
    "on_the_tool",
    [
        {"zone": "my_zone"},
        {"reply_format": "full"},
        {"search_engine": "bing"},
        {"search_type": "nws"},
    ],
    ids=str,
)
def test_settings_on_the_tool_do_not_change_that(rsps, on_the_tool):
    results(rsps)

    BrightDataSERP(**on_the_tool).invoke({"query": "pizza"})

    (body,) = searches(rsps)
    assert body["data_format"] == "json"


def test_a_search_for_the_raw_page_names_no_format(rsps):
    # parse_results=False asks for the page as the zone gives it. Nothing else is sent.
    rsps.add(responses.POST, REQUEST_URL, body="<html>results</html>", status=200)

    BrightDataSERP(parse_results=False).invoke({"query": "pizza"})

    assert searches(rsps) == [
        {
            "zone": "serp",
            "url": "https://www.google.com/search?q=pizza&gl=us&hl=en",
            "format": "raw",
        }
    ]


def test_the_wrapper_names_it_only_when_it_is_asked_to_parse(rsps):
    results(rsps, times=2)
    wrapper = BrightDataSERPAPIWrapper()

    wrapper.get_search_results("pizza", parse_results=True)
    wrapper.get_search_results("pizza")

    parsed, raw = searches(rsps)
    assert parsed["data_format"] == "json"
    assert "data_format" not in raw


def test_the_second_try_names_it_too(rsps, waits):
    rsps.add(responses.POST, REQUEST_URL, **BLOCKED_FOR_15)
    results(rsps)

    BrightDataSERP().invoke({"query": "pizza"})

    assert waits == [15]
    assert [body.get("data_format") for body in searches(rsps)] == ["json", "json"]


def test_the_search_after_a_zone_is_created_names_it_too(rsps, waits):
    rsps.add(responses.POST, REQUEST_URL, body='zone "serp" not found', status=400)
    rsps.add(responses.POST, ZONE_URL, json={"zone": {"created": "2026-11-25"}}, status=200)
    results(rsps)

    BrightDataSERP().invoke({"query": "pizza"})

    assert [body.get("data_format") for body in searches(rsps)] == ["json", "json"]
    # The request that creates the zone is as it was.
    assert json.loads(rsps.calls[1].request.body) == {
        "zone": {"name": "serp", "type": "unblocker"},
        "plan": {"type": "unblocker", "serp": True},
    }


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio needs a TCP socket pair on Windows, which the offline tests block",
)
def test_an_async_parsed_search_names_it_too(rsps):
    results(rsps)

    asyncio.run(BrightDataSERP().ainvoke({"query": "pizza"}))

    (body,) = searches(rsps)
    assert body["data_format"] == "json"


# --- a page Bright Data did not read ---------------------------------------------------


@pytest.mark.parametrize("engine, engine_name, body", UNREAD, ids=["google", "bing"])
def test_a_page_that_was_not_read_says_so_and_names_the_zone(rsps, engine, engine_name, body):
    rsps.add(responses.POST, REQUEST_URL, body=body, status=200, content_type="application/json")
    tool = BrightDataSERP(zone="my_zone")
    call = {
        "name": tool.name,
        "args": {"query": "langchain", "search_engine": engine},
        "id": "call_1",
        "type": "tool_call",
    }

    message = tool.invoke(call)

    assert message.content == not_read(engine_name, zone="my_zone")
    assert message.status == "error"
    # Not searched again: the same request would get the same page.
    assert len(rsps.calls) == 1


@pytest.mark.parametrize("reply_format", ["concise", "full"])
def test_both_reply_formats_say_it(rsps, reply_format):
    rsps.add(responses.POST, REQUEST_URL, body=UNREAD_GOOGLE, status=200)

    reply = BrightDataSERP(reply_format=reply_format).invoke({"query": "langchain"})

    assert reply == not_read("Google")


@pytest.mark.parametrize(
    "page",
    [
        # Read: it holds the query. Google found nothing for these words.
        {"general": {"search_engine": "google", "query": "langchain"}, "input": {}},
        # Read: it holds the page's menu, as a Google jobs page did on 2026-12-01.
        {"general": {"search_engine": "google"}, "input": {}, "navigation": [{"title": "All"}]},
    ],
    ids=["holds the query", "holds the menu"],
)
def test_a_page_that_was_read_and_has_no_results_still_says_try_other_words(rsps, page):
    rsps.add(responses.POST, REQUEST_URL, body=json.dumps(page), status=200)

    reply = BrightDataSERP().invoke({"query": "langchain"})

    assert reply == 'Google returned a page with no results in it for "langchain". Try other words.'
