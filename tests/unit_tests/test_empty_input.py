"""An empty input is refused before any request, with one sentence that says what to give.

"Empty" is text that is empty or holds only whitespace. Found on 0.3.0rc1: BrightDataSERP
sent a search for it and BrightDataWebFetch asked for the page at it, both through paid
APIs, and BrightDataSearchScrapers downloaded the catalogue to answer "No scraper matched".
BrightDataRunScraper already refused its empty inputs: its sentences are pinned here as
they were.

empty_inputs() is the table of cases. Every tool the package exports has rows in it, and
the last test fails for a tool that has none.
"""

import asyncio
import sys
from pathlib import Path

import pytest
import requests
import responses
from langchain_core.tools import BaseTool

import langchain_brightdata
from langchain_brightdata import (
    BrightDataRunScraper,
    BrightDataSearchScrapers,
    BrightDataSERP,
    BrightDataSERPAPIWrapper,
    BrightDataWebFetch,
    BrightDataWebFetchAPIWrapper,
)

SEARCH = "https://api.brightdata.com/request"
SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
CATALOGUE = "https://docs.brightdata.com/scrapers-full.json"
FIXTURES = Path(__file__).parents[1] / "fixtures"
# Seven real entries of the catalogue, downloaded on 2026-12-02 (see test_search_scrapers.py).
RECORDED_CATALOGUE = (FIXTURES / "search_scrapers" / "scrapers-full.json").read_bytes()
# What the fake replies hold: one search result and one page.
FOUND = "https://example.org/pizza"
PAGE = "https://example.com"
PAGE_TEXT = "This domain is for use in documentation examples."
# A scraper as BrightDataRunScraper takes it, and an input for it.
WALMART = "gd_l95fol7l1ru6rlo116/collect_by_url"
PRODUCT = {"url": "https://www.walmart.com/ip/123"}

# Empty: no text at all, or whitespace only.
BLANKS = ["", " ", "   ", "\t\n"]

NO_QUERY = "query is empty. Give the words to search for. Nothing was sent."
NO_URL = (
    "url is empty. Give the full URL of the page to read, such as https://example.com. "
    "Nothing was sent."
)
NO_KEYWORDS = (
    "query is empty. Give 1 to 3 simple keywords, such as the site name (for example "
    '"amazon" or "linkedin profiles"). Nothing was sent.'
)
# The two sentences of BrightDataRunScraper, as they were before the other tools refused.
NOTHING_TO_RUN = (
    "Give scraper and params to run a scraper (brightdata_search_scrapers lists them), or "
    "job_id to pick up a job that was still running. Nothing was run."
)
# With no catalogue in memory, as every test starts. After a search in the same process
# the sentence names the inputs instead: test_run_scraper.py has those.
NO_VALUE = (
    'params holds no value. Give a value for each name in "params" of the '
    "gd_l95fol7l1ru6rlo116/collect_by_url option of brightdata_search_scrapers, or, when "
    '"params" is [], for at least one name in its "optional". Nothing was run.'
)


def empty_inputs():
    """The table: (tool, a call that leaves its main input empty, the whole reply)."""
    for blank in BLANKS:
        yield BrightDataSERP, {"query": blank}, NO_QUERY
        yield BrightDataWebFetch, {"url": blank}, NO_URL
        # start asks for a later part of the page: an empty url is refused all the same.
        yield BrightDataWebFetch, {"url": blank, "start": 5}, NO_URL
        yield BrightDataSearchScrapers, {"query": blank}, NO_KEYWORDS
        yield BrightDataRunScraper, {"scraper": blank, "params": PRODUCT}, NOTHING_TO_RUN
        yield BrightDataRunScraper, {"scraper": WALMART, "params": {"url": blank}}, NO_VALUE
        yield BrightDataRunScraper, {"job_id": blank}, NOTHING_TO_RUN
    yield BrightDataRunScraper, {"scraper": WALMART, "params": {}}, NO_VALUE
    yield BrightDataRunScraper, {}, NOTHING_TO_RUN


# The same tools with something to work on: (tool, input, the one request it sends, a piece
# of the fake reply that its answer holds). Spaces around an input do not make it empty.
REAL_INPUTS = [
    (BrightDataSERP, {"query": "pizza"}, f"POST {SEARCH}", FOUND),
    (BrightDataSERP, {"query": "  pizza  "}, f"POST {SEARCH}", FOUND),
    (BrightDataWebFetch, {"url": PAGE}, f"POST {SCRAPE}", PAGE_TEXT),
    (BrightDataWebFetch, {"url": f"  {PAGE}  "}, f"POST {SCRAPE}", PAGE_TEXT),
    (BrightDataSearchScrapers, {"query": "walmart"}, f"GET {CATALOGUE}", "Walmart - products"),
    (BrightDataSearchScrapers, {"query": "  walmart  "}, f"GET {CATALOGUE}", "Walmart - products"),
    (BrightDataRunScraper, {"scraper": WALMART, "params": PRODUCT}, f"POST {SCRAPE}", PAGE_TEXT),
]


def named(rows):
    """The rows as pytest takes them, each case named after its tool and its input."""
    return [pytest.param(*row, id=f"{row[0].__name__} {row[1]}") for row in rows]


@pytest.fixture
def rsps():
    """A fake reply for the search, for the page read (a scraper run has the same address)
    and for the catalogue, so a tool that does send its request gets an answer. Every
    request is recorded, with or without a reply: the controls below show both."""
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.add(responses.POST, SEARCH, json={"organic": [{"link": FOUND, "title": "Pizza"}]})
        mock.add(responses.POST, SCRAPE, json=[{"markdown": PAGE_TEXT}])
        mock.add(
            responses.GET, CATALOGUE, body=RECORDED_CATALOGUE, content_type="application/json"
        )
        yield mock


def sent(rsps):
    """Every request that was sent, as "METHOD address" with the query string left out."""
    return [f"{call.request.method} {call.request.url.split('?')[0]}" for call in rsps.calls]


@pytest.mark.parametrize("tool_class, args, refusal", named(empty_inputs()))
def test_an_empty_input_is_refused_and_nothing_is_sent(rsps, tool_class, args, refusal):
    reply = tool_class().invoke(args)

    assert sent(rsps) == []
    assert reply == refusal


@pytest.mark.parametrize("tool_class, args, refusal", named(empty_inputs()))
def test_the_refusal_reaches_an_agent_as_a_readable_error(rsps, tool_class, args, refusal):
    # Agent executors call the tool with a tool call and hand the model the message
    # that comes back.
    tool = tool_class()
    call = {"name": tool.name, "args": args, "id": "call_1", "type": "tool_call"}

    message = tool.invoke(call)

    assert message.content == refusal
    assert message.status == "error"
    assert sent(rsps) == []


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio needs a TCP socket pair on Windows, which the offline tests block",
)
@pytest.mark.parametrize("tool_class, args, refusal", named(empty_inputs()))
def test_an_async_call_is_refused_too(rsps, tool_class, args, refusal):
    reply = asyncio.run(tool_class().ainvoke(args))

    assert sent(rsps) == []
    assert reply == refusal


# A tool takes its main input as plain text too, with no dict around it: tool.invoke("pizza").
# Empty, it gets the same sentence. BrightDataRunScraper takes plain text as the scraper.
PLAIN_TEXT_REFUSALS = {
    BrightDataSERP: NO_QUERY,
    BrightDataWebFetch: NO_URL,
    BrightDataSearchScrapers: NO_KEYWORDS,
    BrightDataRunScraper: NOTHING_TO_RUN,
}


@pytest.mark.parametrize("blank", BLANKS, ids=repr)
@pytest.mark.parametrize("tool_class", PLAIN_TEXT_REFUSALS)
def test_an_empty_input_given_as_plain_text_is_refused_too(rsps, tool_class, blank):
    reply = tool_class().invoke(blank)

    assert sent(rsps) == []
    assert reply == PLAIN_TEXT_REFUSALS[tool_class]


# The wrappers are public too. A developer who calls one gets the same sentence, raised.


@pytest.mark.parametrize("blank", BLANKS, ids=repr)
def test_the_search_wrapper_refuses_an_empty_query_when_called_directly(rsps, blank):
    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results(blank)

    assert sent(rsps) == []
    assert str(error.value) == NO_QUERY


@pytest.mark.parametrize("blank", BLANKS, ids=repr)
def test_the_fetch_wrapper_refuses_an_empty_url_when_called_directly(rsps, blank):
    with pytest.raises(ValueError) as error:
        BrightDataWebFetchAPIWrapper().fetch_page(blank)

    assert sent(rsps) == []
    assert str(error.value) == NO_URL


# Controls. They show that "nothing was sent" above cannot pass by accident: a request
# that is sent is answered and recorded.


@pytest.mark.parametrize("tool_class, args, request_sent, holds", named(REAL_INPUTS))
def test_an_input_that_holds_something_is_still_sent(rsps, tool_class, args, request_sent, holds):
    reply = tool_class().invoke(args)

    assert sent(rsps) == [request_sent]
    assert holds in reply


def test_a_request_with_no_fake_reply_is_recorded_too(rsps):
    # Not every address has a fake reply: the job addresses of BrightDataRunScraper have
    # none. The address here is a closed local port, so even a broken harness sends
    # nothing to Bright Data.
    with pytest.raises(requests.exceptions.ConnectionError):
        requests.get("http://127.0.0.1:9/no-fake-reply", timeout=5)

    assert sent(rsps) == ["GET http://127.0.0.1:9/no-fake-reply"]


def test_every_tool_the_package_exports_is_in_the_table():
    exported = [getattr(langchain_brightdata, name) for name in langchain_brightdata.__all__]
    tools = [item for item in exported if isinstance(item, type) and issubclass(item, BaseTool)]

    # A tool added to the package fails here until empty_inputs() has a row for it.
    assert {tool.__name__ for tool, _, _ in empty_inputs()} == {tool.__name__ for tool in tools}
