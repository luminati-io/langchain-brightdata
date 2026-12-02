"""The API key of every tool: stripped once, checked before any request, never repeated.

A key read from a file often ends in a line break. Some versions of requests put the
whole header, key and all, in the text of the error they raise for such a value
(requests 2.32.3: "Invalid header value b'Bearer <key>\\n'"). So the key is stripped and
checked in one place, BrightDataAPIWrapper._get_headers, and every tool takes it out of
any message it builds from an error it did not write.

The replies are the recorded ones in tests/fixtures/. No real key is used.
"""

import json
import traceback
from pathlib import Path

import pytest
import requests
import responses
from langchain_core.tools import ToolException

from langchain_brightdata import (
    BrightDataRunScraper,
    BrightDataSERP,
    BrightDataWebFetch,
    BrightDataWebScraperAPI,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"
RUN = json.loads((FIXTURES / "run_scraper" / "replies.json").read_text("utf-8"))
FETCH = json.loads((FIXTURES / "fetch-errors.json").read_text("utf-8"))
SERP = json.loads((FIXTURES / "serp-api.json").read_text("utf-8"))
SCRAPER = json.loads((FIXTURES / "web-scraper-api.json").read_text("utf-8"))

SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
REQUEST = "https://api.brightdata.com/request"
SNAPSHOT = "https://api.brightdata.com/datasets/v3/snapshot/sd_example"
# A made-up key. Its text must appear in no reply and no error.
KEY = "fake-key-0123456789abcdef"

# Each tool, the recorded reply it gets, and what it is called with.
TOOLS = {
    "run scraper": (
        BrightDataRunScraper,
        responses.POST,
        SCRAPE,
        RUN["collect done"],
        {"scraper": "gd_l1vikfnt1wgvvqz95w", "params": {"url": "https://www.linkedin.com/company/bright-data"}},
    ),
    "run scraper pickup": (
        BrightDataRunScraper,
        responses.GET,
        SNAPSHOT,
        RUN["job ready"],
        {"job_id": "sd_example"},
    ),
    "web fetch": (
        BrightDataWebFetch,
        responses.POST,
        SCRAPE,
        FETCH["dead page"],
        {"url": "https://example.com/this-page-is-missing-404"},
    ),
    "serp": (
        BrightDataSERP,
        responses.POST,
        REQUEST,
        SERP["reply"],
        {"query": "python programming language"},
    ),
    "web scraper api": (
        BrightDataWebScraperAPI,
        responses.POST,
        SCRAPE,
        SCRAPER["reply"],
        {"dataset_type": "amazon_product", "url": "https://www.amazon.com/dp/B0863TXGM3"},
    ),
}


def serve(rsps, method, url, reply):
    body = reply["body"]
    headers = reply.get("headers") or {}
    rsps.add(
        method,
        url,
        body=body if isinstance(body, str) else json.dumps(body),
        status=reply["status"],
        content_type=headers.get("content-type") or reply.get("content_type") or "application/json",
    )


def printed(error):
    """What a log that prints the error's traceback shows, causes included."""
    return "".join(traceback.format_exception(type(error), error, error.__traceback__))


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        yield mock


@pytest.mark.parametrize("name", list(TOOLS))
@pytest.mark.parametrize("ending", ["\n", "\r\n", " ", "\t\n"])
def test_a_key_that_ends_in_a_line_break_is_sent_stripped_and_never_repeated(rsps, name, ending):
    tool_class, method, url, reply, args = TOOLS[name]
    serve(rsps, method, url, reply)
    tool = tool_class(bright_data_api_key=KEY + ending)

    result = tool.invoke(args)

    assert rsps.calls[0].request.headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in str(result)


@pytest.mark.parametrize("name", list(TOOLS))
@pytest.mark.parametrize(
    "key",
    [
        "fake-key-0123\n456789abcdef",
        "fake-key-0123 456789abcdef",
        "“fake-key-0123456789abcdef”",
        "﻿fake-key-0123456789abcdef",
        "fake-key-0123456789abcdef​",
        "  \n",
    ],
)
def test_a_key_that_cannot_be_sent_is_refused_before_any_request(rsps, name, key):
    tool_class, method, url, reply, args = TOOLS[name]
    serve(rsps, method, url, reply)

    with pytest.raises(ToolException) as error:
        tool_class(bright_data_api_key=key, handle_tool_error=False).invoke(args)
    answer = tool_class(bright_data_api_key=key).invoke(args)

    assert len(rsps.calls) == 0
    assert "Nothing was sent." in str(answer)
    assert "API key" in str(answer)
    for part in ("0123", "456789abcdef"):
        assert part not in str(answer)
        assert part not in printed(error.value)


@pytest.mark.parametrize("name", list(TOOLS))
@pytest.mark.parametrize("raised", [requests.exceptions.InvalidHeader, ValueError])
def test_an_error_that_repeats_the_header_does_not_carry_the_key_out(monkeypatch, name, raised):
    # What older versions of requests raise for a key that ends in a line break: the
    # header, key and all, in the text. requests 2.32.3 lets "\n" through its own check,
    # and http.client then raises a plain ValueError with the same text. The key is
    # valid here, so the error is put in by hand at the point where requests sends.
    tool_class, _, _, _, args = TOOLS[name]

    def send(*args, **kwargs):
        raise raised(f"Invalid header value b'Bearer {KEY}\\n'")

    monkeypatch.setattr(requests, "post", send)
    monkeypatch.setattr(requests, "get", send)

    answer = tool_class(bright_data_api_key=KEY).invoke(args)
    with pytest.raises(ToolException) as error:
        tool_class(bright_data_api_key=KEY, handle_tool_error=False).invoke(args)

    assert KEY not in str(answer)
    assert KEY not in printed(error.value)


def chain(error):
    """`error` and every error behind it: __cause__ and __context__, all the way down."""
    found = []
    todo = [error]
    while todo:
        link = todo.pop()
        if link is None or any(link is seen for seen in found):
            continue
        found.append(link)
        todo += [link.__cause__, link.__context__]
    return found


def all_text(error):
    """Everything code can read from the chain of `error`: the text of each error, its
    arguments, its printed traceback, and the headers of a request it carries."""
    texts = []
    for link in chain(error):
        texts += [str(link), repr(link), repr(link.args), printed(link)]
        response = getattr(link, "response", None)
        for request in (getattr(link, "request", None), getattr(response, "request", None)):
            texts.append(repr(getattr(request, "headers", None)))
    return "\n".join(texts)


@pytest.mark.parametrize("name", list(TOOLS))
@pytest.mark.parametrize(
    "raised",
    [
        requests.exceptions.ReadTimeout,
        requests.exceptions.ConnectTimeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.SSLError,
        requests.exceptions.InvalidHeader,
        ValueError,
    ],
)
def test_the_key_is_nowhere_in_the_chain_of_the_error(monkeypatch, name, raised):
    # A context that a traceback does not print can still be read by code (a logger, an
    # error tracker): every cause and context is walked, not only what is printed.
    tool_class, _, _, _, args = TOOLS[name]

    def send(*args, **kwargs):
        raise raised(f"Invalid header value b'Bearer {KEY}\\n'")

    monkeypatch.setattr(requests, "post", send)
    monkeypatch.setattr(requests, "get", send)
    settings = {"wait_seconds": 0} if tool_class is BrightDataRunScraper else {}
    tool = tool_class(bright_data_api_key=KEY, handle_tool_error=False, **settings)

    with pytest.raises(ToolException) as error:
        tool.invoke(args)

    assert KEY not in all_text(error.value)
    # The tool error has no context of its own: it is raised after the except block.
    assert error.value.__context__ is None


def test_a_cause_with_no_key_stays_attached_without_its_hidden_context(monkeypatch):
    # The message the run tool writes for a timeout has no key, so it stays attached as the
    # cause, for debugging. The timeout it was raised from, whose text holds the key, was
    # hidden by "from None": it is cut off, not only hidden.
    def send(*args, **kwargs):
        raise requests.exceptions.ReadTimeout(f"Bearer {KEY}")

    monkeypatch.setattr(requests, "post", send)
    tool = BrightDataRunScraper(bright_data_api_key=KEY, handle_tool_error=False)

    with pytest.raises(ToolException) as error:
        tool.invoke(TOOLS["run scraper"][4])

    cause = error.value.__cause__
    assert isinstance(cause, ValueError) and "sent no reply" in str(cause)
    assert cause.__context__ is None
    assert KEY not in all_text(error.value)


def test_a_header_that_cannot_be_sent_is_not_reported_as_a_network_failure(monkeypatch):
    def send(*args, **kwargs):
        raise requests.exceptions.InvalidHeader(f"Invalid header value b'Bearer {KEY}\\n'")

    monkeypatch.setattr(requests, "post", send)
    monkeypatch.setattr(requests, "get", send)
    tool = BrightDataRunScraper(bright_data_api_key=KEY)

    start = tool.invoke({"scraper": "gd_l1vikfnt1wgvvqz95w", "params": {"url": "https://x.com"}})
    pickup = tool.invoke({"job_id": "sd_example"})

    assert start == (
        "A header of the request cannot be sent, so nothing was sent and nothing was run. "
        "Check the Bright Data API key."
    )
    assert pickup == (
        "A header of the request about job sd_example cannot be sent, so nothing was sent. "
        "Check the Bright Data API key."
    )
    for answer in (start, pickup):
        assert "billed" not in answer and "not lost" not in answer


def test_the_key_is_in_no_text_of_the_wrapper():
    tool = BrightDataRunScraper(bright_data_api_key=KEY + "\n")

    assert KEY not in repr(tool) and KEY not in str(tool.api_wrapper)
    # The key as given, line break and all, and the key as sent.
    assert tool.api_wrapper._hide_key(f"x {KEY} y {KEY}\n z") == "x [API key] y [API key] z"
