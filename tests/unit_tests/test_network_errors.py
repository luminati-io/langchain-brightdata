"""A connection that breaks reaches the agent as a plain sentence, never as Python's text.

Seen live on 2026-12-06: BrightDataWebFetch read https://example.com, and 13.4 seconds in
the connection was reset by the remote end (Windows error 10054). The agent got this as
the tool's reply:

    ('Connection aborted.', ConnectionResetError(10054, 'An existing connection was
    forcibly closed by the remote host', None, 10054, None))

Bright Data's job list showed that read ended "ready" with 1 record: the page was read
and billed, and the answer was lost on the way back.

Each error below is built the way requests and urllib3 raise it, and its own text holds
what must never reach the agent: Python's words, the error code, a key or a customer id.
No request leaves this machine.
"""

import ssl

import pytest
import requests
import responses
from langchain_core.tools import ToolException
from urllib3.exceptions import MaxRetryError, NewConnectionError, ProtocolError, ReadTimeoutError
from urllib3.exceptions import SSLError as TLSError

from langchain_brightdata import (
    BrightDataRunScraper,
    BrightDataSearchScrapers,
    BrightDataSERP,
    BrightDataWebFetch,
    _utilities,
)

SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
REQUEST = "https://api.brightdata.com/request"
ZONE = "https://api.brightdata.com/zone"
FULL_CATALOGUE = "https://docs.brightdata.com/scrapers-full.json"
SHORT_LIST = "https://docs.brightdata.com/scrapers.json"
PAGE = "https://example.com"
KEYWORD = "gd_l7q7dkf244hwjntr0/discover_by_keyword"
CABLE = {"keyword": "usb c cable"}
# The arguments of the error Windows raised live: errno, text, file name, Windows error.
RESET_BY_PEER = (
    10054,
    "An existing connection was forcibly closed by the remote host",
    None,
    10054,
    None,
)
# How urllib3 names the connection a request went out on, at the start of its errors.
POOL = "HTTPSConnectionPool(host='api.brightdata.com', port=443)"
# Words that are Python's, not the tool's. None may be in a reply.
PYTHON_TEXT = ("Connection aborted", "Error(", "Traceback", "(10054", "HTTPSConnectionPool")
# The fake key of tests/conftest.py, the word before it in a header, and a customer id.
SECRETS = ("test-key", "Bearer", "hl_0123abcd")


def reset():
    """The live failure: the connection was reset while the reply was awaited."""
    return requests.exceptions.ConnectionError(
        ProtocolError("Connection aborted.", ConnectionResetError(*RESET_BY_PEER))
    )


def cut_off():
    """The connection was reset while the reply was arriving."""
    return requests.exceptions.ChunkedEncodingError(
        ProtocolError(
            f"Connection broken: {ConnectionResetError(*RESET_BY_PEER)!r}",
            ConnectionResetError(*RESET_BY_PEER),
        )
    )


def tls_failed():
    """The secure connection failed. urllib3's text names the address it was sent to."""
    return requests.exceptions.SSLError(
        MaxRetryError(
            POOL,
            "/request?customer=hl_0123abcd",
            TLSError(ssl.SSLEOFError(8, "EOF occurred in violation of protocol (_ssl.c:1006)")),
        )
    )


def proxy_failed():
    """A proxy on the way failed. Its text holds a customer id and a key."""
    return requests.exceptions.ProxyError(
        MaxRetryError(
            POOL,
            "https://api.brightdata.com/request",
            OSError("Tunnel failed for brd-customer-hl_0123abcd, Authorization: Bearer test-key"),
        )
    )


def stalled():
    """The reply started, then stopped: requests raises a ConnectionError, not a Timeout."""
    return requests.exceptions.ConnectionError(
        ReadTimeoutError(POOL, "/request", "Read timed out. (read timeout=120)")
    )


def never_connected():
    """No connection was made: the address of Bright Data could not be looked up."""
    return requests.exceptions.ConnectionError(
        MaxRetryError(
            POOL,
            "/request",
            NewConnectionError(None, "Failed to establish a new connection: getaddrinfo failed"),
        )
    )


def undecodable():
    """The reply arrived, but its gzip could not be unpacked."""
    return requests.exceptions.ContentDecodingError(
        ProtocolError(
            "Received response with content-encoding: gzip, but failed to decode it.",
            ValueError("Error -3 while decompressing data: incorrect header check"),
        )
    )


# The three failures every changed path is pinned with, and what the reply calls each.
BROKE = {
    "reset": (reset, "the connection to Bright Data was closed before the reply arrived"),
    "cut off": (
        cut_off,
        "the connection to Bright Data was closed while the reply was arriving",
    ),
    "TLS failed": (tls_failed, "the secure connection to Bright Data failed"),
}
NAME = {"reset": "ConnectionError", "cut off": "ChunkedEncodingError", "TLS failed": "SSLError"}
# Every failure, for the test that no reply holds Python's text.
EVERY = {
    **{name: make for name, (make, _) in BROKE.items()},
    "proxy failed": proxy_failed,
    "stalled": stalled,
    "never connected": never_connected,
    "undecodable": undecodable,
}


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=True) as mock:
        yield mock


@pytest.fixture
def waits(monkeypatch):
    """Records every wait instead of sleeping."""
    seen = []
    monkeypatch.setattr(_utilities.time, "sleep", seen.append)
    return seen


@pytest.mark.parametrize("failure", EVERY)
def test_the_errors_here_hold_what_must_not_reach_the_agent(failure):
    # Without this, a reply that repeats an error's text could pass the checks below.
    text = str(EVERY[failure]())

    assert [words for words in PYTHON_TEXT + SECRETS if words in text], text


def test_the_live_error_is_built_as_requests_raised_it():
    assert str(reset()).startswith("('Connection aborted.', ConnectionResetError(10054, ")


def chain(error):
    """`error` and every error behind it: __cause__ and __context__, all the way down."""
    found, todo = [], [error]
    while todo:
        link = todo.pop()
        if link is not None and all(link is not seen for seen in found):
            found.append(link)
            todo += [link.__cause__, link.__context__]
    return found


# BrightDataWebFetch: the request that reads the page. No job id is known at that point:
# the Fetch API sends it in the reply that was lost.

FETCH_LOST = (
    "Could not read https://example.com: {what}. Bright Data may already have read the page "
    "and billed for it, and its job id is not known: reading the page again starts a new "
    "paid read. [{name}]"
)


def test_the_reset_seen_live_reaches_the_agent_as_a_plain_sentence(rsps):
    rsps.add(responses.POST, SCRAPE, body=reset())

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        "Could not read https://example.com: the connection to Bright Data was closed before "
        "the reply arrived. Bright Data may already have read the page and billed for it, and "
        "its job id is not known: reading the page again starts a new paid read. "
        "[ConnectionError]"
    )


@pytest.mark.parametrize("broke", BROKE)
def test_web_fetch_says_what_broke_and_that_the_read_may_be_billed(rsps, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, SCRAPE, body=make())

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == FETCH_LOST.format(what=what, name=NAME[broke])
    # The read is not sent again: a second one would be billed again.
    assert len(rsps.calls) == 1


def test_a_developer_gets_the_same_sentence_and_no_requests_error_behind_it(rsps):
    # The requests error carries the request, and so the key in its headers.
    rsps.add(responses.POST, SCRAPE, body=reset())

    with pytest.raises(ToolException) as error:
        BrightDataWebFetch(handle_tool_error=False).invoke({"url": PAGE})

    assert str(error.value) == FETCH_LOST.format(what=BROKE["reset"][1], name="ConnectionError")
    assert not [link for link in chain(error.value) if isinstance(link, requests.RequestException)]


# BrightDataSERP. The tool does not send a search again after its connection broke.

SEARCH_LOST = (
    'Google search for "pizza" failed {tries}: {what}. Bright Data may already have run the '
    "search and billed for it: searching again can bill a second time. [{name}]"
)


@pytest.mark.parametrize("broke", BROKE)
def test_a_search_that_breaks_is_not_retried_and_may_be_billed(rsps, waits, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, REQUEST, body=make())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == SEARCH_LOST.format(tries="and was not retried", what=what, name=NAME[broke])
    assert len(rsps.calls) == 1
    assert waits == []


@pytest.mark.parametrize("broke", BROKE)
def test_a_search_that_breaks_while_a_new_zone_starts_counts_every_try(rsps, waits, broke):
    # The account had no zone: the first search said so, and the zone was created.
    make, what = BROKE[broke]
    rsps.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
    rsps.add(responses.POST, ZONE, json={"zone": {"created": "2026-11-26"}}, status=200)
    rsps.add(responses.POST, REQUEST, body=make())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == SEARCH_LOST.format(tries="after 2 tries", what=what, name=NAME[broke])
    assert len(rsps.calls) == 3


@pytest.mark.parametrize("broke", BROKE)
def test_a_second_try_that_breaks_keeps_the_reason_of_the_first(rsps, waits, broke):
    make, _ = BROKE[broke]
    rsps.add(
        responses.POST,
        REQUEST,
        body="",
        status=200,
        headers={"x-brd-error": "google_captcha detected"},
    )
    rsps.add(responses.POST, REQUEST, body=make())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == (
        'Google search for "pizza" failed after 2 tries (Bright Data replied: HTTP 200: '
        "google_captcha detected). You can search again after 15 seconds, or reword the query."
    )
    assert waits == [15]


@pytest.mark.parametrize("broke", BROKE)
def test_a_zone_creation_that_breaks_says_the_search_did_not_run(rsps, waits, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
    rsps.add(responses.POST, ZONE, body=make())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == (
        'Bright Data did not find the search zone "serp", and the request to create it '
        f"failed: {what}. The zone may have been created. The search was sent once and did "
        "not run, so nothing was billed for it: try it again in a minute. "
        f"[{NAME[broke]}]"
    )
    # No search is sent after it: the zone may not exist.
    assert len(rsps.calls) == 2
    assert waits == []


# BrightDataSearchScrapers reads public files on docs.brightdata.com, which are free.


@pytest.mark.parametrize("broke", BROKE)
def test_the_scraper_catalogue_says_what_broke(rsps, broke):
    make, what = BROKE[broke]
    rsps.add(responses.GET, FULL_CATALOGUE, body=make())
    rsps.add(responses.GET, SHORT_LIST, body=make())

    result = BrightDataSearchScrapers().invoke({"query": "amazon"})

    said = f"{what.replace(' to Bright Data', '')} [{NAME[broke]}]"
    assert result == (
        f"Could not load the Bright Data scraper catalogue from {FULL_CATALOGUE} ({said}) or "
        f"from {SHORT_LIST} ({said}). Try again in a moment."
    )


# BrightDataRunScraper: the request that starts a run, which is billed per record.


@pytest.mark.parametrize("broke", BROKE)
def test_a_run_that_breaks_may_be_billed_and_is_not_sent_again(rsps, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, SCRAPE, body=make())

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})

    assert result == (
        f"Could not run {KEYWORD}: {what}. The job may have started and may be billed, and its "
        "job_id is not known. The request was not sent again: calling again starts a new paid "
        f"run. [{NAME[broke]}]"
    )
    assert len(rsps.calls) == 1


# A header that cannot be sent is refused while the request is built: nothing left, so
# nothing can be billed.


@pytest.mark.parametrize(
    "tool, args, url, said",
    [
        (
            BrightDataWebFetch,
            {"url": PAGE},
            SCRAPE,
            "Could not read https://example.com: a header of the request cannot be sent, so "
            "nothing was sent. Check the Bright Data API key.",
        ),
        (
            BrightDataSERP,
            {"query": "pizza"},
            REQUEST,
            'Google search for "pizza" failed: a header of the request cannot be sent, so '
            "nothing was sent. Check the Bright Data API key.",
        ),
    ],
)
def test_a_header_that_cannot_be_sent_is_not_called_a_broken_connection(
    rsps, tool, args, url, said
):
    rsps.add(responses.POST, url, body=requests.exceptions.InvalidHeader("Bearer test-key\n"))

    assert tool().invoke(args) == said


# Every path, with every kind of failure.


def fetch(rsps, error):
    rsps.add(responses.POST, SCRAPE, body=error)
    return BrightDataWebFetch().invoke({"url": PAGE})


def search(rsps, error):
    rsps.add(responses.POST, REQUEST, body=error)
    return BrightDataSERP().invoke({"query": "pizza"})


def create_zone(rsps, error):
    rsps.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
    rsps.add(responses.POST, ZONE, body=error)
    return BrightDataSERP().invoke({"query": "pizza"})


def find_scrapers(rsps, error):
    rsps.add(responses.GET, FULL_CATALOGUE, body=error)
    rsps.add(responses.GET, SHORT_LIST, body=error)
    return BrightDataSearchScrapers().invoke({"query": "amazon"})


def run_scraper(rsps, error):
    rsps.add(responses.POST, SCRAPE, body=error)
    return BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})


PATHS = {
    "web fetch": fetch,
    "search": search,
    "search, zone creation": create_zone,
    "search scrapers": find_scrapers,
    "run scraper": run_scraper,
}


@pytest.mark.parametrize("failure", EVERY)
@pytest.mark.parametrize("path", PATHS)
def test_no_reply_holds_pythons_text_or_a_secret(rsps, waits, path, failure):
    result = PATHS[path](rsps, EVERY[failure]())

    assert isinstance(result, str) and result.strip()
    assert not [words for words in PYTHON_TEXT + SECRETS if words in result], result


@pytest.mark.parametrize(
    "failure, words",
    [
        (reset, "the connection to Bright Data was closed before the reply arrived"),
        (cut_off, "the connection to Bright Data was closed while the reply was arriving"),
        (tls_failed, "the secure connection to Bright Data failed"),
        (proxy_failed, "the proxy between this machine and Bright Data failed"),
        (stalled, "the connection to Bright Data failed"),
        (never_connected, "the connection to Bright Data failed"),
        (undecodable, "the reply from Bright Data arrived but could not be decoded"),
        (
            lambda: requests.exceptions.ConnectTimeout("x"),
            "no connection to Bright Data could be made in time",
        ),
        (lambda: requests.exceptions.ReadTimeout("x"), "Bright Data sent no reply in time"),
        (lambda: requests.exceptions.TooManyRedirects("x"), "the request to Bright Data failed"),
    ],
)
def test_each_kind_of_failure_gets_words_that_hold_for_it(failure, words):
    assert _utilities._network_failure(failure()) == words


@pytest.mark.parametrize(
    "failure, words",
    [
        (reset, "the connection was closed before the reply arrived"),
        (proxy_failed, "the proxy failed"),
        (undecodable, "the reply arrived but could not be decoded"),
        (
            lambda: requests.exceptions.ConnectTimeout("x"),
            "no connection could be made in 30 seconds",
        ),
        (lambda: requests.exceptions.ReadTimeout("x"), "no reply came in 30 seconds"),
    ],
)
def test_the_words_can_leave_out_where_the_request_went(failure, words):
    assert _utilities._network_failure(failure(), to=None, seconds=30) == words
