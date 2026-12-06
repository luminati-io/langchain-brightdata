"""A 502 from Bright Data: the tool sends the request once more.

A 502 is a server error at Bright Data's end, and the next request often works. Bright
Data's own MCP server retries once in the same case. No 502 has been captured from the
Fetch API yet, so its body here is made up; only the status matters to the tool.
"""

import json

import pytest
import requests
import responses

from langchain_brightdata import BrightDataWebFetch, _utilities

SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
PROGRESS = "https://api.brightdata.com/datasets/v3/progress/sd_example"
SNAPSHOT = "https://api.brightdata.com/datasets/v3/snapshot/sd_example"
PAGE = "https://example.com"
MARKDOWN = "This domain is for use in documentation examples without needing permission."
PAGE_REPLY = json.dumps([{"markdown": MARKDOWN, "input": {"url": PAGE}}])


class Clock:
    """Stands in for the time module: sleeping moves the clock and takes no real time."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(_utilities, "time", clock)
    return clock


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=True) as mock:
        yield mock


def scrape(rsps, body, status=200, headers=None):
    rsps.add(responses.POST, SCRAPE, body=body, status=status, headers=headers)


def posts(rsps):
    return [call for call in rsps.calls if call.request.method == "POST"]


def test_a_502_then_a_page_returns_the_page(rsps, clock):
    scrape(rsps, "Bad Gateway", 502)
    scrape(rsps, PAGE_REPLY)

    assert BrightDataWebFetch().invoke({"url": PAGE}) == MARKDOWN
    assert len(posts(rsps)) == 2
    assert posts(rsps)[0].request.body == posts(rsps)[1].request.body
    assert clock.slept == [2]


def test_two_502s_report_the_second_as_sent(rsps, clock):
    scrape(rsps, "first", 502)
    scrape(rsps, "second", 502)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == f"Could not read {PAGE} (Bright Data replied: HTTP 502: second)."
    assert len(posts(rsps)) == 2


def test_only_one_retry_is_sent(rsps, clock):
    scrape(rsps, "Bad Gateway", 502)  # reused for every request

    BrightDataWebFetch().invoke({"url": PAGE})

    assert len(posts(rsps)) == 2


@pytest.mark.parametrize(
    "error, what",
    [
        (requests.exceptions.ReadTimeout("no reply"), "Bright Data sent no reply in time"),
        (requests.exceptions.ConnectionError("reset"), "the connection to Bright Data failed"),
    ],
)
def test_a_retry_with_no_reply_says_it_may_be_billed(rsps, clock, error, what):
    # The second request was sent, or may have been: it can start a paid read, as the
    # first can. More in test_network_errors.py.
    scrape(rsps, "Bad Gateway", 502)
    rsps.add(responses.POST, SCRAPE, body=error)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE} after 2 tries (Bright Data replied to the first: HTTP 502: Bad "
        f"Gateway): on the second, {what}. Bright Data may already have read the page and "
        "billed for it, and its job id is not known: reading the page again starts a new paid "
        f"read. [{type(error).__name__}]"
    )
    assert len(posts(rsps)) == 2


def test_the_wait_is_the_one_bright_data_names(rsps, clock):
    scrape(rsps, "Bad Gateway", 502, headers={"Retry-After": "5"})
    scrape(rsps, PAGE_REPLY)

    BrightDataWebFetch().invoke({"url": PAGE})

    assert clock.slept == [5]


def test_a_retry_that_answers_202_is_followed(rsps, clock):
    scrape(rsps, "Bad Gateway", 502)
    scrape(rsps, json.dumps({"snapshot_id": "sd_example", "message": "still running"}), 202)
    rsps.add(responses.GET, PROGRESS, json={"status": "ready", "snapshot_id": "sd_example"})
    rsps.add(responses.GET, SNAPSHOT, body=PAGE_REPLY)

    assert BrightDataWebFetch().invoke({"url": PAGE}) == MARKDOWN


@pytest.mark.parametrize("status", [400, 401, 403, 404, 429, 500, 503, 504])
def test_other_errors_are_not_retried(rsps, clock, status):
    scrape(rsps, "no", status)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == f"Could not read {PAGE} (Bright Data replied: HTTP {status}: no)."
    assert len(posts(rsps)) == 1
    assert clock.slept == []


def test_the_retry_gets_only_the_time_that_is_left(rsps, clock):
    scrape(rsps, "Bad Gateway", 502)
    scrape(rsps, PAGE_REPLY)

    BrightDataWebFetch(timeout=30).invoke({"url": PAGE})

    assert [call.request.req_kwargs["timeout"] for call in posts(rsps)] == [30, 28]


@pytest.mark.parametrize("limit", [1, 2])
def test_no_retry_when_the_limit_leaves_no_time(rsps, clock, limit):
    scrape(rsps, "Bad Gateway", 502)

    result = BrightDataWebFetch(timeout=limit).invoke({"url": PAGE})

    assert result == f"Could not read {PAGE} (Bright Data replied: HTTP 502: Bad Gateway)."
    assert len(posts(rsps)) == 1
    assert clock.slept == []
