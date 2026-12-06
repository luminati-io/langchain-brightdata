"""A slow page: the Fetch API answers 202 with a snapshot id, and the tool follows it.

The API holds a request for about a minute. Then it answers 202 and goes on reading the
page. The tool used to give up after 45 seconds, before that answer could arrive, and it
dropped the 202 with a guess ("likely blocked or very slow") about a page that was fine.

The replies come from tests/fixtures/fetch-snapshot.json, captured live on 2026-11-30:
the 202 of the first request, and the /progress and /snapshot replies that follow it.
One reply could not be captured and is written from Bright Data's docs: a progress reply
with the status "failed" or "canceled".
https://docs.brightdata.com/api-reference/scrapers/management-apis/monitor-progress
"""

import json
from pathlib import Path

import pytest
import requests
import responses

from langchain_brightdata import BrightDataWebFetch, _utilities
from langchain_brightdata._utilities import BrightDataWebFetchAPIWrapper

API = "https://api.brightdata.com/datasets/v3"
SCRAPE = f"{API}/scrape"
PROGRESS = f"{API}/progress/sd_example"
SNAPSHOT = f"{API}/snapshot/sd_example"
PAGE = "https://example.com"
MARKDOWN = "This domain is for use in documentation examples without needing permission."
SAID = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "fetch-snapshot.json").read_text("utf-8")
)
STILL_RUNNING = SAID["scrape still running"]["body"]
RUNNING = SAID["progress running"]["body"]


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


@pytest.fixture
def loose():
    """For a run that can end before every prepared reply is used."""
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        yield mock


def still_running(rsps, headers=None):
    """The real 202 body. Its Retry-After (10 when captured) is left out unless a test sets it."""
    rsps.add(responses.POST, SCRAPE, body=STILL_RUNNING, status=202, headers=headers)


def said(rsps, url, name):
    reply = SAID[name]
    rsps.add(
        responses.GET, url, body=reply["body"], status=reply["status"], headers=reply["headers"]
    )


def page_is_ready(rsps):
    rsps.add(responses.GET, SNAPSHOT, json=[{"markdown": MARKDOWN, "input": {"url": PAGE}}])


def asked(rsps):
    return [call.request.url.split("?")[0].replace(API, "") for call in rsps.calls]


def timeouts(rsps):
    return [call.request.req_kwargs.get("timeout") for call in rsps.calls]


def test_a_slow_page_is_followed_until_it_is_ready(rsps, clock):
    still_running(rsps)
    said(rsps, PROGRESS, "progress starting")
    said(rsps, PROGRESS, "progress running")
    said(rsps, PROGRESS, "progress ready")
    page_is_ready(rsps)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == MARKDOWN
    assert asked(rsps) == [
        "/scrape",
        "/progress/sd_example",
        "/progress/sd_example",
        "/progress/sd_example",
        "/snapshot/sd_example",
    ]
    assert rsps.calls[-1].request.params == {"format": "json"}
    assert all(call.request.headers["Authorization"] == "Bearer test-key" for call in rsps.calls)


def test_the_wait_between_requests_is_the_one_bright_data_names(rsps, clock):
    still_running(rsps, headers={"Retry-After": "10"})
    said(rsps, PROGRESS, "progress starting")  # Retry-After: 5
    said(rsps, PROGRESS, "progress running")  # Retry-After: 1
    said(rsps, PROGRESS, "progress ready")
    page_is_ready(rsps)

    BrightDataWebFetch().invoke({"url": PAGE})

    assert clock.slept == [10, 5, 1]


@pytest.mark.parametrize(
    "header, wait",
    [(None, 2), ("soon", 2), ("", 2), ("0", 2), ("-5", 2), ("nan", 2), ("inf", 2), ("600", 10)],
)
def test_a_missing_or_odd_wait_falls_back_to_our_own(rsps, clock, header, wait):
    still_running(rsps, headers=None if header is None else {"Retry-After": header})
    said(rsps, PROGRESS, "progress ready")
    page_is_ready(rsps)

    BrightDataWebFetch().invoke({"url": PAGE})

    assert clock.slept == [wait]


def test_the_first_request_waits_longer_than_the_minute_bright_data_holds_it(rsps, clock):
    rsps.add(responses.POST, SCRAPE, json=[{"markdown": MARKDOWN}])

    BrightDataWebFetch().invoke({"url": PAGE})

    assert timeouts(rsps) == [70]


def test_a_page_that_is_never_ready_ends_at_the_limit_with_the_last_reply(rsps, clock):
    still_running(rsps)
    said(rsps, PROGRESS, "progress running")

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE} within 120 seconds (Bright Data replied: HTTP 200: {RUNNING})."
    )
    assert clock.now - 1000.0 <= 120
    assert "likely" not in result and "blocked" not in result


def test_the_limit_is_set_on_the_tool(rsps, clock):
    still_running(rsps)
    said(rsps, PROGRESS, "progress running")

    result = BrightDataWebFetch(timeout=30).invoke({"url": PAGE})

    assert result.startswith(f"Could not read {PAGE} within 30 seconds (Bright Data replied: ")
    assert clock.now - 1000.0 <= 30
    assert timeouts(rsps)[0] == 30


def test_the_limit_reaches_a_tool_created_with_a_key(rsps, clock):
    still_running(rsps)
    said(rsps, PROGRESS, "progress running")

    tool = BrightDataWebFetch(bright_data_api_key="another-key", timeout=20)

    assert "within 20 seconds" in tool.invoke({"url": PAGE})
    assert rsps.calls[-1].request.headers["Authorization"] == "Bearer another-key"


def test_no_request_is_given_more_than_the_time_that_is_left(rsps, clock):
    still_running(rsps)
    said(rsps, PROGRESS, "progress running")

    BrightDataWebFetch(timeout=40).invoke({"url": PAGE})

    start = 1000.0
    # The first follow-up goes out 2 seconds in, then one each second (Retry-After: 1).
    left = [40 - 2 - n for n in range(len(rsps.calls) - 1)]
    assert timeouts(rsps)[1:] == [min(30, seconds) for seconds in left]
    assert clock.now - start <= 40


def test_a_limit_shorter_than_the_first_wait_says_what_was_last_replied(rsps, clock):
    still_running(rsps)

    result = BrightDataWebFetch(timeout=1).invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE} within 1 seconds (Bright Data replied: HTTP 202: {STILL_RUNNING})."
    )
    assert asked(rsps) == ["/scrape"]


@pytest.mark.parametrize("status", ["failed", "canceled", "cancelled"])
def test_a_request_that_bright_data_ended_stops_at_once(rsps, clock, status):
    still_running(rsps)
    body = json.dumps({"status": status, "snapshot_id": "sd_example", "error_message": "x"})
    rsps.add(responses.GET, PROGRESS, body=body)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE}: Bright Data ended the request "
        f"(Bright Data replied: HTTP 200: {body})."
    )
    assert asked(rsps) == ["/scrape", "/progress/sd_example"]


def test_a_dead_page_found_late_is_reported_like_one_found_at_once(rsps, clock):
    still_running(rsps)
    said(rsps, PROGRESS, "progress ready")
    said(rsps, SNAPSHOT, "snapshot of a dead page")

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE}: The navigation resulted in a dead page (404 status code) "
        "(dead_page)"
    )


def test_a_snapshot_that_is_ready_but_not_yet_served_is_asked_for_again(rsps, clock):
    still_running(rsps)
    said(rsps, PROGRESS, "progress ready")
    said(rsps, SNAPSHOT, "snapshot running")  # 202, Retry-After: 30
    page_is_ready(rsps)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == MARKDOWN
    assert clock.slept == [2, 10]
    assert asked(rsps)[-3:] == [
        "/snapshot/sd_example",
        "/progress/sd_example",
        "/snapshot/sd_example",
    ]


@pytest.mark.parametrize("url", [PROGRESS, SNAPSHOT])
def test_an_error_while_following_carries_bright_datas_status_and_text(rsps, clock, url):
    still_running(rsps)
    if url == SNAPSHOT:
        said(rsps, PROGRESS, "progress ready")
    said(rsps, url, "unknown snapshot id")

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE} (Bright Data replied: HTTP 404: Snapshot does not exist)."
    )


def test_a_follow_up_request_with_no_reply_is_asked_again(rsps, clock):
    still_running(rsps)
    rsps.add(responses.GET, PROGRESS, body=requests.exceptions.ReadTimeout("no reply"))
    said(rsps, PROGRESS, "progress ready")
    page_is_ready(rsps)

    assert BrightDataWebFetch().invoke({"url": PAGE}) == MARKDOWN


def test_follow_up_requests_that_never_reply_end_at_the_limit(rsps, clock):
    still_running(rsps)
    rsps.add(responses.GET, PROGRESS, body=requests.exceptions.ReadTimeout("no reply"))

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE} within 120 seconds "
        f"(Bright Data replied: HTTP 202: {STILL_RUNNING})."
    )


@pytest.mark.parametrize(
    "body",
    [
        '{"message": "still running"}',
        '{"snapshot_id": ""}',
        '{"snapshot_id": 7}',
        "[]",
        "wait",
        # An id is used in the address of the next requests, so only a plain one is followed.
        '{"snapshot_id": "../../zone?x=1#"}',
        '{"snapshot_id": ".."}',
        '{"snapshot_id": "sd_abc/cancel"}',
        '{"snapshot_id": "sd abc"}',
    ],
)
def test_still_running_with_no_usable_snapshot_id_cannot_be_followed(rsps, clock, body):
    rsps.add(responses.POST, SCRAPE, body=body, status=202)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE}: the reply holds no snapshot id to ask again with "
        f"(Bright Data replied: HTTP 202: {body})."
    )
    assert clock.slept == []
    assert len(rsps.calls) == 1


def test_no_first_reply_in_time_says_the_read_may_be_billed(rsps, clock):
    # The request was sent: Bright Data may have started the read, and its id is in the
    # reply that did not come.
    rsps.add(responses.POST, SCRAPE, body=requests.exceptions.ReadTimeout("slow"))

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE}: Bright Data sent no reply in 70 seconds. Bright Data may "
        "already have read the page and billed for it, and its job id is not known: reading "
        "the page again starts a new paid read. [ReadTimeout]"
    )
    assert len(rsps.calls) == 1


def test_a_long_reply_is_cut_in_the_message(rsps, clock):
    rsps.add(responses.POST, SCRAPE, body="x" * 5000, status=202)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert "HTTP 202: " + "x" * 600 + "...)." in result
    assert len(result) < 800


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_the_limit_must_be_a_number_of_seconds_above_zero(timeout):
    # Without this, a limit of infinity would wait for ever.
    with pytest.raises(ValueError):
        BrightDataWebFetch(timeout=timeout)
    with pytest.raises(ValueError, match="timeout must be a number of seconds above 0"):
        BrightDataWebFetchAPIWrapper().fetch_page(PAGE, timeout=timeout)


class SlowClock(Clock):
    """A clock on which every request takes `seconds`, however short its own limit is."""

    def __init__(self, rsps, seconds):
        super().__init__()
        self.sent_with_time_left = []

        def took(request):
            if "/scrape" not in request.url:
                self.sent_with_time_left.append(self.deadline - self.now)
            self.now += seconds
            return request

        self.took = took


@pytest.mark.parametrize("limit", [5, 12, 30, 61.5, 120])
@pytest.mark.parametrize("request_takes", [0.4, 1, 3.7])
def test_no_request_is_sent_and_no_wait_starts_after_the_limit(
    loose, monkeypatch, limit, request_takes
):
    rsps = loose
    clock = SlowClock(rsps, request_takes)
    monkeypatch.setattr(_utilities, "time", clock)
    clock.deadline = clock.now + limit
    real_send = requests.Session.send

    def send(self, request, **kwargs):
        return real_send(self, clock.took(request), **kwargs)

    monkeypatch.setattr(requests.Session, "send", send)
    still_running(rsps)
    said(rsps, PROGRESS, "progress ready")
    said(rsps, SNAPSHOT, "snapshot running")

    result = BrightDataWebFetch(timeout=limit).invoke({"url": PAGE})

    assert f"within {limit:g} seconds" in result
    assert all(seconds > 0 for seconds in clock.sent_with_time_left)
    assert all(timeout > 0 for timeout in timeouts(rsps))
    # Only a request that was already on its way can pass the limit.
    assert clock.now - clock.deadline <= request_takes


@pytest.mark.parametrize("status", ["Ready", "READY", " ready "])
def test_the_status_is_read_whatever_its_case(rsps, clock, status):
    still_running(rsps)
    rsps.add(responses.GET, PROGRESS, json={"status": status, "snapshot_id": "sd_example"})
    page_is_ready(rsps)

    assert BrightDataWebFetch().invoke({"url": PAGE}) == MARKDOWN


@pytest.mark.parametrize(
    "error",
    [
        requests.exceptions.ConnectionError("connection reset"),
        requests.exceptions.ChunkedEncodingError("cut off"),
        requests.exceptions.ReadTimeout("no reply"),
    ],
)
def test_a_broken_connection_while_following_does_not_lose_the_page(rsps, clock, error):
    still_running(rsps)
    rsps.add(responses.GET, PROGRESS, body=error)
    said(rsps, PROGRESS, "progress ready")
    rsps.add(responses.GET, SNAPSHOT, body=error)
    said(rsps, PROGRESS, "progress ready")
    page_is_ready(rsps)

    assert BrightDataWebFetch().invoke({"url": PAGE}) == MARKDOWN


@pytest.mark.parametrize(
    "seconds, written", [(120.0, "120"), (2.5, "2.5"), (70, "70"), (1234567.0, "1234567")]
)
def test_seconds_are_written_in_full(seconds, written):
    assert _utilities._seconds(seconds) == written
