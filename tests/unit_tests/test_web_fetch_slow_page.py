"""A slow page: the Fetch API answers 202 with a snapshot id, and the tool follows it.

The API holds a request for about a minute. Then it answers 202 and goes on reading the
page. The tool used to give up after 45 seconds, before that answer could arrive, and it
dropped the 202 with a guess ("likely blocked or very slow") about a page that was fine.

The /progress and /snapshot replies come from tests/fixtures/fetch-snapshot.json, captured
live on 2026-11-30. Two replies could not be captured and are written from Bright Data's
docs: the 202 of the first request (STILL_RUNNING), and a progress reply with the status
"failed" or "canceled".
https://docs.brightdata.com/api-reference/scrapers/synchronous-requests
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
STILL_RUNNING = {
    "snapshot_id": "sd_example",
    "message": (
        "Your request is still in progress and cannot be retrieved in this call. Use the "
        "provided Snapshot ID to track progress via the Monitor Snapshot endpoint and "
        "download it once ready via the Download Snapshot endpoint."
    ),
}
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


def still_running(rsps, headers=None):
    rsps.add(responses.POST, SCRAPE, json=STILL_RUNNING, status=202, headers=headers)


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
        f"Could not read {PAGE} within 1 seconds "
        f"(Bright Data replied: HTTP 202: {json.dumps(STILL_RUNNING)})."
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
        f"Could not read {PAGE}: Bright Data answered HTTP 404: Snapshot does not exist"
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
        f"(Bright Data replied: HTTP 202: {json.dumps(STILL_RUNNING)})."
    )


@pytest.mark.parametrize(
    "body",
    ['{"message": "still running"}', '{"snapshot_id": ""}', '{"snapshot_id": 7}', "[]", "wait"],
)
def test_still_running_with_no_snapshot_id_cannot_be_followed(rsps, clock, body):
    rsps.add(responses.POST, SCRAPE, body=body, status=202)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        f"Could not read {PAGE}: Bright Data is still reading the page and gave no snapshot id "
        f"to ask again with (Bright Data replied: HTTP 202: {body})."
    )
    assert clock.slept == []


def test_no_first_reply_says_only_that(rsps, clock):
    rsps.add(responses.POST, SCRAPE, body=requests.exceptions.ReadTimeout("slow"))

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == f"Could not read {PAGE}: Bright Data sent no reply in 70 seconds."


def test_a_long_reply_is_cut_in_the_message(rsps, clock):
    rsps.add(responses.POST, SCRAPE, body="x" * 5000, status=202)

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert "HTTP 202: " + "x" * 600 + "...)." in result
    assert len(result) < 800


def test_the_snapshot_id_cannot_change_the_address_asked(rsps, clock):
    rsps.add(responses.POST, SCRAPE, json={"snapshot_id": "../../zone?x=1#"}, status=202)
    quoted = f"{API}/progress/..%2F..%2Fzone%3Fx%3D1%23"
    rsps.add(responses.GET, quoted, body="Snapshot does not exist", status=404)

    BrightDataWebFetch().invoke({"url": PAGE})

    assert rsps.calls[-1].request.url == quoted


@pytest.mark.parametrize("timeout", [0, -1])
def test_the_limit_must_be_more_than_zero(timeout):
    with pytest.raises(ValueError):
        BrightDataWebFetch(timeout=timeout)
    with pytest.raises(ValueError, match="timeout must be more than 0"):
        BrightDataWebFetchAPIWrapper().fetch_page(PAGE, timeout=timeout)


def test_the_model_cannot_set_the_limit():
    assert "timeout" not in BrightDataWebFetch().get_input_schema().model_fields
