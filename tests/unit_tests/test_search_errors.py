"""A failed search comes back as a clear error, never as an empty or odd "result".

Bright Data reports most search failures as HTTP 200 with an empty body and the
reason in a response header, so the old code handed the agent an empty string or
the error text as if it were the results.

FAILURES is the answer key: every reply below was sent by the real API on
2026-11-26, or is listed in Bright Data's error catalog
(https://docs.brightdata.com/scraping-automation/serp-api/debugging).
The clean replies further down are the controls: they must pass through untouched.

Two rules hold for every error message (see the tests at the end of this file):
the reason is Bright Data's own text, unchanged, wherever the API put it (a header
or the body), and the message never names a cause itself. Once a request passes
the key check, the API answers HTTP 200 and puts the real status in the
x-brd-status-code header; SEEN_LIVE holds replies captured on 2026-11-29.
The other replies in this file are built from Bright Data's documented texts.
"""

import json
from pathlib import Path

import pytest
import requests
import responses

from langchain_brightdata import BrightDataSERP, _utilities
from langchain_brightdata._utilities import BrightDataSERPAPIWrapper

REQUEST_URL = "https://api.brightdata.com/request"
RESULTS = json.dumps({"organic": [{"link": "https://brightdata.com/", "title": "Bright Data"}]})
RECENTLY_FAILED = (
    "This query recently failed and cannot be attempted at this time. "
    "Please try again later, after a minimum of 15 seconds."
)

# name -> a reply that is a failed search and is worth one more try
FAILURES = {
    "redirect rejected": {
        "status": 200,
        "body": "",
        "headers": {"x-brd-error": "redirect location was rejected"},
    },
    "query blocked for 15 seconds": {
        "status": 200,
        "body": RECENTLY_FAILED,
        "headers": {"x-brd-error": RECENTLY_FAILED, "x-brd-error-code": "failed_query_rejected"},
    },
    "captcha": {
        "status": 200,
        "body": "",
        "headers": {"x-brd-error": "google_captcha detected"},
    },
    "page did not load": {
        "status": 200,
        "body": "",
        "headers": {"x-brd-error": 'waiting for selector "#main" failed: timeout 30000'},
    },
    "short reply": {
        "status": 200,
        "body": "",
        "headers": {"x-brd-error": "response is shorter than expected"},
    },
    "reason in the older header": {
        "status": 200,
        "body": "",
        "headers": {"x-brd-err-msg": "reject element found"},
    },
    "challenge page (catalog)": {
        "status": 200,
        "body": "",
        "headers": {
            "x-brd-status-code": "502",
            "x-brd-error": "challenge page detected",
            "x-brd-error-code": "verifying",
        },
    },
    "captcha, real status 502 (live 2026-11-29)": {
        "status": 200,
        "body": "",
        "headers": {
            "x-brd-status-code": "502",
            "x-brd-error": "redirect location was rejected",
            "x-brd-error-code": "captcha",
        },
    },
    "empty reply with no reason": {"status": 200, "body": "", "headers": {}},
    "server error": {"status": 500, "body": "Internal Server Error", "headers": {}},
}

# name -> (a failed search that would fail the same way again, the next step it must name)
NO_RETRY = {
    "bad key": ({"status": 401, "body": "Invalid token", "headers": {}}, "Invalid token"),
    "throttled": (
        {
            "status": 429,
            "body": "",
            "headers": {
                "x-brd-error": "The request was auto-throttled due to low success rate",
                "x-brd-error-code": "sr_rate_limit",
            },
        },
        "fewer searches",
    ),
    "account rate limit": (
        {
            "status": 429,
            "body": "",
            "headers": {
                "x-brd-err-msg": "Your account exceeded the allowed rate limits.",
                "x-brd-err-code": "client_10110",
            },
        },
        "fewer searches",
    ),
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


def search(**kwargs):
    return BrightDataSERPAPIWrapper().get_search_results("pizza", **kwargs)


@pytest.mark.parametrize("name", FAILURES)
def test_a_failed_search_is_retried_once_then_raised_with_the_reason(rsps, waits, name):
    reply = FAILURES[name]
    rsps.add(responses.POST, REQUEST_URL, **reply)
    rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError) as error:
        search()

    message = str(error.value)
    assert 'Google search for "pizza" failed after 2 tries' in message
    reason = reply["headers"].get("x-brd-error") or reply["headers"].get("x-brd-err-msg")
    assert (reason or f"HTTP {reply['status']}") in message
    assert "search again after 15 seconds" in message and "reword" in message
    assert len(rsps.calls) == 2
    assert waits == [15]


@pytest.mark.parametrize("name", FAILURES)
def test_a_failure_followed_by_results_returns_the_results(rsps, waits, name):
    rsps.add(responses.POST, REQUEST_URL, **FAILURES[name])
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    assert search() == RESULTS
    assert waits == [15]


@pytest.mark.parametrize("name", NO_RETRY)
def test_failures_that_would_repeat_are_not_retried(rsps, waits, name):
    reply, next_step = NO_RETRY[name]
    rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError, match=next_step):
        search()

    assert len(rsps.calls) == 1
    assert waits == []


def test_the_error_code_is_shown_next_to_the_reason(rsps, waits):
    reply = FAILURES["query blocked for 15 seconds"]
    rsps.add(responses.POST, REQUEST_URL, **reply)
    rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError, match=r"\[failed_query_rejected\]"):
        search()


# Controls: real results must come back untouched, in one call, with no waiting.
@pytest.mark.parametrize(
    "body",
    [
        RESULTS,
        "<html><body>" + "result " * 500 + "</body></html>",
        # a results page that happens to quote an error sentence is still results
        json.dumps({"organic": [{"title": "Fix: redirect location was rejected", "link": "x"}]}),
    ],
)
def test_real_results_pass_through_untouched(rsps, waits, body):
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body=body,
        status=200,
        headers={"x-brd-serp-warn": "num parameter is not supported"},
    )

    assert search() == body
    assert len(rsps.calls) == 1
    assert waits == []


@pytest.mark.parametrize("engine", ["google", "bing"])
def test_google_and_bing_are_accepted(rsps, waits, engine):
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    assert search(search_engine=engine) == RESULTS
    sent = json.loads(rsps.calls[0].request.body)["url"]
    assert sent.startswith(f"https://www.{engine}.com/search?q=pizza")


@pytest.mark.parametrize("engine", ["yahoo", "duckduckgo", "yandex", "baidu", "naver", "", None])
def test_other_engines_are_refused_before_any_call(engine):
    with responses.RequestsMock() as mock:
        with pytest.raises(ValueError, match='search_engine must be "google" or "bing"'):
            search(search_engine=engine)
        assert len(mock.calls) == 0


def test_the_agent_sees_the_error_as_text_not_as_a_result(rsps, waits):
    reply = FAILURES["redirect rejected"]
    rsps.add(responses.POST, REQUEST_URL, **reply)
    rsps.add(responses.POST, REQUEST_URL, **reply)

    shown = BrightDataSERP().invoke({"query": "pizza"})

    assert shown.startswith('Google search for "pizza" failed after 2 tries')
    assert "redirect location was rejected" in shown
    assert "search again after 15 seconds" in shown


def test_the_tool_offers_only_google_and_bing_to_the_model():
    schema = BrightDataSERP().args_schema.model_json_schema()
    options = json.dumps(schema["properties"]["search_engine"])
    assert '"google"' in options and '"bing"' in options
    assert "yahoo" not in options


def test_a_refused_engine_reaches_the_agent_as_text_not_as_an_exception():
    with responses.RequestsMock() as mock:
        shown = BrightDataSERP().invoke({"query": "pizza", "search_engine": "yahoo"})
        assert len(mock.calls) == 0

    assert shown == 'search_engine must be "google" or "bing". Got "yahoo".'


@pytest.mark.parametrize("engine", ["Google", "BING", " bing "])
def test_engine_names_are_not_case_sensitive(rsps, waits, engine):
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    assert search(search_engine=engine) == RESULTS
    sent = json.loads(rsps.calls[0].request.body)["url"]
    assert sent.startswith(f"https://www.{engine.strip().lower()}.com/search?q=pizza")


@pytest.mark.parametrize(
    "failure, words, next_step",
    [
        # The search was sent and got no reply in time: it may have been run and billed.
        (
            requests.exceptions.ReadTimeout("slow"),
            "Bright Data sent no reply in 120 seconds",
            "searching again can bill a second time",
        ),
        # More in test_network_errors.py.
        (
            requests.exceptions.ConnectionError("dns"),
            "the connection to Bright Data failed",
            "searching again can bill a second time",
        ),
    ],
)
def test_no_reply_is_a_clear_error_too(rsps, waits, failure, words, next_step):
    rsps.add(responses.POST, REQUEST_URL, body=failure)

    shown = BrightDataSERP().invoke({"query": "pizza"})

    assert words in shown and next_step in shown.lower()
    assert shown.endswith(f"[{type(failure).__name__}]")
    assert "HTTPSConnectionPool" not in shown
    assert len(rsps.calls) == 1
    assert waits == []


# Found by an independent review of the first version of this change.
ZONE_URL = "https://api.brightdata.com/zone"


def new_zone(rsps):
    """The account has no zone: the first search says so, then the zone is created."""
    rsps.add(responses.POST, REQUEST_URL, body='zone "serp" not found', status=400)
    rsps.add(responses.POST, ZONE_URL, json={"zone": {"created": "2026-11-26"}}, status=200)


@pytest.mark.parametrize("name", NO_RETRY)
def test_a_new_zone_does_not_hide_a_failure_that_waiting_cannot_fix(rsps, waits, name):
    reply, next_step = NO_RETRY[name]
    new_zone(rsps)
    rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError, match=next_step):
        search()

    assert len(rsps.calls) == 3
    assert waits == []


def test_a_new_zone_keeps_waiting_through_the_15_second_block(rsps, waits):
    new_zone(rsps)
    rsps.add(responses.POST, REQUEST_URL, body="", status=200)
    rsps.add(responses.POST, REQUEST_URL, **FAILURES["query blocked for 15 seconds"])
    rsps.add(responses.POST, REQUEST_URL, body="", status=200)
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    assert search() == RESULTS
    assert waits == [5, 5, 5]


@pytest.mark.parametrize(
    "reply, next_step",
    [
        ({"status": 429, "body": "Too Many Requests", "headers": {}}, "fewer searches"),
        (
            {"status": 429, "body": "", "headers": {"x-brd-error-code": "bucket_rate_limit"}},
            "fewer searches",
        ),
        ({"status": 429, "body": "", "headers": {"x-brd-err-code": "sr_rate_limit"}}, "fewer"),
        ({"status": 400, "body": "Invalid url", "headers": {}}, "A retry would send the same"),
        ({"status": 404, "body": "Not found", "headers": {}}, "A retry would send the same"),
    ],
)
def test_rate_limits_and_bad_requests_are_not_retried(rsps, waits, reply, next_step):
    rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError, match=next_step) as error:
        search()

    assert "usually temporary" not in str(error.value)
    assert len(rsps.calls) == 1
    assert waits == []


@pytest.mark.parametrize("code", ["failed_query_rejected", "repeat_query_rejected"])
def test_the_15_second_block_is_retried_even_when_sent_as_http_429(rsps, waits, code):
    rsps.add(
        responses.POST,
        REQUEST_URL,
        status=429,
        body="",
        headers={"x-brd-error": RECENTLY_FAILED, "x-brd-error-code": code},
    )
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    assert search() == RESULTS
    assert waits == [15]


# name -> a reply the real API sent on 2026-11-29, unchanged (tests/fixtures/serp-errors.json)
SEEN_LIVE = json.loads(
    (Path(__file__).resolve().parent.parent / "fixtures" / "serp-errors.json").read_text("utf-8")
)["replies"]
# The one captured reply that is worth another try: its real status is 502.
RETRIED = "search failed, real status 502"


def own_words(reply):
    """The text of a reply, exactly as the API sent it: the longest header, else the body."""
    headers = reply["headers"]
    return headers.get("x-brd-err-msg") or headers.get("x-brd-error") or reply["body"]


# The sentences the package adds after the reply. None names a cause. A reply that says
# the zone was not found gets a fourth one, which points at the zone: test_search_zone.py.
SAME_REQUEST = (
    "A retry would send the same request. Check the API key, the zone and the search "
    "settings against Bright Data's reply."
)
SEARCH_AGAIN = "You can search again after 15 seconds, or reword the query."
FEWER = "Send fewer searches per minute, then try again."

# Sentences that name a cause. The API's own text says what went wrong; ours must not.
OUR_GUESSES = ("rejected the API key", "usually temporary", "will fail the same way")


def test_the_captured_replies_are_the_ones_expected():
    assert len(SEEN_LIVE) == 9
    assert all(own_words(reply) for reply in SEEN_LIVE.values())


@pytest.mark.parametrize("name", SEEN_LIVE)
def test_the_message_carries_the_reply_unchanged(rsps, waits, name):
    reply = SEEN_LIVE[name]
    rsps.add(responses.POST, REQUEST_URL, **reply)
    if name == RETRIED:
        rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError) as error:
        search()

    status = reply["headers"].get("x-brd-status-code", reply["status"])
    code = reply["headers"].get("x-brd-error-code") or reply["headers"].get("x-brd-err-code")
    said = f"HTTP {status}: {own_words(reply)}" + (f" [{code}]" if code else "")
    # The whole message is pinned: the reply unchanged, and no sentence of ours but these.
    if name == RETRIED:
        ours = ("failed after 2 tries", SEARCH_AGAIN)
    else:
        ours = ("failed and was not retried", SAME_REQUEST)
    assert str(error.value) == (
        f'Google search for "pizza" {ours[0]} (Bright Data replied: {said}). {ours[1]}'
    )


@pytest.mark.parametrize("name", [name for name in SEEN_LIVE if name != RETRIED])
def test_a_real_4xx_answer_is_final(rsps, waits, name):
    rsps.add(responses.POST, REQUEST_URL, **SEEN_LIVE[name])

    with pytest.raises(ValueError, match="was not retried"):
        search()

    assert len(rsps.calls) == 1
    assert waits == []


def test_an_outer_error_status_stands_whatever_the_header_says(rsps, waits):
    rsps.add(
        responses.POST,
        REQUEST_URL,
        status=401,
        body="Invalid token",
        headers={"x-brd-status-code": "200"},
    )

    with pytest.raises(ValueError, match="HTTP 401: Invalid token"):
        search()


@pytest.mark.parametrize("name", [*FAILURES, *NO_RETRY])
def test_no_error_message_names_a_cause_itself(rsps, waits, name):
    reply = FAILURES[name] if name in FAILURES else NO_RETRY[name][0]
    rsps.add(responses.POST, REQUEST_URL, **reply)
    if name in FAILURES:
        rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError) as error:
        search()

    message = str(error.value)
    assert not any(guess in message for guess in OUR_GUESSES)
    # After the reply in brackets comes exactly one of the three next steps.
    assert message.rsplit("). ", 1)[1] in (SAME_REQUEST, SEARCH_AGAIN, FEWER)


def test_the_real_status_decides_the_retry_not_the_outer_200(rsps, waits):
    # The outer status is 200 for both. Only the real 502 is worth another try.
    rsps.add(responses.POST, REQUEST_URL, **FAILURES["captcha, real status 502 (live 2026-11-29)"])
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)

    assert search() == RESULTS
    assert waits == [15]


def test_a_rate_limit_sent_as_a_real_status_429_is_not_retried(rsps, waits):
    rsps.add(responses.POST, REQUEST_URL, status=200, body="", headers={"x-brd-status-code": "429"})

    with pytest.raises(ValueError, match="fewer searches"):
        search()

    assert len(rsps.calls) == 1


def test_an_error_page_with_a_real_4xx_status_is_not_returned_as_results(rsps, waits):
    rsps.add(
        responses.POST,
        REQUEST_URL,
        status=200,
        body="<html>Not Found</html>",
        headers={"x-brd-status-code": "404"},
    )

    with pytest.raises(ValueError, match="HTTP 404: <html>Not Found</html>"):
        search()


def test_two_different_reasons_are_both_shown(rsps, waits):
    rsps.add(
        responses.POST,
        REQUEST_URL,
        status=200,
        body="",
        headers={
            "x-brd-status-code": "407",
            "x-brd-error": "Authentication failed",
            "x-brd-err-msg": "You are not allowed to access our API via this IP.",
            "x-brd-err-code": "client_10030",
        },
    )

    with pytest.raises(ValueError) as error:
        search()

    assert (
        "HTTP 407: Authentication failed | You are not allowed to access our API via this IP."
        " [client_10030]" in str(error.value)
    )


@pytest.mark.parametrize(
    "short, long",
    [("Zone not found: serp", "Zone not found"), ("Zone not found", "Zone not found: serp")],
)
def test_a_reason_sent_twice_is_shown_once(rsps, waits, short, long):
    rsps.add(
        responses.POST,
        REQUEST_URL,
        status=200,
        body="",
        headers={"x-brd-status-code": "403", "x-brd-error": short, "x-brd-err-msg": long},
    )

    with pytest.raises(ValueError) as error:
        search()

    assert "(Bright Data replied: HTTP 403: Zone not found: serp)" in str(error.value)


@pytest.mark.parametrize(
    "reply, said",
    [
        ({"status": 401, "body": "", "headers": {}}, "HTTP 401 with an empty reply"),
        ({"status": 403, "body": "", "headers": {}}, "HTTP 403 with an empty reply"),
        (
            {"status": 200, "body": "", "headers": {"x-brd-status-code": "403"}},
            "HTTP 403 with an empty reply",
        ),
        (
            {"status": 200, "body": "Quota used up", "headers": {"x-brd-error-code": "new_code"}},
            "HTTP 200: Quota used up [new_code]",
        ),
    ],
)
def test_a_reply_with_no_reason_is_reported_as_it_is(rsps, waits, reply, said):
    rsps.add(responses.POST, REQUEST_URL, **reply)
    rsps.add(responses.POST, REQUEST_URL, **reply)
    rsps.assert_all_requests_are_fired = False

    with pytest.raises(ValueError) as error:
        search()

    message = str(error.value)
    assert f"(Bright Data replied: {said})" in message
    assert message.rsplit("). ", 1)[1] in (SAME_REQUEST, SEARCH_AGAIN)


@pytest.mark.parametrize("header", ["\u00b2", "4000", "40", "abc", "", "000", "999", "600"])
def test_a_status_header_that_is_not_a_status_is_ignored(rsps, waits, header):
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body=RESULTS,
        status=200,
        headers={"x-brd-status-code": header},
    )

    assert search() == RESULTS


def test_the_captured_replies_hold_no_key_and_no_customer_id():
    import re

    text = (Path(__file__).resolve().parent.parent / "fixtures" / "serp-errors.json").read_text(
        "utf-8"
    )
    assert not re.search(r"hl_[0-9a-f]{8}|Bearer|brd-customer|password", text)


def test_a_very_long_reason_is_cut_and_marked(rsps, waits):
    rsps.add(responses.POST, REQUEST_URL, status=400, body="x" * 5000)

    with pytest.raises(ValueError) as error:
        search()

    assert "x" * 600 + "..." in str(error.value)
    assert len(str(error.value)) < 1000


def test_when_the_second_try_gets_no_reply_the_first_reason_is_kept(rsps, waits):
    rsps.add(responses.POST, REQUEST_URL, **FAILURES["captcha"])
    rsps.add(responses.POST, REQUEST_URL, body=requests.exceptions.ReadTimeout("slow"))

    with pytest.raises(ValueError) as error:
        search()

    message = str(error.value)
    assert 'Google search for "pizza" failed after 2 tries' in message
    assert "google_captcha detected" in message


def test_a_very_long_query_is_shortened_in_the_message(rsps, waits):
    reply = FAILURES["captcha"]
    rsps.add(responses.POST, REQUEST_URL, **reply)
    rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("x" * 5000)

    assert len(str(error.value)) < 500
