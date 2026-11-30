"""A page that cannot be read: the error carries what Bright Data replied, and nothing else.

The tool used to add its own words: "Bright Data refused the API key ... Check
BRIGHT_DATA_API_KEY", "Try once more", "It probably needs JavaScript or blocked the
request". Those were guesses. It also cut Bright Data's reply at 200 characters, which
lost the reason in a validation error.

The replies come from tests/fixtures/fetch-errors.json, captured live on 2026-11-30.
"""

import json
from pathlib import Path

import pytest
import responses

from langchain_brightdata import BrightDataWebFetch

SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
PAGE = "https://example.com"
SAID = json.loads((Path(__file__).parents[1] / "fixtures" / "fetch-errors.json").read_text("utf-8"))
SAID.pop("_note")
REFUSED = [name for name, reply in SAID.items() if reply["status"] >= 400]
FAILED_PAGES = [name for name, reply in SAID.items() if reply["status"] == 200]
# Words the tool used to add. None of them is in any reply that Bright Data sent.
OUR_OWN_WORDS = ("likely", "probably", "Check BRIGHT_DATA_API_KEY", "refused", "Try once more")


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=True) as mock:
        yield mock


def read(rsps, body, status=200, content_type="application/json"):
    rsps.add(responses.POST, SCRAPE, body=body, status=status, content_type=content_type)
    return BrightDataWebFetch().invoke({"url": PAGE})


def test_the_captured_replies_cover_both_kinds():
    assert len(REFUSED) >= 8 and len(FAILED_PAGES) >= 3


@pytest.mark.parametrize("name", REFUSED)
def test_a_refused_request_carries_the_status_and_the_whole_reply(rsps, name):
    reply = SAID[name]

    result = read(rsps, reply["body"], reply["status"], reply["content_type"])

    assert result == (
        f"Could not read {PAGE} (Bright Data replied: HTTP {reply['status']}: {reply['body']})."
    )


@pytest.mark.parametrize("name", FAILED_PAGES)
def test_a_page_that_failed_carries_bright_datas_error_and_code(rsps, name):
    reply = SAID[name]
    record = json.loads(reply["body"])[0]

    result = read(rsps, reply["body"])

    assert result == f"Could not read {PAGE}: {record['error']} ({record['error_code']})"


@pytest.mark.parametrize("name", REFUSED + FAILED_PAGES)
def test_nothing_is_added_about_the_cause(rsps, name):
    reply = SAID[name]

    result = read(rsps, reply["body"], reply["status"], reply["content_type"])

    assert not [words for words in OUR_OWN_WORDS if words in result]


def test_the_validation_reason_is_not_cut_off(rsps):
    # It sits past the first 200 characters, where the reply used to be cut.
    reply = SAID["ftp url"]
    reason = "This field must be a valid url"
    assert reply["body"].index(reason) > 150

    assert reason in read(rsps, reply["body"], reply["status"])


@pytest.mark.parametrize("status", [401, 403, 429, 500, 503])
def test_every_refusal_has_the_same_shape(rsps, status):
    result = read(rsps, "some reason", status, "text/plain")

    assert result == f"Could not read {PAGE} (Bright Data replied: HTTP {status}: some reason)."


def test_a_refusal_with_no_text_says_so(rsps):
    assert read(rsps, "", 502, "text/plain") == (
        f"Could not read {PAGE} (Bright Data replied: HTTP 502 with an empty reply)."
    )


def test_a_very_long_reply_is_cut_at_600_characters(rsps):
    result = read(rsps, "x" * 5000, 500, "text/html")

    assert result == f"Could not read {PAGE} (Bright Data replied: HTTP 500: {'x' * 600}...)."


@pytest.mark.parametrize(
    "record, said",
    [
        ({"error": "The page failed"}, "The page failed"),
        ({"error_code": "dead_page"}, "(dead_page)"),
        ({"error": "The page failed", "error_code": ""}, "The page failed"),
        ({"error": None, "error_code": "timeout"}, "(timeout)"),
        ({"error": "e" * 700, "error_code": "c"}, "e" * 600 + "... (c)"),
    ],
)
def test_a_failed_page_shows_only_what_the_reply_holds(rsps, record, said):
    assert read(rsps, json.dumps([record])) == f"Could not read {PAGE}: {said}"


@pytest.mark.parametrize("body", ["[]", "{}", "null", "[1]", '["page"]', "<html>oops</html>", ""])
def test_a_reply_with_no_page_is_shown_as_it_came(rsps, body):
    shown = f"HTTP 200: {body}" if body else "HTTP 200 with an empty reply"

    assert read(rsps, body) == (
        f"Could not read {PAGE}: the reply holds no page (Bright Data replied: {shown})."
    )


def test_a_page_with_no_content_is_shown_as_it_came(rsps):
    body = json.dumps([{"markdown": "", "html2text": "  ", "page_html": "", "url": PAGE}])

    assert read(rsps, body) == (
        f"Could not read {PAGE}: the reply holds a page with no content "
        f"(Bright Data replied: HTTP 200: {body})."
    )


def test_a_page_error_is_never_returned_as_page_content(rsps):
    record = {"markdown": "# A page", "error": "The page failed", "error_code": "dead_page"}

    assert read(rsps, json.dumps([record])) == f"Could not read {PAGE}: The page failed (dead_page)"
