"""The search tool creates its zone when the account does not have it.

A new Bright Data account has no SERP API zone, so the first search used to come
back as the text `zone "serp" not found`. Now the wrapper creates the zone and
keeps searching until the zone answers.

The replies below copy what Bright Data sent on 2026-11-25: a missing zone is
either HTTP 400 with `zone "<name>" not found`, or HTTP 200 with an empty body
and the header `x-brd-err-code: client_10002`. A zone created through POST /zone
went on answering "not found" for up to about two minutes.

Since 2026-12-03 a missing zone gets another reply: a real HTTP 403 with the text
`Access denied: zone_not_found`. The tests at the end of this file serve the
replies recorded on 2026-12-06 (tests/fixtures/serp-missing-zone.json).
"""

import asyncio
import json
import re
import sys
from pathlib import Path

import pytest
import requests
import responses

from langchain_brightdata import BrightDataSERP, _utilities
from langchain_brightdata._utilities import BrightDataSERPAPIWrapper

REQUEST_URL = "https://api.brightdata.com/request"
ZONE_URL = "https://api.brightdata.com/zone"
RESULTS = json.dumps({"organic": [{"link": "https://brightdata.com/", "title": "Bright Data"}]})
# What the tool returns for that reply: the results, and the names of the parts left out,
# as compact JSON.
RETURNED = json.dumps(
    {"organic": [{"link": "https://brightdata.com/", "title": "Bright Data"}], "omitted": []},
    separators=(",", ":"),
)


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=True) as mock:
        yield mock


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    """Polling never really sleeps in tests."""
    monkeypatch.setattr(_utilities.time, "sleep", lambda seconds: None)


def missing_400(rsps, zone="serp"):
    rsps.add(responses.POST, REQUEST_URL, body=f'zone "{zone}" not found', status=400)


def missing_header(rsps):
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body="",
        status=200,
        headers={"x-brd-err-code": "client_10002", "x-brd-error": "Zone not found"},
    )


def found(rsps):
    rsps.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)


def created(rsps):
    rsps.add(responses.POST, ZONE_URL, json={"zone": {"created": "2026-11-25"}}, status=200)


def paths(rsps):
    return [call.request.url.replace("https://api.brightdata.com", "") for call in rsps.calls]


def test_existing_zone_makes_one_call(rsps):
    found(rsps)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert result == RETURNED
    assert paths(rsps) == ["/request"]


def test_missing_zone_is_created_then_searched(rsps):
    missing_400(rsps)
    created(rsps)
    found(rsps)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert result == RETURNED
    assert paths(rsps) == ["/request", "/zone", "/request"]
    assert json.loads(rsps.calls[1].request.body) == {
        "zone": {"name": "serp", "type": "unblocker"},
        "plan": {"type": "unblocker", "serp": True},
    }
    assert rsps.calls[1].request.headers["Authorization"] == "Bearer test-key"


def test_missing_zone_reported_in_headers_is_created(rsps):
    missing_header(rsps)
    created(rsps)
    found(rsps)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert result == RETURNED
    assert paths(rsps) == ["/request", "/zone", "/request"]


def test_new_zone_is_polled_until_it_answers(rsps):
    missing_400(rsps)
    created(rsps)
    missing_header(rsps)
    missing_400(rsps)
    found(rsps)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert result == RETURNED
    assert paths(rsps) == ["/request", "/zone", "/request", "/request", "/request"]


def test_slow_create_call_still_waits_for_the_zone(rsps):
    # POST /zone took 32-52 s live. If it times out here the zone is still created.
    missing_400(rsps)
    rsps.add(responses.POST, ZONE_URL, body=requests.exceptions.ReadTimeout("slow"))
    found(rsps)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert result == RETURNED


def test_refused_create_says_how_to_fix_it(rsps):
    missing_400(rsps)
    rsps.add(responses.POST, ZONE_URL, body="Forbidden", status=403)

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("bright data")

    assert str(error.value) == (
        'Bright Data did not find the search zone "serp", and creating it failed '
        "(Bright Data replied: HTTP 403: Forbidden). Check the zone at "
        "https://brightdata.com/cp/zones: if it is missing, create a SERP API zone named "
        '"serp" there. Creating zones through the API is limited to keys with the Admin or '
        "Ops role."
    )
    assert paths(rsps) == ["/request", "/zone"]


def test_zone_that_never_answers_stops_with_a_clear_error(rsps, monkeypatch):
    monkeypatch.setattr(_utilities, "ZONE_READY_TIMEOUT", 0)
    missing_400(rsps)
    created(rsps)
    missing_header(rsps)

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("bright data")

    # The reply is shown as sent: the zone was asked for, and is still "not found".
    assert "(Bright Data replied: HTTP 200: Zone not found [client_10002])" in str(error.value)
    assert "was created" not in str(error.value)
    assert paths(rsps) == ["/request", "/zone", "/request"]


def test_empty_reply_from_a_new_zone_is_polled_too(rsps):
    # Seen live on 2026-11-25: a new zone answered 200 with an empty body before it worked.
    missing_400(rsps)
    created(rsps)
    rsps.add(responses.POST, REQUEST_URL, body="", status=200)
    found(rsps)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert result == RETURNED
    assert paths(rsps) == ["/request", "/zone", "/request", "/request"]


def test_empty_replies_stop_at_the_deadline_with_the_reason(rsps, monkeypatch):
    monkeypatch.setattr(_utilities, "ZONE_READY_TIMEOUT", 0)
    missing_400(rsps)
    created(rsps)
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body="",
        status=200,
        headers={"x-brd-error": "redirect location was rejected"},
    )

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("bright data")

    assert str(error.value) == (
        'The search zone "serp" did not return results within 0 seconds of the request to '
        "create it (Bright Data replied: HTTP 200: redirect location was rejected). "
        "Try the search again in a minute."
    )
    assert paths(rsps) == ["/request", "/zone", "/request"]


def test_the_wait_is_bounded_by_the_clock(rsps, monkeypatch):
    """However long the zone stays missing, polling ends once ZONE_READY_TIMEOUT has passed."""
    clock = {"now": 0.0}
    monkeypatch.setattr(_utilities.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(
        _utilities.time, "sleep", lambda seconds: clock.update(now=clock["now"] + seconds)
    )
    rsps.assert_all_requests_are_fired = False
    created(rsps)
    rsps.add(responses.POST, REQUEST_URL, body='zone "serp" not found', status=400)

    with pytest.raises(ValueError, match="did not return results within"):
        BrightDataSERPAPIWrapper().get_search_results("bright data")

    polls = len([path for path in paths(rsps) if path == "/request"]) - 1
    assert polls == _utilities.ZONE_READY_TIMEOUT // _utilities.ZONE_READY_POLL + 1


def test_tool_gives_the_agent_the_fix_as_text(rsps):
    missing_400(rsps)
    rsps.add(responses.POST, ZONE_URL, body="Forbidden", status=403)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert "creating it failed" in result
    assert "https://brightdata.com/cp/zones" in result


def test_other_errors_do_not_create_a_zone(rsps):
    rsps.add(responses.POST, REQUEST_URL, body="Invalid token", status=401)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert "(Bright Data replied: HTTP 401: Invalid token)" in result
    assert paths(rsps) == ["/request"]


def test_a_custom_zone_name_is_the_one_created(rsps):
    missing_400(rsps, zone="my_serp")
    created(rsps)
    found(rsps)

    BrightDataSERPAPIWrapper().get_search_results("bright data", zone="my_serp")

    assert json.loads(rsps.calls[1].request.body)["zone"]["name"] == "my_serp"


def test_the_model_cannot_set_the_zone():
    tool = BrightDataSERP()

    assert "zone" not in tool.get_input_schema().model_fields
    assert "zone" not in tool.tool_call_schema.model_json_schema()["properties"]


REFUSAL = (
    "zone cannot be set in a search call. Set it once when creating the tool: "
    'BrightDataSERP(zone="your_zone").'
)


def test_a_zone_in_the_call_is_refused_and_nothing_is_sent(rsps):
    reply = BrightDataSERP().invoke({"query": "bright data", "zone": "made_up"})

    assert reply == REFUSAL
    assert len(rsps.calls) == 0


def test_the_refusal_reaches_an_agent_as_a_readable_error(rsps):
    # Agent executors call the tool with a tool call and hand the model the
    # message that comes back.
    call = {
        "name": "brightdata_serp",
        "args": {"query": "bright data", "zone": "made_up"},
        "id": "call_1",
        "type": "tool_call",
    }

    message = BrightDataSERP().invoke(call)

    assert message.content == REFUSAL
    assert message.status == "error"
    assert len(rsps.calls) == 0


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio needs a TCP socket pair on Windows, which the offline tests block",
)
def test_a_zone_in_an_async_call_is_refused_too(rsps):
    reply = asyncio.run(BrightDataSERP().ainvoke({"query": "bright data", "zone": "made_up"}))

    assert reply == REFUSAL
    assert len(rsps.calls) == 0


def test_the_input_schema_refuses_a_zone_on_its_own():
    with pytest.raises(ValueError, match="zone cannot be set in a search call"):
        BrightDataSERP().get_input_schema().model_validate({"query": "q", "zone": "made_up"})


def test_the_zone_set_on_the_tool_is_the_one_used(rsps):
    found(rsps)

    BrightDataSERP(zone="my_serp").invoke({"query": "bright data"})

    assert json.loads(rsps.calls[0].request.body)["zone"] == "my_serp"


def test_only_the_zone_set_on_the_tool_is_ever_created(rsps):
    missing_400(rsps, zone="my_serp")
    created(rsps)
    found(rsps)

    BrightDataSERP(zone="my_serp").invoke({"query": "bright data"})

    assert json.loads(rsps.calls[1].request.body)["zone"]["name"] == "my_serp"


@pytest.mark.parametrize("zone", ["", " ", 0, False, [], "serp"])
def test_any_zone_value_in_the_call_gets_the_same_refusal(rsps, zone):
    reply = BrightDataSERP().invoke({"query": "bright data", "zone": zone})

    assert reply == REFUSAL
    assert len(rsps.calls) == 0


def test_the_search_itself_takes_no_zone():
    import inspect

    assert "zone" not in inspect.signature(BrightDataSERP._run).parameters


def test_a_failed_create_with_an_empty_reply_says_so(rsps):
    missing_400(rsps)
    rsps.add(responses.POST, ZONE_URL, body="", status=500)

    with pytest.raises(ValueError, match=r"\(Bright Data replied: HTTP 500 with an empty reply\)"):
        BrightDataSERPAPIWrapper().get_search_results("bright data")


@pytest.mark.parametrize("status", ["400", "404", "407", "429"])
def test_a_new_zone_is_polled_through_error_statuses_that_carry_no_code(rsps, status):
    # Not seen live, and not ruled out: without an error code this may be start-up noise.
    # Seen live on 2026-11-29 from a new zone: real 502 [captcha], then real 429
    # [failed_query_rejected]. Both are retried, so the wait went on to results.
    missing_400(rsps)
    created(rsps)
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body="",
        status=200,
        headers={"x-brd-status-code": status},
    )
    found(rsps)

    assert BrightDataSERPAPIWrapper().get_search_results("bright data") == RESULTS


def test_a_new_zone_stops_at_an_answer_that_carries_an_error_code(rsps):
    missing_400(rsps)
    created(rsps)
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body="",
        status=200,
        headers={
            "x-brd-status-code": "400",
            "x-brd-error": "the inputted country value (gl parameter) is not allowed",
            "x-brd-error-code": "gs_invalid_gl",
        },
    )

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("bright data")

    message = str(error.value)
    assert (
        "HTTP 400: the inputted country value (gl parameter) is not allowed [gs_invalid_gl]"
        in message
    )
    # Two searches were sent: the message must not say it was not retried.
    assert "failed after 2 tries" in message


# The reply to a missing zone since 2026-12-03. Until this was handled the tool created
# nothing: the first search of a new account ended with "Check the API key, the zone and
# the search settings".
FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
# name -> a reply the real API sent on 2026-12-06, unchanged
SEEN_LIVE = json.loads((FIXTURES / "serp-missing-zone.json").read_text("utf-8"))["replies"]
MISSING = "search through a zone the account never had"
REFUSED = "zone creation refused: the key may not create zones"
MADE_UP_KEY = "made-up API key, zone the account never had"
# name -> a reply the real API sent on 2026-11-29, unchanged
SEEN_BEFORE = json.loads((FIXTURES / "serp-errors.json").read_text("utf-8"))["replies"]
# A real page of search results, recorded on 2026-12-03.
SEARCH_PAGE = (FIXTURES / "serp" / "google-web.json").read_bytes()

CREATING_FAILED = (
    'Bright Data did not find the search zone "serp", and creating it failed '
    "(Bright Data replied: HTTP 403: Your API key lacks the required permissions for this "
    "action. You can change your token permissions at "
    "https://brightdata.com/cp/setting/users). Check the zone at "
    "https://brightdata.com/cp/zones: if it is missing, create a SERP API zone named "
    '"serp" there. Creating zones through the API is limited to keys with the Admin or '
    "Ops role."
)


def recorded(name):
    """A recorded reply, as `responses` takes it."""
    reply = SEEN_LIVE[name]
    return {"status": reply["status"], "headers": reply["headers"], "body": reply["body"]}


def test_the_recorded_replies_are_the_ones_expected():
    assert set(SEEN_LIVE) == {MISSING, REFUSED, MADE_UP_KEY}
    assert SEEN_LIVE[MISSING]["status"] == 403
    assert SEEN_LIVE[MISSING]["body"] == "Access denied: zone_not_found"
    # None of them carries an error code: the status and the text are all there is.
    assert all(reply["headers"] == {} for reply in SEEN_LIVE.values())


def test_the_recorded_replies_hold_no_key_no_customer_id_and_no_zone_name():
    text = (FIXTURES / "serp-missing-zone.json").read_text("utf-8")

    assert not re.search(
        r"hl_[0-9a-f]{8}|Bearer|brd-customer|password|lc_test|request_id|req_id", text
    )


def test_the_403_for_a_missing_zone_leads_to_a_request_to_create_the_zone(rsps):
    rsps.add(responses.POST, REQUEST_URL, **recorded(MISSING))
    created(rsps)
    found(rsps)

    result = BrightDataSERP().invoke({"query": "bright data"})

    assert result == RETURNED
    assert paths(rsps) == ["/request", "/zone", "/request"]
    assert json.loads(rsps.calls[1].request.body) == {
        "zone": {"name": "serp", "type": "unblocker"},
        "plan": {"type": "unblocker", "serp": True},
    }


def test_once_the_zone_is_created_the_same_search_is_sent_again_and_returns(rsps):
    # Not seen live on 2026-12-06: that key may not create zones. On 2026-11-25 a new zone
    # went on answering "not found" for up to about two minutes. Here it does so with
    # the 403, then answers with a real page. The reply to a creation that works is
    # not recorded, because it describes the zone: the tool reads only its status.
    rsps.add(responses.POST, REQUEST_URL, **recorded(MISSING))
    created(rsps)
    rsps.add(responses.POST, REQUEST_URL, **recorded(MISSING))
    rsps.add(responses.POST, REQUEST_URL, **recorded(MISSING))
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body=SEARCH_PAGE,
        status=200,
        content_type="application/json; charset=utf-8",
    )

    result = json.loads(BrightDataSERP().invoke({"query": "bright data"}))

    assert paths(rsps) == ["/request", "/zone", "/request", "/request", "/request"]
    searches = [call.request.body for call in rsps.calls if call.request.url == REQUEST_URL]
    assert len(set(searches)) == 1
    assert len(result["organic"]) >= 5
    assert all(item["link"].startswith("http") for item in result["organic"])


def test_a_refused_creation_gives_the_message_that_names_what_to_do(rsps):
    rsps.add(responses.POST, REQUEST_URL, **recorded(MISSING))
    rsps.add(responses.POST, ZONE_URL, **recorded(REFUSED))

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("bright data")

    assert str(error.value) == CREATING_FAILED
    assert paths(rsps) == ["/request", "/zone"]


def test_the_agent_gets_that_message_as_text(rsps):
    rsps.add(responses.POST, REQUEST_URL, **recorded(MISSING))
    rsps.add(responses.POST, ZONE_URL, **recorded(REFUSED))

    assert BrightDataSERP().invoke({"query": "bright data"}) == CREATING_FAILED


def test_a_new_zone_that_stays_not_found_stops_at_the_deadline(rsps, monkeypatch):
    monkeypatch.setattr(_utilities, "ZONE_READY_TIMEOUT", 0)
    rsps.add(responses.POST, REQUEST_URL, **recorded(MISSING))
    created(rsps)
    rsps.add(responses.POST, REQUEST_URL, **recorded(MISSING))

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("bright data")

    assert str(error.value) == (
        'The search zone "serp" did not return results within 0 seconds of the request to '
        "create it (Bright Data replied: HTTP 403: Access denied: zone_not_found). "
        "Try the search again in a minute."
    )
    assert paths(rsps) == ["/request", "/zone", "/request"]


# name -> a refused search that is not about a missing zone: a 403, and the 401 of a bad
# key. The first two are recorded replies. The next three are built from texts Bright
# Data is known to send: the refusal of a creation (sent here to a search), and two
# policy blocks from https://docs.brightdata.com/proxy-networks/errorCatalog. The last
# four are made up.
NOT_A_MISSING_ZONE = {
    "a made-up key (live 2026-12-06)": recorded(MADE_UP_KEY),
    "a zone of another product (live 2026-11-29)": SEEN_BEFORE["zone of another product"],
    "the key may not do this": {
        "status": 403,
        "headers": {},
        "body": SEEN_LIVE[REFUSED]["body"],
    },
    "a site blocked by policy, with its code": {
        "status": 200,
        "headers": {
            "x-brd-status-code": "403",
            "x-brd-err-code": "policy_20000",
            "x-brd-error": (
                "Access denied: example.com is classified as gambling and blocked by "
                "Bright Data"
            ),
        },
        "body": "",
    },
    "a site blocked by policy, as a real 403": {
        "status": 403,
        "headers": {},
        "body": "Forbidden: You tried to target example.com but got blocked",
    },
    "403 with no text": {"status": 403, "headers": {}, "body": ""},
    "403 Forbidden": {"status": 403, "headers": {}, "body": "Forbidden"},
    "Access denied and no reason": {"status": 403, "headers": {}, "body": "Access denied"},
    "Access denied for another reason": {
        "status": 403,
        "headers": {},
        "body": "Access denied: zone_disabled",
    },
}


@pytest.mark.parametrize("name", NOT_A_MISSING_ZONE)
def test_a_403_that_is_not_about_a_missing_zone_creates_nothing(rsps, name):
    reply = NOT_A_MISSING_ZONE[name]
    rsps.add(responses.POST, REQUEST_URL, **reply)

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("bright data")

    message = str(error.value)
    assert paths(rsps) == ["/request"]
    assert message.startswith('Google search for "bright data" failed and was not retried')
    assert "creating it failed" not in message
    # The next step is the general one: nothing in the reply says the zone is missing.
    assert message.endswith(
        "A retry would send the same request. Check the API key, the zone and the search "
        "settings against Bright Data's reply."
    )


# name -> a reply that says the zone was not found, but not in a shape Bright Data is
# known to send. None was seen live. No zone is created for them, and the error says
# where to look.
SAID_IN_ANOTHER_SHAPE = {
    "under another status": {
        "status": 401,
        "headers": {},
        "body": "Access denied: zone_not_found",
    },
    "as a real status in a header": {
        "status": 200,
        "headers": {"x-brd-status-code": "403"},
        "body": "Access denied: zone_not_found",
    },
    "as JSON": {
        "status": 403,
        "headers": {},
        "body": '{"error":"Access denied: zone_not_found"}',
    },
    "with more words": {
        "status": 403,
        "headers": {},
        "body": "Access denied: zone_not_found. Contact support.",
    },
    "with other capitals": {
        "status": 403,
        "headers": {},
        "body": "Access Denied: Zone_Not_Found",
    },
    "in the proxy's words, with no error code": {
        "status": 200,
        "headers": {"x-brd-status-code": "407", "x-brd-error": "Zone not found"},
        "body": "",
    },
}


@pytest.mark.parametrize("name", SAID_IN_ANOTHER_SHAPE)
def test_zone_not_found_in_an_unknown_shape_creates_nothing_and_says_what_to_do(rsps, name):
    rsps.add(responses.POST, REQUEST_URL, **SAID_IN_ANOTHER_SHAPE[name])

    with pytest.raises(ValueError) as error:
        BrightDataSERPAPIWrapper().get_search_results("bright data", zone="my_serp")

    message = str(error.value)
    assert paths(rsps) == ["/request"]
    assert message.startswith('Google search for "bright data" failed and was not retried')
    assert message.endswith(
        'Check the zone "my_serp" at https://brightdata.com/cp/zones: if it is missing, '
        'create a SERP API zone named "my_serp" there.'
    )


def test_the_whole_message_for_such_a_reply(rsps):
    rsps.add(responses.POST, REQUEST_URL, **SAID_IN_ANOTHER_SHAPE["under another status"])

    assert BrightDataSERP().invoke({"query": "bright data"}) == (
        'Google search for "bright data" failed and was not retried (Bright Data replied: '
        'HTTP 401: Access denied: zone_not_found). Check the zone "serp" at '
        "https://brightdata.com/cp/zones: if it is missing, create a SERP API zone named "
        '"serp" there.'
    )


def reply_of(status, body, headers=None):
    reply = requests.Response()
    reply.status_code = status
    reply.encoding = "utf-8"
    reply._content = body.encode("utf-8")
    reply.headers.update(headers or {})
    return reply


@pytest.mark.parametrize(
    "status, body, headers, missing",
    [
        # The three replies seen live.
        (403, "Access denied: zone_not_found", {}, True),
        (400, 'zone "serp" not found', {}, True),
        (200, "", {"x-brd-err-code": "client_10002"}, True),
        # A line break after the text is still the same reply.
        (403, "Access denied: zone_not_found\n", {}, True),
        # Anything else is not.
        (401, "Access denied: zone_not_found", {}, False),
        (404, "Access denied: zone_not_found", {}, False),
        (200, "Access denied: zone_not_found", {}, False),
        (200, "Access denied: zone_not_found", {"x-brd-status-code": "403"}, False),
        (403, "Access denied: zone_not_found_", {}, False),
        (403, "Access denied", {}, False),
        (403, "zone_not_found", {}, False),
        (403, "", {}, False),
        (403, "", {"x-brd-err-code": "client_10090"}, False),
        (401, "Invalid credentials", {}, False),
    ],
)
def test_only_the_known_replies_count_as_a_missing_zone(status, body, headers, missing):
    assert _utilities._zone_missing(reply_of(status, body, headers)) is missing
