"""The search tool creates its zone when the account does not have it.

A new Bright Data account has no SERP API zone, so the first search used to come
back as the text `zone "serp" not found`. Now the wrapper creates the zone and
keeps searching until the zone answers.

The replies below copy what Bright Data sent on 2026-11-25: a missing zone is
either HTTP 400 with `zone "<name>" not found`, or HTTP 200 with an empty body
and the header `x-brd-err-code: client_10002`. A zone created through POST /zone
went on answering "not found" for up to about two minutes.
"""

import asyncio
import json
import sys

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
