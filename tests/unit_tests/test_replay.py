"""Replay tests built from real Bright Data replies.

The fixtures in tests/fixtures/ are scrubbed replies recorded on 2026-10-05 and
copied unchanged from PR-monster (profiles/fixtures/). Each test serves one of
them from a `responses` mock, runs the real tool, and checks two things: the
tool sent the request Bright Data expects, and the recorded reply comes back
through the tool intact. No network, no real key: tests/conftest.py sets
BRIGHT_DATA_API_KEY to test-key for every test.

The reply checks mirror PR-monster's fixtures/expect.yaml, so both repos agree
on what a real reply looks like.

Version note: on langchain-core 1.x (1.2.5 and later) `invoke` with a dict
fills every argument the caller left out from the input schema's defaults,
which overrides the tool's own fields (BrightDataSERP sends brd_json=1 although
its parse_results field is False). On 0.3.x it does not. That is a bug for a
later PR, so nothing here depends on it: SERP sets parse_results=True on the
tool itself (not per call, so it still works once parse_results leaves the call
args). That gives the same request on either line.
"""

import json
import re
from pathlib import Path

import pytest
import responses

from langchain_brightdata import BrightDataSERP

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
FIXTURE_FILES = ["serp-api.json"]

REQUEST_URL = "https://api.brightdata.com/request"


@pytest.fixture
def rsps():
    # Fails the test if a mocked call is never made, and refuses any call
    # that matches no mock instead of letting it reach the network.
    with responses.RequestsMock(assert_all_requests_are_fired=True) as mock:
        yield mock


def load(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def replay(rsps, url, fixture):
    """Serve a recorded reply with its recorded status and content type."""
    reply = fixture["reply"]
    body = reply["body"]
    rsps.add(
        responses.POST,
        url,
        body=body if isinstance(body, str) else json.dumps(body),
        status=reply["status"],
        content_type=reply["headers"]["content-type"],
    )


def sent(rsps, index=0):
    request = rsps.calls[index].request
    return request, json.loads(request.body)


def counted(items, has):
    """Items carrying every `has` field (non-empty)."""
    return [item for item in items if all(item.get(field) for field in has)]


def test_serp_replays_recorded_reply(rsps):
    replay(rsps, REQUEST_URL, load("serp-api.json"))

    # parse_results=True so the request carries brd_json=1 like the recording.
    # Set on the tool: the per-call default differs by langchain-core line.
    output = BrightDataSERP(parse_results=True).invoke({"query": "python programming language"})

    organic = json.loads(output)["organic"]
    assert len(counted(organic, has=["title", "link", "description"])) >= 3

    request, payload = sent(rsps)
    assert payload["zone"] == "serp"
    assert "brd_json=1" in payload["url"]
    assert request.headers["Authorization"] == "Bearer test-key"


@pytest.mark.parametrize("name", FIXTURE_FILES)
def test_fixture_is_scrubbed(name):
    text = (FIXTURES / name).read_text(encoding="utf-8")
    for secret in ("Bearer", "Authorization", "lum-customer"):
        assert secret.lower() not in text.lower(), f"{name} contains {secret!r}"
    customer_id = re.search(r"hl_[0-9a-f]{8}", text)
    assert customer_id is None, f"{name} contains a customer id: {customer_id.group(0)!r}"

    zone = load(name)["meta"]["request"].get("zone")
    if zone is not None:
        assert re.fullmatch(r"<[A-Z0-9_]+>", zone), f"{name} has a real zone name: {zone!r}"


def test_recorded_zones_are_checked():
    # Guards the scrub test above from passing on fixtures that carry no zone.
    zones = [load(name)["meta"]["request"].get("zone") for name in FIXTURE_FILES]
    assert sum(zone is not None for zone in zones) >= 1
