"""Every request to Bright Data has a timeout, so a dead connection cannot hang for ever.

Found by the bandit scan (B113) when the security checks were added.
"""

import pytest
import responses

from langchain_brightdata import _utilities
from langchain_brightdata._utilities import BrightDataWebScraperAPIWrapper

API = "https://api.brightdata.com"


def timeouts(rsps):
    return [call.request.req_kwargs.get("timeout") for call in rsps.calls]


def test_the_scraper_requests_have_a_timeout(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.POST, f"{API}/datasets/v3/scrape", json={"snapshot_id": "s1"}, status=202
        )
        rsps.add(responses.GET, f"{API}/datasets/v3/snapshot/s1", body="[]", status=200)
        BrightDataWebScraperAPIWrapper().get_dataset_data("gd_x", "https://example.com")

        assert timeouts(rsps) == [120, 120]


def test_the_async_scraper_request_has_a_timeout(monkeypatch):
    sent = {}

    class Reply:
        async def __aenter__(self):
            return "reply"

        async def __aexit__(self, *error):
            return False

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *error):
            return False

        def post(self, url, **kwargs):
            sent.update(kwargs)
            return Reply()

    monkeypatch.setattr(_utilities.aiohttp, "ClientSession", Session)
    call = BrightDataWebScraperAPIWrapper().get_dataset_data_async("gd_x", "https://example.com")

    # Nothing here waits on the network, so the call runs to its end without an event loop.
    with pytest.raises(StopIteration):
        call.send(None)

    assert sent["timeout"].total == 120
