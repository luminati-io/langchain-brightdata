"""Every request to Bright Data has a timeout, so a dead connection cannot hang for ever.

Found by the bandit scan (B113) when the security checks were added.
"""

import asyncio
import sys

import pytest
import responses

from langchain_brightdata import BrightDataWebScraperAPI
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


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio needs a TCP socket pair on Windows, which the offline tests block",
)
def test_an_async_call_sends_the_same_requests(monkeypatch):
    # The scraper tool has no async code of its own: ainvoke runs the same call in a thread.
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    records = '[{"title": "a record"}]'
    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.POST, f"{API}/datasets/v3/scrape", json={"snapshot_id": "s1"}, status=202
        )
        rsps.add(responses.GET, f"{API}/datasets/v3/snapshot/s1", body=records, status=200)
        reply = asyncio.run(
            BrightDataWebScraperAPI().ainvoke(
                {"dataset_type": "amazon_product", "url": "https://www.amazon.com/dp/B0863TXGM3"}
            )
        )

        assert reply == records
        assert timeouts(rsps) == [120, 120]
