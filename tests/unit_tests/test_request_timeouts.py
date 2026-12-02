"""Every request to Bright Data has a timeout, so a dead connection cannot hang for ever.

Found by the bandit scan (B113) when the security checks were added.
"""

import responses

from langchain_brightdata._utilities import (
    BrightDataUnlockerAPIWrapper,
    BrightDataWebScraperAPIWrapper,
)

API = "https://api.brightdata.com"


def timeouts(rsps):
    return [call.request.req_kwargs.get("timeout") for call in rsps.calls]


def test_the_unlocker_request_has_a_timeout():
    with responses.RequestsMock() as rsps:
        rsps.add(responses.POST, f"{API}/request", body="<html>page</html>", status=200)
        BrightDataUnlockerAPIWrapper().get_page_content("https://example.com")

        assert timeouts(rsps) == [120]


def test_the_scraper_requests_have_a_timeout(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    with responses.RequestsMock() as rsps:
        rsps.add(
            responses.POST, f"{API}/datasets/v3/scrape", json={"snapshot_id": "s1"}, status=202
        )
        rsps.add(responses.GET, f"{API}/datasets/v3/snapshot/s1", body="[]", status=200)
        BrightDataWebScraperAPIWrapper().get_dataset_data("gd_x", "https://example.com")

        assert timeouts(rsps) == [120, 120]
