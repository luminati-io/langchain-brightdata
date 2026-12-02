"""The search address carries the query parameters Bright Data's SERP API documents.

Read 2026-12-01:
- https://docs.brightdata.com/scraping-automation/serp-api/query-parameters/google
- https://docs.brightdata.com/scraping-automation/serp-api/query-parameters/bing

Measured live the same day, before this was fixed: Bing was sent Google's names, and
Bright Data answered "these query parameters have unacceptable name and/or value and
were removed: gl, hl, tbm". A Bing search for the US in English then came back from
another country in 91 of 115 calls, and a Bing "news" search was a plain web search.
"""

import json

import pytest
import responses

from langchain_brightdata import BrightDataSERP

REQUEST_URL = "https://api.brightdata.com/request"
RESULTS = json.dumps({"organic": [{"link": "https://brightdata.com/", "title": "Bright Data"}]})


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        mock.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)
        yield mock


def sent_params(rsps):
    url = json.loads(rsps.calls[0].request.body)["url"]
    return url.split("?", 1)[1].split("&")


def search(**settings):
    # parse_results is set here because its default differs between langchain-core
    # versions: the input schema says True and the tool itself says False.
    return BrightDataSERP().invoke({"query": "pizza", "parse_results": True, **settings})


def test_google_gets_its_own_names_for_country_and_language(rsps):
    search(search_engine="google", country="de", language="fr")

    assert sent_params(rsps) == ["q=pizza", "gl=de", "hl=fr", "brd_json=1"]


def test_bing_gets_its_own_names_for_country_and_language(rsps):
    search(search_engine="bing", country="de", language="fr")

    assert sent_params(rsps) == ["q=pizza", "cc=de", "setLang=fr", "brd_json=1"]


def test_bing_also_asks_bright_data_for_a_proxy_in_that_country(rsps):
    # https://docs.brightdata.com/api-reference/rest-api/serp/scrape-serp: "country:
    # Two-letter ISO 3166-1 country code for proxy location".
    search(search_engine="bing", country="de")

    assert json.loads(rsps.calls[0].request.body) == {
        "zone": "serp",
        "url": "https://www.bing.com/search?q=pizza&cc=de&setLang=en&brd_json=1",
        "format": "raw",
        "country": "de",
    }


def test_google_keeps_the_country_in_the_address_only(rsps):
    search(search_engine="google", country="de")

    assert "country" not in json.loads(rsps.calls[0].request.body)


@pytest.mark.parametrize(
    "search_type, sent",
    [
        ("isch", "udm=2"),  # "tbm=isch" was retired in March 2026
        ("shop", "udm=28"),
        ("nws", "tbm=nws"),
        ("jobs", "ibp=htl;jobs"),
        ("vid", "tbm=vid"),  # documented, and not one of the tool's own options
    ],
)
def test_google_search_types_are_the_documented_ones(rsps, search_type, sent):
    search(search_type=search_type)

    params = sent_params(rsps)
    assert sent in params
    assert [p for p in params if p.startswith(("tbm=", "udm=", "ibp="))] == [sent]


@pytest.mark.parametrize("search_type", ["isch", "shop", "nws", "jobs"])
def test_a_search_type_on_bing_is_refused_before_any_call(rsps, search_type):
    answer = search(search_engine="bing", search_type=search_type)

    assert len(rsps.calls) == 0
    assert f'search_type "{search_type}" works only with Google' in answer
    assert 'set search_engine to "google"' in answer


def test_bing_with_no_search_type_is_a_plain_search(rsps):
    search(search_engine="bing")

    assert sent_params(rsps) == ["q=pizza", "cc=us", "setLang=en", "brd_json=1"]


@pytest.mark.parametrize("engine", ["google", "bing"])
@pytest.mark.parametrize(
    "device, sent",
    [("mobile", "brd_mobile=1"), ("ios", "brd_mobile=ios"), ("android", "brd_mobile=android")],
)
def test_the_device_is_sent_the_same_way_to_both_engines(rsps, engine, device, sent):
    search(search_engine=engine, device_type=device)

    assert sent_params(rsps)[-1] == sent


def test_the_model_is_told_search_types_are_for_google():
    described = BrightDataSERP().args_schema.model_json_schema()["properties"]["search_type"]

    assert "Google only" in described["description"]
