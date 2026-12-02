"""BrightDataFindScrapers searches the public scraper catalogue. It needs no API key.

The catalogues here are small and hand-written. AMAZON_DETAILS copies the input names
Bright Data listed for gd_l7q7dkf244hwjntr0 on 2026-12-02, without the output fields.
"""

import asyncio
import json
import sys

import pytest
import requests
import responses
from langchain_core.tools import ToolException
from pydantic import ValidationError

from langchain_brightdata import BrightDataFindScrapers, brightdata_find_scrapers
from langchain_brightdata._scraper_search import search_catalogue

CATALOGUE_URL = "https://docs.brightdata.com/scrapers.json"
DAY = 24 * 60 * 60


def details_url(dataset_id):
    return f"https://docs.brightdata.com/scrapers/{dataset_id}.json"


def scraper(dataset_id, name, domain, methods=("collect_by_url",)):
    return {
        "dataset_id": dataset_id,
        "name": name,
        "domain": domain,
        "collection_methods": list(methods),
    }


AMAZON_METHODS = (
    "collect_by_url",
    "discover_by_best_sellers_url",
    "discover_by_category_url",
    "discover_by_keyword",
    "discover_by_upc",
)
AMAZON = scraper("gd_l7q7dkf244hwjntr0", "Amazon products", "amazon.com", AMAZON_METHODS)
REVIEWS = scraper("gd_le8e811kzy4ggddlq", "Amazon Reviews", "amazon.com")
SELLERS = scraper("gd_lhotzucw1etoe5iw1k", "amazon sellers info", "amazon.com")
WALMART = scraper("gd_l95fol7l1ru6rlo116", "Walmart products", "walmart.com")
GOOGLE_REVIEWS = scraper("gd_luzfs1dn2oa0teb81", "Google Maps reviews", "google.com")
CATALOGUE = [WALMART, SELLERS, GOOGLE_REVIEWS, AMAZON, REVIEWS]


def field(name, required=False):
    return {"name": name, "required": required, "type": "text"}


AMAZON_DETAILS = {
    "id": "gd_l7q7dkf244hwjntr0",
    "name": "Amazon products",
    "domain": "amazon.com",
    "collection_methods": {
        "collect_by_url": {
            "input_schema": [
                field("url", True),
                field("asin"),
                field("origin_url"),
                field("zipcode"),
                field("language"),
                field("all_variations"),
            ],
            "output_fields": [{"name": "title", "type": "text"}],
        },
        "discover_by_best_sellers_url": {
            "input_schema": [
                field("category_url", True),
                field("collect_child_categories"),
                field("zipcode"),
                field("all_variations"),
            ]
        },
        "discover_by_category_url": {
            "input_schema": [
                field("url", True),
                field("sort_by"),
                field("zipcode"),
                field("all_variation"),
            ]
        },
        "discover_by_keyword": {
            "input_schema": [field("keyword", True), field("zipcode"), field("all_variations")]
        },
        "discover_by_upc": {
            "input_schema": [field("upc"), field("zipcode"), field("all_variations")]
        },
    },
}


def url_only(entry):
    return {
        "id": entry["dataset_id"],
        "collection_methods": {
            name: {"input_schema": [field("url", True), field("pages")]}
            for name in entry["collection_methods"]
        },
    }


@pytest.fixture
def rsps():
    # The fake key is in the environment here (tests/conftest.py), as a real one would be.
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        yield mock


def serve(rsps, catalogue=CATALOGUE, details=None):
    """Serve the catalogue and a details file for each of its scrapers."""
    rsps.add(responses.GET, CATALOGUE_URL, json={"count": len(catalogue), "scrapers": catalogue})
    for entry in catalogue:
        body = (details or {}).get(entry["dataset_id"]) or url_only(entry)
        rsps.add(responses.GET, details_url(entry["dataset_id"]), json=body)


def find(tool, query, **more):
    return json.loads(tool.invoke({"query": query, **more}))


def urls(rsps):
    return [call.request.url for call in rsps.calls]


# The ranking baseline: search_catalogue, with no network at all.


def test_more_matching_words_rank_first_and_ties_go_by_name():
    found = search_catalogue(CATALOGUE, "amazon reviews")

    # Two words match "Amazon Reviews". One word matches the rest, listed by name.
    assert [entry["name"] for entry in found["results"]] == [
        "Amazon Reviews",
        "Amazon products",
        "amazon sellers info",
        "Google Maps reviews",
    ]
    assert found["unmatched_words"] == []


def test_a_scraper_that_matches_no_word_is_dropped():
    found = search_catalogue(CATALOGUE, "walmart")

    assert found["results"] == [WALMART]


def test_the_search_ignores_case_and_matches_inside_words():
    assert search_catalogue(CATALOGUE, "WALMART")["results"] == [WALMART]
    assert search_catalogue(CATALOGUE, "review")["results"] == [REVIEWS, GOOGLE_REVIEWS]


def test_a_word_can_match_the_domain():
    assert search_catalogue(CATALOGUE, "google.com")["results"] == [GOOGLE_REVIEWS]


def test_a_dataset_id_is_matched_against_ids_only():
    odd = scraper("gd_other", "gd_l95 notes", "example.com")

    found = search_catalogue(CATALOGUE + [odd], "gd_l95fol7l1ru6rlo116")
    by_name = search_catalogue(CATALOGUE + [odd], "gd_l95")

    assert found["results"] == [WALMART]
    assert found["unmatched_words"] == []
    assert by_name["results"] == [WALMART]


def test_the_result_holds_at_most_limit_entries():
    assert len(search_catalogue(CATALOGUE, "amazon reviews", limit=2)["results"]) == 2
    assert len(search_catalogue(CATALOGUE, "amazon reviews")["results"]) == 4


def test_the_default_limit_is_five():
    many = [scraper(f"gd_{n}", f"Shop {n}", "shop.com") for n in range(8)]

    assert len(search_catalogue(many, "shop")["results"]) == 5


def test_words_found_in_no_scraper_are_listed_once():
    found = search_catalogue(CATALOGUE, "myspace amazon myspace gd_nope")

    assert found["results"][0]["domain"] == "amazon.com"
    assert found["unmatched_words"] == ["myspace", "gd_nope"]


def test_no_match_gives_empty_results():
    found = search_catalogue(CATALOGUE, "myspace")

    assert found == {"results": [], "unmatched_words": ["myspace"]}


def test_an_empty_query_matches_nothing():
    assert search_catalogue(CATALOGUE, "  ") == {"results": [], "unmatched_words": []}


# The tool.


def test_returns_compact_json_with_the_inputs_of_each_method(rsps):
    serve(rsps, details={AMAZON["dataset_id"]: AMAZON_DETAILS})

    text = BrightDataFindScrapers().invoke({"query": "amazon products"})

    assert ": " not in text and ", " not in text and "\n" not in text
    reply = json.loads(text)
    assert list(reply) == ["query", "results", "unmatched_words"]
    assert reply["query"] == "amazon products"
    assert reply["unmatched_words"] == []
    assert reply["results"][0] == {
        "id": "gd_l7q7dkf244hwjntr0",
        "name": "Amazon products",
        "site": "amazon.com",
        "methods": [
            {"method": "collect_by_url", "required": ["url"], "optional": 5},
            {"method": "discover_by_best_sellers_url", "required": ["category_url"], "optional": 3},
            {"method": "discover_by_category_url", "required": ["url"], "optional": 3},
            {"method": "discover_by_keyword", "required": ["keyword"], "optional": 2},
            # No required input is an empty list. null means "not known".
            {"method": "discover_by_upc", "required": [], "optional": 3},
        ],
    }


def test_details_are_fetched_only_for_the_returned_hits(rsps):
    serve(rsps)

    reply = find(BrightDataFindScrapers(), "amazon reviews", limit=2)

    assert [hit["id"] for hit in reply["results"]] == [REVIEWS["dataset_id"], AMAZON["dataset_id"]]
    assert urls(rsps) == [
        CATALOGUE_URL,
        details_url(REVIEWS["dataset_id"]),
        details_url(AMAZON["dataset_id"]),
    ]


def test_the_default_limit_of_the_tool_is_five(rsps):
    many = [scraper(f"gd_{n}", f"Shop {n}", "shop.com") for n in range(12)]
    serve(rsps, many)
    tool = BrightDataFindScrapers()

    assert len(find(tool, "shop")["results"]) == 5
    assert len(find(tool, "shop", limit=1)["results"]) == 1
    assert len(find(tool, "shop", limit=10)["results"]) == 10


@pytest.mark.parametrize("limit", [0, 11, -1])
def test_a_limit_outside_1_to_10_is_refused_before_any_request(rsps, limit):
    with pytest.raises(ValidationError):
        BrightDataFindScrapers().invoke({"query": "amazon", "limit": limit})

    assert len(rsps.calls) == 0


def test_the_model_sees_only_query_and_limit():
    fields = BrightDataFindScrapers().get_input_schema().model_fields

    assert list(fields) == ["query", "limit"]
    assert fields["query"].is_required()
    assert fields["limit"].default == 5


@pytest.mark.parametrize(
    "failure",
    [
        {"status": 500, "body": "oops"},
        {"status": 404, "json": {"error": "not found"}},
        {"status": 200, "body": "<html>not json</html>"},
        {"status": 200, "json": ["not", "an", "object"]},
        {"status": 200, "json": {"id": "gd_l95fol7l1ru6rlo116"}},
        {"body": requests.exceptions.ConnectTimeout("timed out")},
    ],
)
def test_a_failed_details_fetch_still_returns_the_hit(rsps, failure):
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART, AMAZON]})
    rsps.add(responses.GET, details_url(WALMART["dataset_id"]), **failure)
    rsps.add(responses.GET, details_url(AMAZON["dataset_id"]), json=AMAZON_DETAILS)

    reply = find(BrightDataFindScrapers(), "products")

    amazon, walmart = reply["results"]
    assert amazon["methods"][0] == {"method": "collect_by_url", "required": ["url"], "optional": 5}
    assert walmart == {
        "id": "gd_l95fol7l1ru6rlo116",
        "name": "Walmart products",
        "site": "walmart.com",
        "methods": [{"method": "collect_by_url", "required": None, "optional": None}],
    }
    assert "gd_l95fol7l1ru6rlo116" in reply["note"]
    assert '"required" is null' in reply["note"]
    assert AMAZON["dataset_id"] not in reply["note"]


def test_a_method_the_details_file_lacks_is_marked_unknown(rsps):
    partial = {"collection_methods": {"collect_by_url": {"input_schema": [field("url", True)]}}}
    serve(rsps, details={AMAZON["dataset_id"]: partial})

    reply = find(BrightDataFindScrapers(), "gd_l7q7dkf244hwjntr0")

    methods = reply["results"][0]["methods"]
    assert methods[0] == {"method": "collect_by_url", "required": ["url"], "optional": 0}
    assert methods[1] == {
        "method": "discover_by_best_sellers_url",
        "required": None,
        "optional": None,
    }
    assert "gd_l7q7dkf244hwjntr0" in reply["note"]


def test_an_id_that_is_not_plain_is_never_put_in_an_address(rsps):
    odd = scraper("gd_x/../../secret", "Odd shop", "odd.com")
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [odd]})

    reply = find(BrightDataFindScrapers(), "odd")

    assert reply["results"][0]["methods"] == [
        {"method": "collect_by_url", "required": None, "optional": None}
    ]
    assert urls(rsps) == [CATALOGUE_URL]


def test_no_match_returns_no_results_and_says_what_to_try(rsps):
    serve(rsps)

    reply = find(BrightDataFindScrapers(), "best myspace scraper")

    assert reply["results"] == []
    assert reply["unmatched_words"] == ["best", "myspace", "scraper"]
    assert "1 to 3 simple keywords" in reply["note"]
    assert "site name" in reply["note"]
    assert urls(rsps) == [CATALOGUE_URL]


def test_unmatched_words_are_listed_and_results_still_come_back(rsps):
    serve(rsps)

    reply = find(BrightDataFindScrapers(), "walmart profiles")

    assert [hit["name"] for hit in reply["results"]] == ["Walmart products"]
    assert reply["unmatched_words"] == ["profiles"]
    assert reply["note"] == (
        'No scraper mentions "profiles". The results fit the other words only.'
    )


def test_unmatched_words_and_a_details_failure_share_the_note(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART]})
    rsps.add(responses.GET, details_url(WALMART["dataset_id"]), status=503)

    note = find(BrightDataFindScrapers(), "walmart profiles")["note"]

    assert 'No scraper mentions "profiles".' in note
    assert "could not be loaded for gd_l95fol7l1ru6rlo116" in note


def test_there_is_no_note_when_there_is_nothing_to_say(rsps):
    serve(rsps)

    assert "note" not in find(BrightDataFindScrapers(), "walmart")


# Loading the catalogue.


def test_creating_the_tool_sends_no_request(rsps):
    tool = BrightDataFindScrapers()

    assert tool.name == "brightdata_find_scrapers"
    assert len(rsps.calls) == 0


def test_the_tool_needs_no_api_key(rsps, monkeypatch):
    monkeypatch.delenv("BRIGHT_DATA_API_KEY")
    serve(rsps)

    assert find(BrightDataFindScrapers(), "walmart")["results"][0]["site"] == "walmart.com"


def test_the_catalogue_is_loaded_on_the_first_search_and_reused_for_24_hours(rsps, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(brightdata_find_scrapers, "_now", lambda: clock["now"])
    serve(rsps)
    tool = BrightDataFindScrapers()

    find(tool, "walmart")
    clock["now"] += DAY - 1
    find(tool, "walmart")
    assert urls(rsps).count(CATALOGUE_URL) == 1

    clock["now"] += 1
    find(tool, "walmart")
    assert urls(rsps).count(CATALOGUE_URL) == 2

    clock["now"] += DAY - 1
    find(tool, "walmart")
    assert urls(rsps).count(CATALOGUE_URL) == 2


def test_a_reloaded_catalogue_replaces_the_old_one(rsps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(brightdata_find_scrapers, "_now", lambda: clock["now"])
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART]})
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART, AMAZON]})
    for entry in (WALMART, AMAZON):
        rsps.add(responses.GET, details_url(entry["dataset_id"]), json=url_only(entry))
    tool = BrightDataFindScrapers()

    assert len(find(tool, "products")["results"]) == 1
    clock["now"] += DAY
    assert len(find(tool, "products")["results"]) == 2


def test_each_tool_keeps_its_own_copy(rsps):
    serve(rsps)

    find(BrightDataFindScrapers(), "walmart")
    find(BrightDataFindScrapers(), "walmart")

    assert urls(rsps).count(CATALOGUE_URL) == 2


@pytest.mark.parametrize(
    "failure, reason",
    [
        ({"status": 503, "body": "down"}, "HTTP 503"),
        ({"status": 200, "body": "<html>"}, "the reply is not JSON"),
        ({"status": 200, "json": {"scrapers": {}}}, "the reply holds no list of scrapers"),
        ({"status": 200, "json": {"scrapers": []}}, "the reply holds no list of scrapers"),
        ({"status": 200, "json": []}, "the reply holds no list of scrapers"),
        ({"body": requests.exceptions.ConnectTimeout("timed out")}, "ConnectTimeout: timed out"),
    ],
)
def test_a_catalogue_that_cannot_be_loaded_is_reported_as_an_error(rsps, failure, reason):
    rsps.add(responses.GET, CATALOGUE_URL, **failure)

    result = BrightDataFindScrapers().invoke({"query": "amazon"})

    assert result == (
        "Could not load the Bright Data scraper catalogue from "
        f"https://docs.brightdata.com/scrapers.json ({reason}). Try again in a moment."
    )


def test_the_error_reaches_a_tool_call_as_an_error_message(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, status=503)
    call = {"name": "brightdata_find_scrapers", "args": {"query": "amazon"}, "id": "1"}
    call["type"] = "tool_call"

    message = BrightDataFindScrapers().invoke(call)

    assert message.status == "error"
    assert "Could not load the Bright Data scraper catalogue" in message.content


def test_developers_can_catch_the_error(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, status=503)

    with pytest.raises(ToolException, match="HTTP 503"):
        BrightDataFindScrapers(handle_tool_error=False).invoke({"query": "amazon"})


def test_a_failed_load_is_tried_again_on_the_next_search(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, status=503)
    serve(rsps)
    tool = BrightDataFindScrapers()

    assert "Could not load" in tool.invoke({"query": "walmart"})
    assert find(tool, "walmart")["results"][0]["name"] == "Walmart products"


def test_an_old_copy_is_used_when_the_reload_fails(rsps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(brightdata_find_scrapers, "_now", lambda: clock["now"])
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART]})
    rsps.add(responses.GET, CATALOGUE_URL, status=503)
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART, AMAZON]})
    for entry in (WALMART, AMAZON):
        rsps.add(responses.GET, details_url(entry["dataset_id"]), json=url_only(entry))
    tool = BrightDataFindScrapers()

    find(tool, "products")
    clock["now"] += DAY + 1
    assert [hit["name"] for hit in find(tool, "products")["results"]] == ["Walmart products"]
    # The old copy is not kept for another day: the next search asks again.
    assert len(find(tool, "products")["results"]) == 2
    assert urls(rsps).count(CATALOGUE_URL) == 3


# What is sent.


def test_no_request_carries_the_api_key(rsps, fake_api_key):
    serve(rsps)

    find(BrightDataFindScrapers(), "amazon reviews")

    assert len(rsps.calls) == 5
    for call in rsps.calls:
        request = call.request
        assert request.method == "GET"
        assert request.url.startswith("https://docs.brightdata.com/scrapers")
        assert "Authorization" not in request.headers
        assert request.body is None
        assert fake_api_key not in request.url
        assert not [value for value in request.headers.values() if fake_api_key in value]


def test_a_key_passed_by_mistake_is_not_sent_either(rsps):
    serve(rsps)

    tool = BrightDataFindScrapers(bright_data_api_key="secret-key")
    find(tool, "walmart")

    assert not hasattr(tool, "bright_data_api_key")
    assert len(rsps.calls) == 2
    for call in rsps.calls:
        assert "Authorization" not in call.request.headers
        assert "secret-key" not in str(dict(call.request.headers)) + call.request.url


def test_every_request_has_a_30_second_timeout(rsps):
    serve(rsps)

    find(BrightDataFindScrapers(), "amazon reviews")

    assert [call.request.req_kwargs.get("timeout") for call in rsps.calls] == [30] * 5


# The async path. The tool has no _arun of its own: like the other tools here, LangChain
# runs _run in a worker thread.


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio needs a TCP socket pair on Windows, which the offline tests block",
)
def test_an_async_call_gives_the_same_answer(rsps):
    serve(rsps, details={AMAZON["dataset_id"]: AMAZON_DETAILS})
    tool = BrightDataFindScrapers()

    reply = asyncio.run(tool.ainvoke({"query": "amazon reviews", "limit": 3}))

    assert reply == tool.invoke({"query": "amazon reviews", "limit": 3})
    assert json.loads(reply)["results"][0]["name"] == "Amazon Reviews"
    assert "Authorization" not in rsps.calls[0].request.headers
