"""BrightDataSearchScrapers searches the public scraper catalogue. It needs no API key.

The catalogues here are small and hand-written, and some dataset ids are made up.
AMAZON_DETAILS copies the input names Bright Data listed for gd_l7q7dkf244hwjntr0 on
2026-12-02, without the output fields.
"""

import asyncio
import json
import sys

import pytest
import requests
import responses
from langchain_core.tools import ToolException
from pydantic import ValidationError

from langchain_brightdata import BrightDataSearchScrapers, brightdata_search_scrapers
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


# The ranking: search_catalogue, with no network at all.

LINKEDIN = scraper("gd_l1viktl72bvl7bjuj0", "LinkedIn people profiles", "linkedin.com")
INSTAGRAM = scraper("gd_l1vikfch901nx3by4", "Instagram - Profiles", "instagram.com")
EBAY = scraper("gd_ltr9mjt81n0zzdk1fb", "eBay products", "ebay.com")
ETSY = scraper("gd_ltppk0jdv1jqz25mz", "Etsy products", "etsy.com")
TARGET = scraper("gd_ltppk5mx2lp0v1k0vo", "Target products", "target.com")
ARGOS = scraper("gd_mpl0aj5d2n0zrf8dc", "Argos products", "argos.co.uk")
CARS = scraper("gd_m3k7x1cars0listings", "Cars listings", "cars.com")
SHOPS = CATALOGUE + [LINKEDIN, INSTAGRAM, EBAY, ETSY, TARGET, ARGOS, CARS]


def names(query, catalogue=SHOPS, **more):
    return [entry["name"] for entry in search_catalogue(catalogue, query, **more)["results"]]


def unmatched(query, catalogue=SHOPS):
    return search_catalogue(catalogue, query)["unmatched_words"]


def no_results(*words):
    return {"results": [], "unmatched_words": list(words), "corrections": {}}


def test_the_scraper_that_holds_every_word_comes_first():
    found = search_catalogue(SHOPS, "amazon reviews")

    assert [entry["name"] for entry in found["results"]] == [
        "Amazon Reviews",
        "Amazon products",
        "amazon sellers info",
        "Google Maps reviews",
    ]
    assert found["results"][0] is REVIEWS
    assert found["unmatched_words"] == []


def test_a_scraper_that_matches_no_word_is_dropped():
    assert search_catalogue(SHOPS, "walmart")["results"] == [WALMART]


def test_only_whole_words_match():
    # "mazon" and "ama" are inside "amazon", and "ebya" is not "ebay".
    for part in ("mazon", "ama", "ebya"):
        assert search_catalogue(SHOPS, part) == no_results(part)


def test_case_and_punctuation_do_not_matter():
    expected = names("amazon reviews")

    assert names("AMAZON Reviews") == expected
    assert names("Amazon, reviews!") == expected
    assert names("amazon's reviews") == expected


def test_filler_words_are_dropped_and_not_listed_as_unmatched():
    found = search_catalogue(SHOPS, "get me all the data from walmart with a scraper")

    assert found == {"results": [WALMART], "unmatched_words": [], "corrections": {}}


def test_a_query_of_filler_only_is_searched_as_written():
    assert search_catalogue(SHOPS, "the data") == {
        "results": [],
        "unmatched_words": ["the", "data"], "corrections": {},
    }


def test_singular_and_plural_are_the_same_word():
    assert names("review") == names("reviews") == ["Amazon Reviews", "Google Maps reviews"]
    assert names("map") == names("maps") == ["Google Maps reviews"]
    assert names("profile") == ["Instagram - Profiles", "LinkedIn people profiles"]
    assert names("car") == ["Cars listings"]


def test_a_domain_is_matched_by_its_site_label():
    assert names("argos.co.uk") == ["Argos products"]
    assert names("www.argos.co.uk") == ["Argos products"]
    assert names("google.com") == ["Google Maps reviews"]
    assert unmatched("argos.co.uk") == []
    assert unmatched("myspace.com") == ["myspace.com"]


@pytest.mark.parametrize(
    "host, name",
    [
        ("uk.linkedin.com", "LinkedIn people profiles"),
        ("maps.google.com", "Google Maps reviews"),
        ("www.ebay.com.au", "eBay products"),
        ("shop.etsy.org.uk", "Etsy products"),
        ("m.walmart.com", "Walmart products"),
    ],
)
def test_the_site_is_the_last_label_before_the_ending(host, name):
    # Not the first label: "uk", "maps", "shop" and "m" are not the site.
    found = search_catalogue(SHOPS, host)

    assert [entry["name"] for entry in found["results"]][:1] == [name]
    assert {entry["domain"] for entry in found["results"]} == {found["results"][0]["domain"]}
    assert found["unmatched_words"] == []


@pytest.mark.parametrize(
    "url",
    [
        "https://www.walmart.com/ip/12345",
        "http://walmart.com",
        "https://www.walmart.com:443/search?q=tv#top",
        "walmart.com/ip/12345",
        "HTTPS://WWW.WALMART.COM/IP/12345",
    ],
)
def test_a_pasted_url_is_searched_by_its_host(url):
    assert search_catalogue(SHOPS, url) == {
        "results": [WALMART],
        "unmatched_words": [],
        "corrections": {},
    }


def test_a_url_and_a_word_can_be_searched_together():
    assert names("https://www.amazon.com/dp/B0CHX1W1XY reviews")[0] == "Amazon Reviews"
    assert unmatched("https://www.amazon.com/dp/B0CHX1W1XY reviews") == []


def test_a_url_of_a_site_the_catalogue_lacks_is_unmatched_as_written():
    assert unmatched("https://www.myspace.com/tom") == ["https://www.myspace.com/tom"]


def test_a_slash_alone_does_not_make_a_word_a_url():
    # "amazon/walmart" is two words that must both be in one scraper.
    assert search_catalogue(SHOPS, "amazon/walmart")["results"] == []


def test_the_ending_of_a_domain_is_not_a_searchable_word():
    # Every scraper here is on a .com or .uk domain. That says nothing about the site.
    for ending in ("com", "uk"):
        assert names(ending) == []
    assert unmatched("walmart com") == ["com"]
    assert names("walmart com") == ["Walmart products"]


def test_an_ending_still_matches_a_name_that_holds_it():
    uk_shop = scraper("gd_uk1", "Amazon UK products", "amazon.co.uk")

    assert names("uk", catalogue=SHOPS + [uk_shop]) == ["Amazon UK products"]


def test_a_rare_word_outranks_a_common_one():
    # Six scrapers say "products". One says "ebay", so that word decides, in either order.
    assert names("products")[0] == "Amazon products"
    assert names("ebay products")[0] == "eBay products"
    assert names("products ebay") == names("ebay products")
    assert len(names("ebay products")) == 5


@pytest.mark.parametrize(
    "typo, name",
    [
        ("linkedn", "LinkedIn people profiles"),
        ("linkdin", "LinkedIn people profiles"),
        ("instgram", "Instagram - Profiles"),
        ("wallmart", "Walmart products"),
        ("walmrt", "Walmart products"),
        ("targat", "Target products"),
    ],
)
def test_a_misspelled_site_name_of_5_letters_or_more_is_repaired(typo, name):
    found = search_catalogue(SHOPS, typo)

    assert [entry["name"] for entry in found["results"]] == [name]
    assert found["unmatched_words"] == []


def test_a_repaired_word_ranks_with_the_other_words():
    found = search_catalogue(SHOPS, "linkedn profiles")

    assert [entry["name"] for entry in found["results"]] == [
        "LinkedIn people profiles",
        "Instagram - Profiles",
    ]
    assert found["unmatched_words"] == []
    assert found["corrections"] == {"linkedn": "linkedin"}


def test_each_repair_is_reported_with_the_site_name_as_the_catalogue_spells_it():
    # The index folds "google" to "googl". The report shows the real spelling.
    found = search_catalogue(SHOPS, "gooogle walmrt reviews")

    assert found["corrections"] == {"gooogle": "google", "walmrt": "walmart"}
    assert found["unmatched_words"] == []
    assert found["results"][0] is GOOGLE_REVIEWS


def test_there_are_no_corrections_when_every_word_is_known_or_unmatched():
    assert search_catalogue(SHOPS, "walmart products")["corrections"] == {}
    assert search_catalogue(SHOPS, "myspace ebya")["corrections"] == {}


@pytest.mark.parametrize("word", ["ebya", "amzn", "esty", "myspace", "best", "companies"])
def test_a_short_or_unrelated_unknown_word_stays_unmatched(word):
    # Four letters are too few to repair, and the longer words are near no site name.
    assert search_catalogue(SHOPS, word) == no_results(word)


def test_unmatched_words_do_not_hide_the_results_for_the_other_words():
    found = search_catalogue(SHOPS, "myspace profiles")

    assert [entry["name"] for entry in found["results"]] == [
        "Instagram - Profiles",
        "LinkedIn people profiles",
    ]
    assert found["unmatched_words"] == ["myspace"]


def test_unmatched_words_are_listed_once_in_query_order():
    assert unmatched("myspace amazon bebo myspace gd_nope") == ["myspace", "bebo", "gd_nope"]


def test_a_dataset_id_is_matched_against_ids_only():
    odd = scraper("gd_other", "gd_l95f notes", "example.com")

    found = search_catalogue(SHOPS + [odd], "gd_l95fol7l1ru6rlo116")

    assert found == {"results": [WALMART], "unmatched_words": [], "corrections": {}}
    # A part of an id finds it too, and the name that holds the same text does not count.
    assert search_catalogue(SHOPS + [odd], "gd_l95f")["results"] == [WALMART]
    assert search_catalogue(SHOPS, "GD_L95FOL7L1RU6RLO116")["results"] == [WALMART]


@pytest.mark.parametrize("word", ["gd_", "gd_l", "gd_l95"])
def test_a_gd_word_of_6_characters_or_fewer_is_not_an_id(word):
    # "gd_" is inside every id. Used as an id it would return the whole catalogue.
    assert search_catalogue(SHOPS, word) == {
        "results": [],
        "unmatched_words": [word],
        "corrections": {},
    }


def test_a_short_gd_word_is_an_ordinary_word():
    gd_shop = scraper("gd_zz9", "GD accessories", "gd.com")

    assert search_catalogue(SHOPS + [gd_shop], "gd_")["results"] == [gd_shop]
    assert len(search_catalogue(SHOPS, "gd_l95f")["results"]) == 1


def test_an_id_and_a_word_can_be_searched_together():
    found = search_catalogue(SHOPS, "gd_nope walmart")

    assert found == {"results": [WALMART], "unmatched_words": ["gd_nope"], "corrections": {}}


def test_the_result_holds_at_most_limit_entries():
    assert len(names("products")) == 5
    assert len(names("products", limit=3)) == 3
    assert len(names("products", limit=10)) == 6
    assert names("products", limit=0) == []


def test_ties_go_by_name_whatever_the_catalogue_order():
    # Same words but the first, so the same score. Upper and lower case sort together.
    fruit = [
        scraper("gd_1", "cherry items", "cherry.com"),
        scraper("gd_2", "Banana items", "banana.com"),
        scraper("gd_3", "apple items", "apple.com"),
        scraper("gd_4", "Damson items", "damson.com"),
    ]
    expected = ["apple items", "Banana items", "cherry items", "Damson items"]

    assert names("items", catalogue=fruit) == expected
    assert names("items", catalogue=list(reversed(fruit))) == expected


def test_the_same_search_gives_the_same_answer_every_time():
    first = search_catalogue(SHOPS, "amazon reviews linkedn myspace")

    assert search_catalogue(SHOPS, "amazon reviews linkedn myspace") == first


def test_equal_names_keep_the_catalogue_order():
    twins = [scraper("gd_b", "Shop items", "shop.com"), scraper("gd_a", "Shop items", "shop.com")]

    assert [entry["dataset_id"] for entry in search_catalogue(twins, "shop")["results"]] == [
        "gd_b",
        "gd_a",
    ]


def test_an_empty_query_matches_nothing():
    assert search_catalogue(SHOPS, "  ") == no_results()


def test_an_empty_catalogue_matches_nothing():
    assert search_catalogue([], "amazon") == no_results("amazon")


def test_entries_that_are_not_objects_are_skipped():
    assert search_catalogue(["junk", None, WALMART], "walmart")["results"] == [WALMART]


# The tool.


def test_returns_compact_json_with_one_option_per_method(rsps):
    serve(rsps, details={AMAZON["dataset_id"]: AMAZON_DETAILS})

    text = BrightDataSearchScrapers().invoke({"query": "amazon products"})

    assert ": " not in text and ", " not in text and "\n" not in text
    reply = json.loads(text)
    # No note and no corrections when there is nothing to say.
    assert list(reply) == ["query", "results", "unmatched_words"]
    assert reply["query"] == "amazon products"
    assert reply["unmatched_words"] == []
    amazon = "gd_l7q7dkf244hwjntr0"
    # "scraper" and "params" are what BrightDataRunScraper takes. No id and no method apart.
    assert reply["results"][0] == {
        "name": "Amazon products",
        "site": "amazon.com",
        "options": [
            {
                "scraper": f"{amazon}/collect_by_url",
                "params": ["url"],
                "optional": ["asin", "origin_url", "zipcode", "language", "all_variations"],
            },
            {
                "scraper": f"{amazon}/discover_by_best_sellers_url",
                "params": ["category_url"],
                "optional": ["collect_child_categories", "zipcode", "all_variations"],
            },
            {
                "scraper": f"{amazon}/discover_by_category_url",
                "params": ["url"],
                "optional": ["sort_by", "zipcode", "all_variation"],
            },
            {
                "scraper": f"{amazon}/discover_by_keyword",
                "params": ["keyword"],
                "optional": ["zipcode", "all_variations"],
            },
            # No required input is an empty list. null means "not known".
            {
                "scraper": f"{amazon}/discover_by_upc",
                "params": [],
                "optional": ["upc", "zipcode", "all_variations"],
            },
        ],
    }


def test_details_are_fetched_only_for_the_returned_hits(rsps):
    serve(rsps)

    reply = find(BrightDataSearchScrapers(), "amazon", limit=2)

    assert [hit["options"][0]["scraper"] for hit in reply["results"]] == [
        f"{AMAZON['dataset_id']}/collect_by_url",
        f"{REVIEWS['dataset_id']}/collect_by_url",
    ]
    assert urls(rsps) == [
        CATALOGUE_URL,
        details_url(AMAZON["dataset_id"]),
        details_url(REVIEWS["dataset_id"]),
    ]


def test_the_default_limit_of_the_tool_is_five(rsps):
    many = [scraper(f"gd_{n}", f"Shop {n}", "shop.com") for n in range(12)]
    serve(rsps, many)
    tool = BrightDataSearchScrapers()

    assert len(find(tool, "shop")["results"]) == 5
    assert len(find(tool, "shop", limit=1)["results"]) == 1
    assert len(find(tool, "shop", limit=10)["results"]) == 10


@pytest.mark.parametrize("limit", [0, 11, -1])
def test_a_limit_outside_1_to_10_is_refused_before_any_request(rsps, limit):
    with pytest.raises(ValidationError):
        BrightDataSearchScrapers().invoke({"query": "amazon", "limit": limit})

    assert len(rsps.calls) == 0


def test_the_model_sees_only_query_and_limit():
    fields = BrightDataSearchScrapers().get_input_schema().model_fields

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

    reply = find(BrightDataSearchScrapers(), "products")

    amazon, walmart = reply["results"]
    assert amazon["options"][0] == {
        "scraper": "gd_l7q7dkf244hwjntr0/collect_by_url",
        "params": ["url"],
        "optional": ["asin", "origin_url", "zipcode", "language", "all_variations"],
    }
    assert walmart == {
        "name": "Walmart products",
        "site": "walmart.com",
        "options": [
            {"scraper": "gd_l95fol7l1ru6rlo116/collect_by_url", "params": None, "optional": None}
        ],
    }
    assert "gd_l95fol7l1ru6rlo116" in reply["note"]
    assert '"params" is null' in reply["note"]
    assert AMAZON["dataset_id"] not in reply["note"]


def test_a_method_the_details_file_lacks_is_marked_unknown(rsps):
    partial = {"collection_methods": {"collect_by_url": {"input_schema": [field("url", True)]}}}
    serve(rsps, details={AMAZON["dataset_id"]: partial})

    reply = find(BrightDataSearchScrapers(), "gd_l7q7dkf244hwjntr0")

    options = reply["results"][0]["options"]
    assert options[0] == {
        "scraper": "gd_l7q7dkf244hwjntr0/collect_by_url",
        "params": ["url"],
        "optional": [],
    }
    assert options[1] == {
        "scraper": "gd_l7q7dkf244hwjntr0/discover_by_best_sellers_url",
        "params": None,
        "optional": None,
    }
    assert "gd_l7q7dkf244hwjntr0" in reply["note"]


def test_an_id_that_is_not_plain_is_never_put_in_an_address(rsps):
    odd = scraper("gd_x/../../secret", "Odd shop", "odd.com")
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [odd]})

    reply = find(BrightDataSearchScrapers(), "odd")

    assert reply["results"][0]["options"] == [
        {"scraper": "gd_x/../../secret/collect_by_url", "params": None, "optional": None}
    ]
    assert urls(rsps) == [CATALOGUE_URL]


def test_no_match_returns_no_results_and_says_what_to_try(rsps):
    serve(rsps)

    reply = find(BrightDataSearchScrapers(), "best myspace scraper")

    assert reply["results"] == []
    # "scraper" is a filler word: it is dropped, so it is not reported.
    assert reply["unmatched_words"] == ["best", "myspace"]
    assert "1 to 3 simple keywords" in reply["note"]
    assert "site name" in reply["note"]
    assert urls(rsps) == [CATALOGUE_URL]


def test_unmatched_words_are_listed_and_results_still_come_back(rsps):
    serve(rsps)

    reply = find(BrightDataSearchScrapers(), "walmart profiles")

    assert [hit["name"] for hit in reply["results"]] == ["Walmart products"]
    assert reply["unmatched_words"] == ["profiles"]
    assert reply["note"] == (
        'No scraper mentions "profiles". The results fit the other words only.'
    )


def test_unmatched_words_and_a_details_failure_share_the_note(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART]})
    rsps.add(responses.GET, details_url(WALMART["dataset_id"]), status=503)

    note = find(BrightDataSearchScrapers(), "walmart profiles")["note"]

    assert 'No scraper mentions "profiles".' in note
    assert "could not be loaded for gd_l95fol7l1ru6rlo116" in note


def test_there_is_no_note_when_there_is_nothing_to_say(rsps):
    serve(rsps)

    assert "note" not in find(BrightDataSearchScrapers(), "walmart")


# Loading the catalogue.


def test_creating_the_tool_sends_no_request(rsps):
    tool = BrightDataSearchScrapers()

    assert tool.name == "brightdata_search_scrapers"
    assert len(rsps.calls) == 0


def test_the_tool_needs_no_api_key(rsps, monkeypatch):
    monkeypatch.delenv("BRIGHT_DATA_API_KEY")
    serve(rsps)

    assert find(BrightDataSearchScrapers(), "walmart")["results"][0]["site"] == "walmart.com"


def test_the_catalogue_is_loaded_on_the_first_search_and_reused_for_24_hours(rsps, monkeypatch):
    clock = {"now": 1000.0}
    monkeypatch.setattr(brightdata_search_scrapers, "_now", lambda: clock["now"])
    serve(rsps)
    tool = BrightDataSearchScrapers()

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
    monkeypatch.setattr(brightdata_search_scrapers, "_now", lambda: clock["now"])
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART]})
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART, AMAZON]})
    for entry in (WALMART, AMAZON):
        rsps.add(responses.GET, details_url(entry["dataset_id"]), json=url_only(entry))
    tool = BrightDataSearchScrapers()

    assert len(find(tool, "products")["results"]) == 1
    clock["now"] += DAY
    assert len(find(tool, "products")["results"]) == 2


def test_each_tool_keeps_its_own_copy(rsps):
    serve(rsps)

    find(BrightDataSearchScrapers(), "walmart")
    find(BrightDataSearchScrapers(), "walmart")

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

    result = BrightDataSearchScrapers().invoke({"query": "amazon"})

    assert result == (
        "Could not load the Bright Data scraper catalogue from "
        f"https://docs.brightdata.com/scrapers.json ({reason}). Try again in a moment."
    )


def test_the_error_reaches_a_tool_call_as_an_error_message(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, status=503)
    call = {"name": "brightdata_search_scrapers", "args": {"query": "amazon"}, "id": "1"}
    call["type"] = "tool_call"

    message = BrightDataSearchScrapers().invoke(call)

    assert message.status == "error"
    assert "Could not load the Bright Data scraper catalogue" in message.content


def test_developers_can_catch_the_error(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, status=503)

    with pytest.raises(ToolException, match="HTTP 503"):
        BrightDataSearchScrapers(handle_tool_error=False).invoke({"query": "amazon"})


def test_a_failed_load_is_tried_again_on_the_next_search(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, status=503)
    serve(rsps)
    tool = BrightDataSearchScrapers()

    assert "Could not load" in tool.invoke({"query": "walmart"})
    assert find(tool, "walmart")["results"][0]["name"] == "Walmart products"


def test_an_old_copy_is_used_when_the_reload_fails_and_no_retry_for_5_minutes(rsps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(brightdata_search_scrapers, "_now", lambda: clock["now"])
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART]})
    rsps.add(responses.GET, CATALOGUE_URL, status=503)
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART, AMAZON]})
    for entry in (WALMART, AMAZON):
        rsps.add(responses.GET, details_url(entry["dataset_id"]), json=url_only(entry))
    tool = BrightDataSearchScrapers()

    find(tool, "products")
    clock["now"] += DAY + 1
    assert [hit["name"] for hit in find(tool, "products")["results"]] == ["Walmart products"]
    assert urls(rsps).count(CATALOGUE_URL) == 2

    # For 5 minutes the old copy answers and the docs site is left alone.
    clock["now"] += 5 * 60 - 1
    assert [hit["name"] for hit in find(tool, "products")["results"]] == ["Walmart products"]
    assert urls(rsps).count(CATALOGUE_URL) == 2

    clock["now"] += 1
    assert len(find(tool, "products")["results"]) == 2
    assert urls(rsps).count(CATALOGUE_URL) == 3


def test_with_no_copy_at_all_every_search_tries_again(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, status=503)
    rsps.add(responses.GET, CATALOGUE_URL, status=503)
    tool = BrightDataSearchScrapers()

    assert "Could not load" in tool.invoke({"query": "walmart"})
    assert "Could not load" in tool.invoke({"query": "walmart"})
    assert urls(rsps).count(CATALOGUE_URL) == 2


# The details of each scraper are kept too, and one search has 20 seconds for them.


def test_details_are_fetched_once_and_reused_for_24_hours(rsps, monkeypatch):
    clock = {"now": 50.0}
    monkeypatch.setattr(brightdata_search_scrapers, "_now", lambda: clock["now"])
    serve(rsps, details={AMAZON["dataset_id"]: AMAZON_DETAILS})
    tool = BrightDataSearchScrapers()
    amazon = details_url(AMAZON["dataset_id"])

    first = find(tool, "amazon")
    assert len(rsps.calls) == 4  # the catalogue and three scrapers

    clock["now"] += DAY - 1
    assert find(tool, "amazon") == first
    assert find(tool, "amazon products", limit=1)["results"][0] == first["results"][0]
    assert len(rsps.calls) == 4

    # A scraper not seen before is the only one asked for.
    find(tool, "amazon walmart")
    assert urls(rsps)[4:] == [details_url(WALMART["dataset_id"])]

    clock["now"] += 1
    find(tool, "gd_l7q7dkf244hwjntr0")
    assert urls(rsps).count(amazon) == 2


def test_each_tool_keeps_its_own_details(rsps):
    serve(rsps)

    find(BrightDataSearchScrapers(), "walmart")
    find(BrightDataSearchScrapers(), "walmart")

    assert urls(rsps).count(details_url(WALMART["dataset_id"])) == 2


def test_details_that_failed_are_asked_for_again(rsps):
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [WALMART]})
    rsps.add(responses.GET, details_url(WALMART["dataset_id"]), status=503)
    rsps.add(responses.GET, details_url(WALMART["dataset_id"]), json=url_only(WALMART))
    tool = BrightDataSearchScrapers()

    assert find(tool, "walmart")["results"][0]["options"][0]["params"] is None
    again = find(tool, "walmart")
    assert again["results"][0]["options"][0]["params"] == ["url"]
    assert "note" not in again


def slow_details(rsps, clock, entry, seconds):
    """Serve a details file that takes `seconds` on the fake clock."""

    def reply(request):
        clock["now"] += seconds
        return (200, {}, json.dumps(url_only(entry)))

    rsps.add_callback(responses.GET, details_url(entry["dataset_id"]), callback=reply)


def test_details_stop_after_20_seconds_and_the_rest_come_back_without_inputs(rsps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(brightdata_search_scrapers, "_now", lambda: clock["now"])
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [AMAZON, REVIEWS, SELLERS]})
    slow_details(rsps, clock, AMAZON, 12)
    slow_details(rsps, clock, REVIEWS, 8)
    tool = BrightDataSearchScrapers()

    reply = find(tool, "amazon")

    products, reviews, sellers = reply["results"]
    assert products["options"][0]["params"] == ["url"]
    assert reviews["options"][0]["params"] == ["url"]
    assert sellers == {
        "name": "amazon sellers info",
        "site": "amazon.com",
        "options": [
            {
                "scraper": f"{SELLERS['dataset_id']}/collect_by_url",
                "params": None,
                "optional": None,
            }
        ],
    }
    assert reply["note"] == (
        f"Time ran out before the inputs were loaded for {SELLERS['dataset_id']}, so "
        '"params" is null there. Search again to get them.'
    )
    # The third details file was never asked for.
    assert len(rsps.calls) == 3

    # The next search has its own 20 seconds, and the two that were loaded are kept.
    slow_details(rsps, clock, SELLERS, 1)
    assert "note" not in find(tool, "amazon")
    assert len(rsps.calls) == 4


def test_a_details_request_never_waits_longer_than_the_time_left(rsps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(brightdata_search_scrapers, "_now", lambda: clock["now"])
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [AMAZON, REVIEWS]})
    slow_details(rsps, clock, AMAZON, 14)
    slow_details(rsps, clock, REVIEWS, 1)

    find(BrightDataSearchScrapers(), "amazon")

    assert [call.request.req_kwargs.get("timeout") for call in rsps.calls] == [30, 20, 6]


def test_details_from_memory_need_no_time(rsps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(brightdata_search_scrapers, "_now", lambda: clock["now"])
    rsps.add(responses.GET, CATALOGUE_URL, json={"scrapers": [AMAZON, REVIEWS, SELLERS]})
    slow_details(rsps, clock, AMAZON, 1)
    slow_details(rsps, clock, SELLERS, 1)
    slow_details(rsps, clock, REVIEWS, 25)
    slow_details(rsps, clock, AMAZON, 1)
    tool = BrightDataSearchScrapers()

    find(tool, "sellers")
    # "amazon" returns products, reviews, sellers. Reviews uses up the time, and sellers
    # is still answered, from memory.
    reply = find(tool, "amazon")

    assert [hit["options"][0]["params"] for hit in reply["results"]] == [["url"]] * 3
    assert "note" not in reply


# The shape of the reply.


def test_the_note_comes_right_after_the_query(rsps):
    serve(rsps)

    reply = find(BrightDataSearchScrapers(), "walmart profiles")

    assert list(reply) == ["query", "note", "results", "unmatched_words"]
    assert list(find(BrightDataSearchScrapers(), "myspace")) == [
        "query",
        "note",
        "results",
        "unmatched_words",
    ]


def test_a_corrected_spelling_is_reported(rsps):
    serve(rsps)

    reply = find(BrightDataSearchScrapers(), "wallmart products")

    assert list(reply) == ["query", "note", "results", "unmatched_words", "corrections"]
    assert reply["query"] == "wallmart products"
    assert reply["corrections"] == {"wallmart": "walmart"}
    assert reply["note"] == 'Read "wallmart" as "walmart".'
    assert reply["results"][0]["name"] == "Walmart products"
    assert reply["unmatched_words"] == []


def test_a_correction_and_an_unmatched_word_share_the_note(rsps):
    serve(rsps)

    note = find(BrightDataSearchScrapers(), "wallmart profiles")["note"]

    assert note == (
        'Read "wallmart" as "walmart". No scraper mentions "profiles". '
        "The results fit the other words only."
    )


def test_a_long_query_is_cut_in_the_reply(rsps):
    serve(rsps)
    long_query = "walmart " + "x" * 5000

    reply = find(BrightDataSearchScrapers(), long_query)

    assert reply["query"] == long_query[:200] + "..."
    assert reply["results"][0]["name"] == "Walmart products"


def test_a_query_of_200_characters_is_not_cut(rsps):
    serve(rsps)
    query = "walmart " + "x" * 192

    assert find(BrightDataSearchScrapers(), query)["query"] == query


def test_spaces_around_and_inside_a_name_or_site_are_tidied(rsps):
    untidy = [
        scraper("gd_b1", " Booking Listings Search", "booking.com"),
        scraper("gd_b2", "Booking -  Hotel  reviews ", " booking.com "),
    ]
    serve(rsps, untidy)

    reply = find(BrightDataSearchScrapers(), "booking")

    assert sorted((hit["name"], hit["site"]) for hit in reply["results"]) == [
        ("Booking - Hotel reviews", "booking.com"),
        ("Booking Listings Search", "booking.com"),
    ]


# What is sent.


def test_no_request_carries_the_api_key(rsps, fake_api_key):
    serve(rsps)

    find(BrightDataSearchScrapers(), "amazon reviews")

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

    tool = BrightDataSearchScrapers(bright_data_api_key="secret-key")
    find(tool, "walmart")

    assert not hasattr(tool, "bright_data_api_key")
    assert len(rsps.calls) == 2
    for call in rsps.calls:
        assert "Authorization" not in call.request.headers
        assert "secret-key" not in str(dict(call.request.headers)) + call.request.url


def test_every_request_has_a_timeout_of_30_seconds_at_most(rsps):
    serve(rsps)

    find(BrightDataSearchScrapers(), "amazon reviews")

    waits = [call.request.req_kwargs.get("timeout") for call in rsps.calls]
    assert len(waits) == 5
    assert waits[0] == 30
    # The details requests share 20 seconds.
    assert all(0 < wait <= 20 for wait in waits[1:])


# The async path. The tool has no _arun of its own: like the other tools here, LangChain
# runs _run in a worker thread.


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio needs a TCP socket pair on Windows, which the offline tests block",
)
def test_an_async_call_gives_the_same_answer(rsps):
    serve(rsps, details={AMAZON["dataset_id"]: AMAZON_DETAILS})
    tool = BrightDataSearchScrapers()

    reply = asyncio.run(tool.ainvoke({"query": "amazon reviews", "limit": 3}))

    assert reply == tool.invoke({"query": "amazon reviews", "limit": 3})
    assert json.loads(reply)["results"][0]["name"] == "Amazon Reviews"
    assert "Authorization" not in rsps.calls[0].request.headers
