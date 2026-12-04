"""The search tool returns the results, not the whole page.

Found on 2026-12-03: the tool returned Bright Data's whole parsed page. Two Google
shopping searches came back as 1,026,666 and 1,326,255 characters and overflowed the
agent's context, and a plain Google search as 387,111. Most of it is embedded images.

The default reply is now concise: every result with its link, title and description,
the engine's own start of the next page, and the names of the parts left out, as compact
JSON. reply_format="full" returns the whole page, to the character.

The replies served here are real recordings, see tests/fixtures/serp/README.md.
"""

import json
import warnings
from pathlib import Path

import pytest
import responses
from langchain_core.tools import BaseTool

from langchain_brightdata import BrightDataSERP
from langchain_brightdata._utilities import BrightDataSERPAPIWrapper

REQUEST_URL = "https://api.brightdata.com/request"
FIXTURES = Path(__file__).parent.parent / "fixtures" / "serp"

# file -> (the search engine, the search type, the part that holds the results,
#          the next_start the tool returns)
RECORDED = {
    "google-products.json": ("google", None, "organic", 10),
    "google-web.json": ("google", None, "organic", 10),
    "google-page2.json": ("google", None, "organic", 20),
    "bing-web.json": ("bing", None, "organic", 11),
    "bing-page2.json": ("bing", None, "organic", 25),
    "google-shop.json": ("google", "shop", "shopping", 10),
    "google-shop-page2.json": ("google", "shop", "shopping", None),
    "google-isch.json": ("google", "isch", "images", 10),
    "google-isch-page2.json": ("google", "isch", "images", None),
    "google-nws.json": ("google", "nws", "news", 10),
    "google-web-jobs-box.json": ("google", "jobs", "jobs", 10),
}
WEB = [name for name, (_, kind, _, _) in RECORDED.items() if kind is None]
TYPED = [name for name, (_, kind, _, _) in RECORDED.items() if kind is not None]
RESULT_KEYS = {"link", "title", "description"}


def body_of(name):
    # Bytes, so the text is the recording's own on every platform.
    return (FIXTURES / name).read_bytes().decode("utf-8")


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        yield mock


def search(rsps, name, **settings):
    """What the tool returns for the recorded reply `name`."""
    engine, kind, _, _ = RECORDED[name]
    rsps.add(
        responses.POST,
        REQUEST_URL,
        body=(FIXTURES / name).read_bytes(),
        status=200,
        content_type="application/json; charset=utf-8",
    )
    asked = {"query": "pizza", "search_engine": engine}
    if kind:
        asked["search_type"] = kind
    return BrightDataSERP(**settings).invoke(asked)


def reply_to(rsps, page, **asked):
    """What the tool returns when Bright Data replies `page`."""
    rsps.add(responses.POST, REQUEST_URL, body=json.dumps(page), status=200)
    return BrightDataSERP().invoke({"query": "pizza", **asked})


def sent_params(rsps, call=0):
    url = json.loads(rsps.calls[call].request.body)["url"]
    return url.split("?", 1)[1].split("&")


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)


def typed_items(page, part):
    section = page[part]
    return section["items"] if isinstance(section, dict) else section


def one_sentence(text):
    return text.endswith(".") and ". " not in text and "\n" not in text


# --- full: the whole page, unchanged ---------------------------------------------------


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_full_is_the_reply_of_bright_data_to_the_character(rsps, name):
    output = search(rsps, name, reply_format="full")

    assert output == body_of(name)
    assert output.encode("utf-8") == (FIXTURES / name).read_bytes()


def test_the_recordings_hold_what_made_the_replies_too_large():
    page = json.loads(body_of("google-products.json"))

    assert any(text.startswith("data:") for text in strings(page))
    assert "popular_products" in page


# --- the setting ------------------------------------------------------------------------


def test_concise_is_the_default():
    assert BrightDataSERP().reply_format == "concise"


def test_langchains_own_response_format_is_left_as_langchain_defines_it():
    # BaseTool.response_format says whether a tool returns an artifact. The tool's own
    # setting has its own name, so this field keeps BaseTool's default and values.
    tool = BrightDataSERP(reply_format="full")

    assert tool.response_format == BaseTool.model_fields["response_format"].default
    assert tool.response_format == "content"


@pytest.mark.parametrize(
    "settings", [{"reply_format": "short"}, {"response_format": "full"}]
)
def test_a_reply_format_that_does_not_exist_is_refused_when_the_tool_is_created(settings):
    # "full" is not a value of LangChain's response_format, so the old name fails loudly.
    with pytest.raises(ValueError):
        BrightDataSERP(**settings)


# --- concise: the results only ---------------------------------------------------------


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_concise_holds_the_results_the_next_start_and_what_was_omitted_only(rsps, name):
    reply = json.loads(search(rsps, name))

    expected = {"organic", "omitted"} | ({"next_start"} if RECORDED[name][3] else set())
    assert set(reply) == expected
    assert reply["organic"], "no results"
    for result in reply["organic"]:
        assert set(result) <= RESULT_KEYS
        assert result["link"] and result["title"]


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_concise_holds_no_embedded_image(rsps, name):
    output = search(rsps, name)

    assert not any(text.startswith("data:") for text in strings(json.loads(output)))
    assert "base64" not in output


@pytest.mark.parametrize("name", WEB)
def test_every_web_result_is_kept_with_its_fields_as_the_engine_sent_them(rsps, name):
    organic = json.loads(body_of(name))["organic"]

    kept = json.loads(search(rsps, name))["organic"]

    assert len(kept) == len(organic) >= 6
    for result, item in zip(kept, organic):
        assert result == {key: item[key] for key in ("link", "title", "description") if key in item}
        assert result["link"] == item["link"]


def test_a_result_without_a_description_is_kept(rsps):
    page = {
        "general": {"search_engine": "google"},
        "organic": [
            {"link": "https://a.example/", "title": "A", "rank": 1},
            {"link": "https://b.example/", "title": "B", "description": "", "rank": 2},
        ],
    }

    reply = json.loads(reply_to(rsps, page))

    assert reply["organic"] == [
        {"link": "https://a.example/", "title": "A"},
        {"link": "https://b.example/", "title": "B", "description": ""},
    ]


def test_a_google_link_that_hides_the_address_is_passed_through_untouched(rsps):
    links = [item["link"] for item in json.loads(body_of("google-isch.json"))["images"]]
    hidden = [link for link in links if link.startswith("https://www.google.com/goto?url=")]

    kept = [result["link"] for result in json.loads(search(rsps, "google-isch.json"))["organic"]]

    assert hidden and kept == links


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_omitted_names_every_part_that_was_left_out(rsps, name):
    page = json.loads(body_of(name))
    part = RECORDED[name][2]

    omitted = json.loads(search(rsps, name))["omitted"]

    assert omitted == [key for key in page if key not in ("organic", part)]
    assert "general" in omitted
    assert ("pagination" in omitted) == ("pagination" in page)


def test_the_products_of_a_web_search_are_omitted_and_named(rsps):
    omitted = json.loads(search(rsps, "google-products.json"))["omitted"]

    for part in ("popular_products", "ai_overview", "images", "people_also_ask", "top_ads"):
        assert part in omitted


def test_a_part_the_tool_has_never_seen_is_omitted_and_named(rsps):
    page = json.loads(body_of("google-web.json"))
    page["brand_new_part"] = [{"text": "x" * 50000}]

    output = reply_to(rsps, page)

    assert "brand_new_part" in json.loads(output)["omitted"]
    assert "xxxxx" not in output


# --- the searches with a type return their results in the same shape -------------------


@pytest.mark.parametrize("name", TYPED)
def test_a_typed_search_returns_every_one_of_its_results(rsps, name):
    page = json.loads(body_of(name))
    items = typed_items(page, RECORDED[name][2])

    results = json.loads(search(rsps, name))["organic"]

    assert len(results) == len(items) + len(page.get("organic", []))
    for result, item in zip(results, items):
        assert set(result) == RESULT_KEYS, result
        assert result["link"] == item["link"] and result["title"] == item["title"]


def test_a_product_is_described_by_its_price_and_shop(rsps):
    items = json.loads(body_of("google-shop.json"))["shopping"]

    results = json.loads(search(rsps, "google-shop.json"))["organic"]

    for result, item in zip(results, items):
        assert result["description"] == f"Price: {item['price']}. Shop: {item['shop']}."
    assert results[0]["description"] == "Price: $67.04. Shop: Best Buy."


def test_news_and_jobs_keep_their_own_description_and_an_image_gets_its_source(rsps):
    for name, part in (("google-nws.json", "news"), ("google-web-jobs-box.json", "jobs")):
        items = typed_items(json.loads(body_of(name)), part)
        results = json.loads(search(rsps, name))["organic"]
        for result, item in zip(results, items):
            assert result["description"] == item.get("description", item.get("source"))

    images = json.loads(body_of("google-isch.json"))["images"]
    results = json.loads(search(rsps, "google-isch.json"))["organic"]
    assert [result["description"] for result in results] == [item["source"] for item in images]


def test_a_jobs_search_returns_a_web_page_and_its_jobs_box_comes_first(rsps):
    page = json.loads(body_of("google-web-jobs-box.json"))
    # What search_type="jobs" gets today: the reply's input.original_url has no ibp (the
    # tool sends ibp=htl;jobs unencoded), so it is a web search page with a box of jobs in it.
    assert page["general"]["search_type"] == "text"
    assert "ibp" not in page["input"]["original_url"]

    results = json.loads(search(rsps, "google-web-jobs-box.json"))["organic"]

    jobs = page["jobs"]["items"]
    assert [r["link"] for r in results] == [i["link"] for i in jobs + page["organic"]]
    assert len(jobs) == 3


def test_the_images_of_a_web_search_are_not_results(rsps):
    page = json.loads(body_of("google-products.json"))

    reply = json.loads(search(rsps, "google-products.json"))

    assert len(reply["organic"]) == len(page["organic"]) and "images" in reply["omitted"]


# --- items with nothing to use ----------------------------------------------------------


def test_items_with_no_link_and_no_title_are_left_out_and_counted(rsps):
    page = {
        "general": {},
        "organic": [
            {"link": "https://a.example/", "title": "A"},
            {},
            {"description": "Only a description", "rank": 2},
            {"link": "data:image/png;base64,AAAA"},
            "not an object",
            None,
            7,
            {"title": "B"},
            {"link": "https://c.example/"},
        ],
    }

    reply = json.loads(reply_to(rsps, page))

    assert reply["organic"] == [
        {"link": "https://a.example/", "title": "A"},
        {"title": "B"},
        {"link": "https://c.example/"},
    ]
    assert reply["note"] == "6 results with no link and no title were left out."


def test_a_typed_item_with_no_link_and_no_title_is_left_out_the_same_way(rsps):
    page = {
        "general": {},
        "shopping": [
            {"title": "Mouse", "link": "https://a.example/", "price": "$5"},
            {"price": "$7"},
        ],
    }

    reply = json.loads(reply_to(rsps, page, search_type="shop"))

    assert reply["organic"] == [
        {"link": "https://a.example/", "title": "Mouse", "description": "Price: $5."}
    ]
    assert reply["note"] == "1 result with no link and no title was left out."


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_no_recorded_page_has_an_item_left_out(rsps, name):
    reply = json.loads(search(rsps, name))

    assert "note" not in reply and {} not in reply["organic"]


# --- replies that are not a page of results ---------------------------------------------


@pytest.mark.parametrize(
    "reply, had",
    [
        ({"error": "Search failed"}, 'the one top-level key "error"'),
        ({"general": {}, "error": "x"}, 'the top-level keys "general", "error"'),
        ({"knowledge": {"title": "Everest"}}, 'the one top-level key "knowledge"'),
        ({}, "no top-level keys"),
    ],
)
def test_a_json_reply_that_is_not_a_page_of_results_is_an_error_naming_its_keys(
    rsps, reply, had
):
    shown = reply_to(rsps, reply)

    assert shown == (
        f'Google search for "pizza" got a reply that is not a page of results, with {had}.'
    )
    assert one_sentence(shown)


def test_the_full_reply_is_still_returned_as_it_arrived(rsps):
    body = json.dumps({"error": "Search failed"})
    rsps.add(responses.POST, REQUEST_URL, body=body, status=200)

    assert BrightDataSERP(reply_format="full").invoke({"query": "pizza"}) == body


@pytest.mark.parametrize(
    "page, omitted",
    [
        ({"general": {}, "organic": []}, ["general"]),
        ({"general": {}, "knowledge": {"title": "Everest"}}, ["general", "knowledge"]),
        ({"general": {}, "shopping": []}, ["general"]),
    ],
)
def test_a_page_with_no_results_in_it_gives_an_empty_list_and_names_its_parts(
    rsps, page, omitted
):
    kind = "shop" if "shopping" in page else None

    reply = json.loads(reply_to(rsps, page, **({"search_type": kind} if kind else {})))

    assert reply == {"organic": [], "omitted": omitted}


# --- pages -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_next_start_is_the_value_the_engine_gave(rsps, name):
    page = json.loads(body_of(name))

    reply = json.loads(search(rsps, name))

    assert reply.get("next_start") == page.get("pagination", {}).get("next_page_start")
    assert reply.get("next_start") == RECORDED[name][3]


def test_next_start_is_never_worked_out(rsps):
    # Bing's second page starts where Bing says, not at a multiple of ten.
    assert json.loads(search(rsps, "bing-web.json"))["next_start"] == 11
    assert json.loads(search(rsps, "bing-page2.json"))["next_start"] == 25
    assert json.loads(search(rsps, "google-page2.json"))["next_start"] == 20


def test_next_start_on_a_shopping_page_leads_to_other_products(rsps):
    # Checked live on 2026-12-03. Page 1 holds 40 products and says 10: Google's own
    # page 2, not a count of items. That page held 40 products, 3 of them from page 1
    # (the same catalogue id), and named no next page.
    first = json.loads(body_of("google-shop.json"))
    second = json.loads(body_of("google-shop-page2.json"))
    one = json.loads(search(rsps, "google-shop.json"))
    two = json.loads(search(rsps, "google-shop-page2.json"))

    assert one["next_start"] == 10
    assert second["input"]["original_url"].endswith("&udm=28&start=10")
    cids = {item["cid"] for item in first["shopping"]}
    assert sum(item.get("cid") in cids for item in second["shopping"]) == 3
    links = {result["link"] for result in one["organic"]}
    assert sum(result["link"] in links for result in two["organic"]) == 2
    assert len(two["organic"]) == 40 and "next_start" not in two


def test_next_start_on_an_image_page_leads_to_other_images(rsps):
    # Checked live on 2026-12-03. Page 1 holds 50 images and says 10. That page held 100
    # images, none of them from page 1, and named no next page.
    first = json.loads(body_of("google-isch.json"))
    second = json.loads(body_of("google-isch-page2.json"))
    one = json.loads(search(rsps, "google-isch.json"))
    two = json.loads(search(rsps, "google-isch-page2.json"))

    assert one["next_start"] == 10
    assert second["input"]["original_url"].endswith("&udm=2&start=10")
    images = {item["original_image"] for item in first["images"]}
    assert not any(item["original_image"] in images for item in second["images"])
    links = {result["link"] for result in one["organic"]}
    assert not any(result["link"] in links for result in two["organic"])
    assert len(two["organic"]) == 100 and "next_start" not in two


def test_a_page_with_no_next_page_has_no_next_start(rsps):
    page = {"general": {}, "organic": [{"link": "https://a.example/", "title": "A"}]}

    reply = json.loads(reply_to(rsps, page))

    assert "next_start" not in reply and reply["omitted"] == ["general"]


def test_a_next_page_start_the_tool_would_refuse_is_left_out(rsps):
    page = {
        "general": {},
        "organic": [{"link": "https://a.example/", "title": "A"}],
        "pagination": {"next_page_start": 1010},
    }

    assert "next_start" not in json.loads(reply_to(rsps, page))


def test_start_is_sent_to_google_as_start_and_to_bing_as_first(rsps):
    rsps.add(responses.POST, REQUEST_URL, body=body_of("google-page2.json"), status=200)
    tool = BrightDataSERP()

    tool.invoke({"query": "pizza", "start": 10})
    tool.invoke({"query": "pizza", "search_engine": "bing", "start": 11})

    assert sent_params(rsps, 0) == ["q=pizza", "gl=us", "hl=en", "brd_json=1", "start=10"]
    assert sent_params(rsps, 1) == ["q=pizza", "cc=us", "setLang=en", "brd_json=1", "first=11"]


def test_a_search_without_start_sends_the_request_it_always_sent(rsps):
    search(rsps, "google-web.json")

    assert sent_params(rsps) == ["q=pizza", "gl=us", "hl=en", "brd_json=1"]


@pytest.mark.parametrize("value, sent", [("10", "start=10"), (0, "start=0"), (1000, "start=1000")])
def test_a_start_from_0_to_1000_is_sent(rsps, value, sent):
    rsps.add(responses.POST, REQUEST_URL, body=body_of("google-page2.json"), status=200)

    BrightDataSERP().invoke({"query": "pizza", "start": value})

    assert sent_params(rsps)[-1] == sent


@pytest.mark.parametrize(
    "value, shown",
    [(1.5, "1.5"), ("abc", '"abc"'), ("", '""'), (True, "true"), (-1, "-1"), (1001, "1001")]
    + [(10**30, "1000000000000000000000000000000")],
)
def test_a_start_that_cannot_be_sent_gets_one_plain_sentence_and_no_request(rsps, value, shown):
    output = BrightDataSERP().invoke({"query": "pizza", "start": value})

    assert output == (
        "start must be a whole number from 0 to 1000, the next_start value of the previous "
        f"reply, not {shown}."
    )
    assert one_sentence(output)
    assert len(rsps.calls) == 0


def test_a_tool_call_with_a_start_that_cannot_be_sent_is_an_error_message(rsps):
    call = {
        "name": "brightdata_serp",
        "args": {"query": "pizza", "start": "abc"},
        "id": "call_1",
        "type": "tool_call",
    }

    message = BrightDataSERP().invoke(call)

    assert message.status == "error"
    assert message.content.startswith("start must be a whole number from 0 to 1000")
    assert len(rsps.calls) == 0


@pytest.mark.parametrize("value", [True, 1.5, -1, 1001, "abc"])
def test_the_wrapper_refuses_the_same_starts(rsps, value):
    with pytest.raises(ValueError, match="start must be a whole number from 0 to 1000"):
        BrightDataSERPAPIWrapper().get_search_results("pizza", start=value)
    assert len(rsps.calls) == 0


# --- what the model is offered ---------------------------------------------------------


def test_the_model_can_page_and_cannot_choose_raw_html_or_the_whole_page():
    tool = BrightDataSERP()
    offered = tool.args_schema.model_json_schema()["properties"]

    assert "start" in offered and "start" in tool.get_input_schema().model_fields
    assert "next_start" in offered["start"]["description"]
    for name in ("parse_results", "reply_format", "response_format", "zone"):
        assert name not in offered
        assert name not in tool.get_input_schema().model_fields
    assert "title, link and description" in tool.description and "next_start" in tool.description


# --- parse_results in a call: the 0.2.0 way to ask for JSON ----------------------------

PARSED = json.dumps({"general": {}, "organic": [{"link": "https://a.example/", "title": "A"}]})
HTML = "<html><body>results</body></html>"


@pytest.mark.parametrize("on_tool, body", [(True, PARSED), (False, HTML)])
def test_parse_results_in_a_call_that_the_tool_follows_anyway_is_ignored_with_one_warning(
    rsps, on_tool, body
):
    rsps.add(responses.POST, REQUEST_URL, body=body, status=200)
    tool = BrightDataSERP(parse_results=on_tool)
    expected = tool.invoke({"query": "pizza"})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = tool.invoke({"query": "pizza", "parse_results": on_tool})

    told = [w for w in caught if "parse_results" in str(w.message)]
    assert len(told) == 1 and issubclass(told[0].category, DeprecationWarning)
    assert "parse_results in a search call is deprecated and ignored" in str(told[0].message)
    # The warning names the line that made the call, not a line inside a library.
    assert told[0].filename == __file__
    assert output == expected
    assert ("brd_json=1" in sent_params(rsps, 1)) == on_tool


def test_the_documented_0_2_0_call_still_returns_json(rsps):
    rsps.add(responses.POST, REQUEST_URL, body=PARSED, status=200)

    with pytest.warns(DeprecationWarning, match="parse_results in a search call"):
        output = BrightDataSERP().invoke({"query": "pizza", "parse_results": True})

    assert json.loads(output)["organic"] == [{"link": "https://a.example/", "title": "A"}]


@pytest.mark.parametrize("on_tool", [True, False])
def test_parse_results_in_a_call_that_the_tool_would_not_follow_is_refused_in_one_sentence(
    rsps, on_tool
):
    tool = BrightDataSERP(parse_results=on_tool)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        output = tool.invoke({"query": "pizza", "parse_results": not on_tool})

    asked, setting = not on_tool, f"BrightDataSERP(parse_results={not on_tool})"
    assert output.startswith(f"parse_results={asked} cannot be set in a search call")
    assert output.endswith(f"create the tool with {setting}.") and one_sentence(output)
    assert len(rsps.calls) == 0
    assert not [w for w in caught if "parse_results" in str(w.message)]


def test_a_parse_results_value_that_is_not_true_or_false_is_refused(rsps):
    output = BrightDataSERP().invoke({"query": "pizza", "parse_results": "maybe"})

    assert output.startswith('parse_results="maybe" cannot be set in a search call')
    assert len(rsps.calls) == 0


# --- replies that are not a parsed page are returned as they always were ---------------


def test_raw_html_set_on_the_tool_is_returned_as_it_arrived(rsps):
    html = "<html><body>" + "result " * 500 + "</body></html>"
    rsps.add(responses.POST, REQUEST_URL, body=html, status=200)

    output = BrightDataSERP(parse_results=False).invoke({"query": "pizza"})

    assert output == html
    assert "brd_json" not in json.loads(rsps.calls[0].request.body)["url"]


@pytest.mark.parametrize(
    "body", ["<html>not a parsed page</html>", "plain text", "[1, 2, 3]", '"text"']
)
def test_a_reply_that_is_not_a_json_object_is_returned_as_it_arrived(rsps, body):
    rsps.add(responses.POST, REQUEST_URL, body=body, status=200)

    assert BrightDataSERP().invoke({"query": "pizza"}) == body


def test_a_page_with_only_its_frame_is_still_an_error(rsps):
    page = {"general": {}, "input": {}, "navigation": [], "pagination": {}}

    assert "no results in it" in reply_to(rsps, page)


# --- compact JSON, and sizes -----------------------------------------------------------


@pytest.mark.parametrize("name", sorted(RECORDED))
def test_concise_is_compact_json(rsps, name):
    output = search(rsps, name)

    assert output == json.dumps(json.loads(output), ensure_ascii=False, separators=(",", ":"))


def test_concise_keeps_every_character_as_it_is(rsps):
    page = {"general": {}, "organic": [{"link": "https://a.example/", "title": "Café 東京"}]}

    output = reply_to(rsps, page)

    assert output == (
        '{"organic":[{"link":"https://a.example/","title":"Café 東京"}],"omitted":["general"]}'
    )


# Measured on these recordings, in characters: Bright Data's reply as recorded (images cut
# to 200 characters), and the concise reply. Not a limit the tool applies: it cuts no result.
# Shopping and image pages are the largest: 40 to 100 results, each with a long link.
SIZES = {
    "bing-page2.json": (49458, 3942),
    "bing-web.json": (10046, 3230),
    "google-isch-page2.json": (99098, 41181),
    "google-isch.json": (73154, 21558),
    "google-nws.json": (18759, 5311),
    "google-page2.json": (21499, 4675),
    "google-products.json": (56325, 3568),
    "google-shop-page2.json": (58863, 23376),
    "google-shop.json": (58282, 23270),
    "google-web-jobs-box.json": (53130, 21157),
    "google-web.json": (17393, 4613),
}


@pytest.mark.parametrize("name", sorted(SIZES))
def test_the_concise_reply_of_each_recording_has_the_measured_size(rsps, name):
    recorded, concise = SIZES[name]

    assert len(body_of(name)) == recorded
    assert len(search(rsps, name)) == concise
