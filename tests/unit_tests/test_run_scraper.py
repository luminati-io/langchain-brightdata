"""BrightDataRunScraper runs a ready-made scraper and returns its records as JSON.

The replies come from tests/fixtures/run_scraper/replies.json, captured live on
2026-12-02. Three more are taken from the older recordings of the same API: the 202 of a
job download that is not ready (fetch-snapshot.json), and the replies to an unknown
dataset id and to a wrong key (fetch-errors.json). The few replies written by hand say so.
"""

import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
import responses
from langchain_core.tools import ToolException

from langchain_brightdata import BrightDataRunScraper, BrightDataSearchScrapers
from langchain_brightdata import brightdata_run_scraper as run_module
from langchain_brightdata.brightdata_run_scraper import _parse_scraper
from langchain_brightdata.brightdata_search_scrapers import _hit

FIXTURES = Path(__file__).parents[1] / "fixtures"
SAID = json.loads((FIXTURES / "run_scraper" / "replies.json").read_text("utf-8"))
OLDER_JOBS = json.loads((FIXTURES / "fetch-snapshot.json").read_text("utf-8"))
OLDER_ERRORS = json.loads((FIXTURES / "fetch-errors.json").read_text("utf-8"))
CATALOGUE = Path(__file__).parents[2] / "evals" / "scraper_search" / "catalogue_snapshot.json"

SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
JOB = "sd_example"
SNAPSHOT = f"https://api.brightdata.com/datasets/v3/snapshot/{JOB}"
PROGRESS = f"https://api.brightdata.com/datasets/v3/progress/{JOB}"
LINKEDIN = "gd_l1vikfnt1wgvvqz95w"
AMAZON = "gd_l7q7dkf244hwjntr0"
WALMART = "gd_l95fol7l1ru6rlo116"
COMPANY = {"url": "https://www.linkedin.com/company/bright-data"}
CABLE = {"keyword": "usb c cable"}
DEAD = {"url": "https://www.amazon.com/dp/B08L5TNJHG"}
KEYWORD = f"{AMAZON}/discover_by_keyword"


class Clock:
    """Stands in for the time module: sleeping moves the clock and takes no real time."""

    def __init__(self):
        self.now = 1000.0
        self.slept = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(run_module, "time", clock)
    return clock


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        yield mock


def serve(rsps, reply, method=responses.POST, url=SCRAPE):
    """Serve one recorded reply."""
    rsps.add(
        method,
        url,
        body=reply["body"],
        status=reply["status"],
        content_type=reply.get("content_type", "application/json"),
        headers=reply.get("headers"),
    )


def run(tool=None, **args):
    return json.loads((tool or BrightDataRunScraper()).invoke(args))


def query(call):
    return {name: values[0] for name, values in parse_qs(urlsplit(call.request.url).query).items()}


def posts(rsps):
    return [call for call in rsps.calls if call.request.method == "POST"]


# A run that answers at once.


def test_a_collect_returns_the_records_as_compact_json(rsps):
    serve(rsps, SAID["collect done"])

    text = BrightDataRunScraper().invoke(
        {"scraper": f"{LINKEDIN}/collect_by_url", "params": COMPANY}
    )

    assert "\n" not in text and '": ' not in text
    reply = json.loads(text)
    # No job id, no note and no errors when there is nothing to say.
    assert list(reply) == ["scraper", "status", "count", "records"]
    assert reply["scraper"] == {"id": LINKEDIN, "method": "collect_by_url"}
    assert reply["status"] == "done"
    assert reply["count"] == 1
    assert reply["records"][0]["name"] == "Bright Data"
    assert reply["records"][0]["followers"] == 53032


def test_a_collect_sends_one_input_and_no_discover_settings(rsps):
    serve(rsps, SAID["collect done"])

    run(scraper=f"{LINKEDIN}/collect_by_url", params=COMPANY, limit=5)

    (call,) = rsps.calls
    assert call.request.method == "POST"
    assert query(call) == {"dataset_id": LINKEDIN, "format": "json", "include_errors": "true"}
    assert json.loads(call.request.body) == [COMPANY]
    assert call.request.headers["Authorization"] == "Bearer test-key"


def test_a_bare_dataset_id_means_collect_by_url(rsps):
    serve(rsps, SAID["collect done"])

    reply = run(scraper=LINKEDIN, params=COMPANY)

    assert reply["scraper"] == {"id": LINKEDIN, "method": "collect_by_url"}
    assert "type" not in query(rsps.calls[0])


def test_a_discover_sends_its_method_and_the_limit(rsps):
    serve(rsps, SAID["discover with fields"])

    reply = run(scraper=KEYWORD, params=CABLE, limit=3)

    sent = query(rsps.calls[0])
    assert sent["type"] == "discover_new"
    assert sent["discover_by"] == "keyword"
    assert sent["limit_per_input"] == "3"
    assert json.loads(rsps.calls[0].request.body) == [CABLE]
    assert reply["scraper"] == {"id": AMAZON, "method": "discover_by_keyword"}
    assert reply["count"] == 3 and len(reply["records"]) == 3
    assert reply["note"] == "Returned 3 records, the limit. Ask for a higher limit to get more."


def test_the_default_limit_is_the_tools_default_limit(rsps):
    serve(rsps, SAID["discover with fields"])
    serve(rsps, SAID["discover with fields"])

    assert "note" not in run(scraper=KEYWORD, params=CABLE)
    run(BrightDataRunScraper(default_limit=2), scraper=KEYWORD, params=CABLE)

    assert [query(call)["limit_per_input"] for call in rsps.calls] == ["10", "2"]


def test_more_rows_than_the_limit_are_cut_to_the_limit(rsps):
    # The recording holds 3 records. A scraper can return more rows than were asked for.
    serve(rsps, SAID["discover with fields"])

    reply = run(scraper=KEYWORD, params=CABLE, limit=2)

    assert reply["count"] == 2 and len(reply["records"]) == 2
    assert reply["note"] == "Returned 2 records, the limit. Ask for a higher limit to get more."


def test_fields_are_asked_of_bright_data_and_nothing_else_is_kept(rsps):
    serve(rsps, SAID["discover with fields"])

    reply = run(scraper=KEYWORD, params=CABLE, limit=5, fields=["title", "asin", "final_price"])

    assert query(rsps.calls[0])["custom_output_fields"] == "title|asin|final_price"
    # Bright Data adds "discovery_input" to each record. The caller did not ask for it.
    assert [list(record) for record in reply["records"]] == [["title", "asin", "final_price"]] * 3
    assert reply["records"][1]["asin"] == "B088NRLMPV"
    assert "note" not in reply


def test_a_collect_with_fields_returns_only_those_fields(rsps):
    serve(rsps, SAID["collect with limit_per_input and fields"])

    reply = run(scraper=LINKEDIN, params=COMPANY, fields=["name", "followers"])

    assert reply["records"] == [{"name": "Bright Data", "followers": 53032}]


# A slow job: 202, then the same tool with the job id.


def test_a_slow_job_returns_running_with_the_job_id(rsps, clock):
    serve(rsps, SAID["discover still running"])

    reply = run(BrightDataRunScraper(wait_seconds=0), scraper=KEYWORD, params=CABLE, limit=3)

    assert list(reply) == ["scraper", "status", "job_id", "note", "count", "records"]
    assert reply["status"] == "running"
    assert reply["job_id"] == JOB
    assert reply["count"] == 0 and reply["records"] == []
    assert reply["note"] == (
        "The job is still running. Call this tool again in about 30 seconds with job_id "
        '"sd_example" to get the records. Repeat limit and fields in that call if you set them.'
    )
    # wait_seconds=0: the one request that started the job, and no waiting.
    assert len(rsps.calls) == 1 and clock.slept == []


def test_running_then_still_running_then_ready(rsps):
    serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["snapshot running"], responses.GET, SNAPSHOT)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    tool = BrightDataRunScraper(wait_seconds=0)

    started = run(tool, scraper=KEYWORD, params=CABLE, limit=3)
    waiting = run(tool, job_id=started["job_id"])
    done = run(tool, job_id=started["job_id"], limit=3)

    assert waiting == {
        "status": "running",
        "job_id": JOB,
        "note": (
            'The job is still running (Bright Data says "running"). Call this tool again in '
            'about 30 seconds with job_id "sd_example".'
        ),
        "count": 0,
        "records": [],
    }
    assert list(done) == ["status", "job_id", "note", "count", "records"]
    assert done["status"] == "done" and done["job_id"] == JOB
    assert done["count"] == 3
    asins = [record["asin"] for record in done["records"]]
    assert asins == ["B088NRLMPV", "B0DDQ9HSRJ", "B08FYNN55Z"]
    # One paid request, and two free ones that carry only the format.
    assert [call.request.method for call in rsps.calls] == ["POST", "GET", "GET"]
    assert [query(call) for call in rsps.calls[1:]] == [{"format": "json"}] * 2


def test_a_pickup_names_the_scraper_only_when_the_caller_repeats_it(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, scraper=KEYWORD)

    assert reply["scraper"] == {"id": AMAZON, "method": "discover_by_keyword"}
    assert len(rsps.calls) == 1 and rsps.calls[0].request.method == "GET"


def test_fields_are_trimmed_by_the_tool_at_pickup(rsps):
    # Bright Data refuses custom_output_fields on a job download (the recording
    # "fields on a job download"), so the tool never sends it there.
    assert SAID["fields on a job download"]["status"] == 400
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, fields=["title", "final_price"])

    assert query(rsps.calls[0]) == {"format": "json"}
    assert [list(record) for record in reply["records"]] == [["title", "final_price"]] * 3
    assert reply["records"][0]["final_price"] == 9.99


def test_a_limit_under_what_the_job_holds_says_how_to_get_the_rest(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, limit=2, fields=["asin"])

    assert reply["records"] == [{"asin": "B088NRLMPV"}, {"asin": "B0DDQ9HSRJ"}]
    assert reply["note"] == (
        "Returned 2 records, the limit. The job holds 3: call again with this job_id and a "
        "higher limit to get more."
    )


def test_an_unknown_field_at_pickup_lists_the_fields_the_records_have(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    some = run(job_id=JOB, fields=["asin", "no_such_field"])
    none = run(job_id=JOB, fields=["no_such_field"])

    assert some["records"][0] == {"asin": "B088NRLMPV"}
    assert "No record has a field named no_such_field. The records have these fields: " in (
        some["note"]
    )
    assert "title, " in some["note"] and "final_price" in some["note"]
    # With no known field at all the records come back whole.
    assert "so fields was ignored" in none["note"]
    assert none["records"][0]["asin"] == "B088NRLMPV" and len(none["records"][0]) > 50


def test_an_unknown_job_is_failed(rsps):
    serve(rsps, SAID["unknown job"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB)

    assert reply == {
        "status": "failed",
        "job_id": JOB,
        "note": (
            "Bright Data knows no job with this job_id (Bright Data replied: HTTP 404: "
            "Snapshot does not exist). Check the id, or run the scraper again."
        ),
        "count": 0,
        "records": [],
    }


@pytest.mark.parametrize("said", ["Snapshot is empty", "Snapshot expired"])
def test_a_job_with_no_records_to_give_is_failed_with_bright_datas_reason(rsps, said):
    # Written by hand: no expired or empty job was at hand to record. The docs give HTTP 400.
    rsps.add(responses.GET, SNAPSHOT, body=said, status=400, content_type="text/html")

    reply = run(job_id=JOB)

    assert reply["status"] == "failed"
    assert reply["note"] == (
        f"Bright Data has no records for this job (Bright Data replied: HTTP 400: {said})."
    )
    assert reply["count"] == 0 and reply["records"] == []


@pytest.mark.parametrize("state", ["failed", "canceled"])
def test_a_job_that_bright_data_ended_is_failed(rsps, state):
    # Written by hand, in the shape of the recorded "snapshot running" reply.
    rsps.add(responses.GET, SNAPSHOT, json={"status": state}, status=202)

    reply = run(job_id=JOB)

    assert reply["status"] == "failed"
    assert reply["note"].startswith("The job ended without records (Bright Data replied: HTTP 202")
    assert state in reply["note"]


@pytest.mark.parametrize("job_id", ["sd_x/../../zone", "sd x", "sd_x?format=csv", "a" * 101])
def test_a_job_id_that_is_not_plain_is_never_put_in_an_address(rsps, job_id):
    result = BrightDataRunScraper().invoke({"job_id": job_id})

    assert result.startswith('job_id must be the id that a "running" reply gave')
    assert len(rsps.calls) == 0


def test_a_pickup_that_gets_no_answer_says_the_job_is_not_lost(rsps):
    rsps.add(responses.GET, SNAPSHOT, body=requests.exceptions.ReadTimeout("slow"))
    rsps.add(responses.GET, SNAPSHOT, body="Bad Gateway", status=502)
    tool = BrightDataRunScraper()

    assert tool.invoke({"job_id": JOB}) == (
        "Bright Data sent no reply about job sd_example in 60 seconds. The job is not lost: "
        "call again with the same job_id."
    )
    assert tool.invoke({"job_id": JOB}) == (
        "Could not get the records of job sd_example (Bright Data replied: HTTP 502: Bad Gateway)."
    )


# Requests that Bright Data refuses. Nothing runs, and the message names what to change.


def test_a_missing_input_is_named(rsps):
    serve(rsps, SAID["missing required input"])

    result = BrightDataRunScraper().invoke(
        {"scraper": f"{WALMART}/discover_by_keyword", "params": {"keyword": "coca cola 12 pack"}}
    )

    assert result == (
        "discover_by_keyword needs: domain. Nothing was run. brightdata_search_scrapers lists "
        "the params of gd_l95fol7l1ru6rlo116/discover_by_keyword."
    )


def test_an_input_the_scraper_does_not_take_is_named(rsps):
    serve(rsps, SAID["unknown input name"])

    result = BrightDataRunScraper().invoke(
        {"scraper": LINKEDIN, "params": dict(COMPANY, bogus_field="x")}
    )

    assert result == (
        "collect_by_url refused the params (bogus_field: This input should not contain a "
        "bogus_field field). Nothing was run. brightdata_search_scrapers lists the params of "
        "gd_l1vikfnt1wgvvqz95w/collect_by_url."
    )


def test_an_unknown_dataset_id_points_to_the_search_tool(rsps):
    serve(rsps, OLDER_ERRORS["unknown dataset"])

    result = BrightDataRunScraper().invoke({"scraper": "gd_doesnotexist000", "params": COMPANY})

    assert result == (
        'Bright Data has no scraper with the id "gd_doesnotexist000" (Bright Data replied: '
        "HTTP 404: dataset does not exist). Use brightdata_search_scrapers first and copy the "
        '"scraper" of an option. Nothing was run.'
    )


def test_an_unknown_method_lists_the_methods_the_scraper_has(rsps):
    serve(rsps, SAID["unknown discover method"])

    result = BrightDataRunScraper().invoke(
        {"scraper": f"{AMAZON}/discover_by_nonsense", "params": CABLE}
    )

    assert result == (
        'The scraper "gd_l7q7dkf244hwjntr0" has no method "discover_by_nonsense" (Bright Data '
        "replied: HTTP 400: Incorrect discovery collector id Available types: best_sellers_url, "
        "category_url, keyword, upc). Its discover methods are: discover_by_best_sellers_url, "
        "discover_by_category_url, discover_by_keyword, discover_by_upc. Use "
        "brightdata_search_scrapers to see its options. Nothing was run."
    )


def test_an_unknown_field_name_is_reported_plainly(rsps):
    serve(rsps, SAID["unknown field name"])

    result = BrightDataRunScraper().invoke(
        {"scraper": LINKEDIN, "params": COMPANY, "fields": ["name", "no_such_field_zz"]}
    )

    assert result == (
        "fields names a field that gd_l1vikfnt1wgvvqz95w/collect_by_url does not return "
        '(Bright Data replied: HTTP 500: Invalid custom output fields: "no_such_field_zz" '
        "doesn't exist in output schema). Bright Data does not list the valid names: leave "
        "fields out to get every field. Nothing was run."
    )


def test_a_wrong_key_carries_bright_datas_reply_and_nothing_else(rsps):
    serve(rsps, OLDER_ERRORS["wrong key"])

    result = BrightDataRunScraper().invoke({"scraper": LINKEDIN, "params": COMPANY})

    assert result == (
        "Could not run gd_l1vikfnt1wgvvqz95w/collect_by_url (Bright Data replied: HTTP 401: "
        "Invalid credentials)."
    )


def test_a_refusal_reaches_a_tool_call_as_an_error_message(rsps):
    serve(rsps, SAID["missing required input"])
    call = {
        "name": "brightdata_run_scraper",
        "args": {"scraper": f"{WALMART}/discover_by_keyword", "params": {"keyword": "cola"}},
        "id": "1",
        "type": "tool_call",
    }

    message = BrightDataRunScraper().invoke(call)

    assert message.status == "error"
    assert "discover_by_keyword needs: domain." in message.content


def test_developers_can_catch_the_error(rsps):
    serve(rsps, OLDER_ERRORS["wrong key"])

    with pytest.raises(ToolException, match="HTTP 401"):
        BrightDataRunScraper(handle_tool_error=False).invoke(
            {"scraper": LINKEDIN, "params": COMPANY}
        )


# Rows that failed. They go to "errors", never to "records".


def test_a_dead_page_is_failed_with_its_code(rsps):
    serve(rsps, SAID["dead page"])

    reply = run(scraper=AMAZON, params=DEAD)

    assert list(reply) == ["scraper", "status", "note", "count", "records", "errors"]
    assert reply["status"] == "failed"
    assert reply["note"] == "No record was returned. See errors."
    assert reply["count"] == 0 and reply["records"] == []
    assert reply["errors"] == [
        {
            "input": {"url": DEAD["url"], "asin": "", "zipcode": "", "language": ""},
            "code": "dead_page",
            "message": "The navigation resulted in a dead page (404 status code)",
        }
    ]


def test_a_partial_failure_returns_the_records_and_lists_the_failure(rsps):
    # Recorded with two inputs, to get both kinds of row in one reply. With fields, Bright
    # Data leaves "input" out of the failed row, so the params that were sent stand in.
    serve(rsps, SAID["one good and one dead with fields"])

    reply = run(scraper=LINKEDIN, params=COMPANY, fields=["name", "followers"])

    assert reply["status"] == "done"
    assert reply["note"] == "1 of 2 rows failed. See errors."
    assert reply["count"] == 1
    assert reply["records"] == [{"name": "Bright Data", "followers": 53032}]
    assert reply["errors"] == [
        {"input": COMPANY, "code": "dead_page", "message": "HTTP 404 - dead page"}
    ]


def test_a_failed_row_at_pickup_has_no_made_up_input(rsps):
    serve(rsps, SAID["one good and one dead with fields"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB)

    assert reply["errors"] == [{"code": "dead_page", "message": "HTTP 404 - dead page"}]


def test_an_empty_reply_is_done_with_no_records(rsps):
    # Written by hand: a search that finds nothing.
    rsps.add(responses.POST, SCRAPE, body="[]", status=200, content_type="application/json")

    reply = run(scraper=KEYWORD, params=CABLE)

    assert reply["status"] == "done"
    assert reply["note"] == "The scraper returned no records."
    assert reply["count"] == 0 and reply["records"] == []


def test_a_reply_that_is_not_json_is_an_error(rsps):
    rsps.add(responses.POST, SCRAPE, body="<html>oops</html>", status=200)

    result = BrightDataRunScraper().invoke({"scraper": LINKEDIN, "params": COMPANY})

    assert result == (
        "Could not read the records of gd_l1vikfnt1wgvvqz95w/collect_by_url: the reply is not "
        "a JSON list (Bright Data replied: HTTP 200: <html>oops</html>)."
    )


# What is refused before any request.


@pytest.mark.parametrize("limit", [1001, 5000])
def test_a_limit_over_max_limit_is_refused_before_any_request(rsps, limit):
    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE, "limit": limit})

    assert result == f"limit can be 1000 at most. Got {limit}. Nothing was run."
    assert len(rsps.calls) == 0


def test_max_limit_is_the_developers_setting(rsps):
    serve(rsps, SAID["discover with fields"])
    tool = BrightDataRunScraper(max_limit=3)

    assert tool.invoke({"scraper": KEYWORD, "params": CABLE, "limit": 4}) == (
        "limit can be 3 at most. Got 4. Nothing was run."
    )
    # The default limit of 10 is over this tool's max_limit, so 3 is used.
    assert run(tool, scraper=KEYWORD, params=CABLE)["count"] == 3
    assert query(rsps.calls[0])["limit_per_input"] == "3"


@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_under_1_is_refused(rsps, limit):
    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE, "limit": limit})

    assert result == f"limit must be a number from 1 to 1000. Got {limit}. Nothing was run."
    assert len(rsps.calls) == 0


@pytest.mark.parametrize("params", [None, {}])
def test_empty_params_are_refused_before_any_request(rsps, params):
    # A method with no required input accepts an empty input, and bills for it.
    args = {"scraper": f"{AMAZON}/discover_by_upc"}
    if params is not None:
        args["params"] = params

    result = BrightDataRunScraper().invoke(args)

    assert result.startswith(
        "params is empty. Give the values gd_l7q7dkf244hwjntr0/discover_by_upc needs"
    )
    assert result.endswith("Nothing was run.")
    assert len(rsps.calls) == 0


def test_a_call_with_nothing_to_do_is_refused(rsps):
    result = BrightDataRunScraper().invoke({})

    assert result.startswith("Give scraper and params to run a scraper")
    assert len(rsps.calls) == 0


@pytest.mark.parametrize(
    "scraper",
    [
        "amazon products",
        "gd_x/../../zone",
        f"{AMAZON}/keyword",
        f"{AMAZON}/discover_by_",
        f"{AMAZON}/collect_by_url/extra",
        f"{AMAZON}?dataset_id=gd_other",
        "/collect_by_url",
    ],
)
def test_a_scraper_that_is_not_a_handle_is_refused_before_any_request(rsps, scraper):
    result = BrightDataRunScraper().invoke({"scraper": scraper, "params": COMPANY})

    assert result.startswith('scraper must look like "gd_l7q7dkf244hwjntr0/discover_by_keyword"')
    assert "Use brightdata_search_scrapers first" in result
    assert len(rsps.calls) == 0


@pytest.mark.parametrize("fields", [["title|asin"], [""], ["title", "  "]])
def test_field_names_that_cannot_be_sent_are_refused(rsps, fields):
    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE, "fields": fields})

    assert result.startswith("fields must be a list of field names.")
    assert len(rsps.calls) == 0


# Every option the search tool returns is one this tool takes.


def test_every_option_of_the_search_tool_is_accepted():
    scrapers = json.loads(CATALOGUE.read_text("utf-8"))["scrapers"]
    seen = 0

    for scraper in scrapers:
        described = {name: {"input_schema": []} for name in scraper["collection_methods"]}
        for option in _hit(scraper, described)["options"]:
            dataset_id, method = _parse_scraper(option["scraper"])
            assert option["scraper"] == f"{dataset_id}/{method}"
            assert dataset_id == scraper["dataset_id"] and method in scraper["collection_methods"]
            seen += 1

    assert len(scrapers) == 1304 and seen == 1912


def test_a_search_result_can_be_passed_on_as_it_is(rsps):
    entry = {
        "dataset_id": WALMART,
        "name": "Walmart products",
        "domain": "walmart.com",
        "collection_methods": ["collect_by_url", "discover_by_keyword"],
    }
    inputs = [
        {"name": "keyword", "required": True},
        {"name": "domain", "required": True},
        {"name": "all_variations", "required": False},
    ]
    details = {
        "collection_methods": {
            "collect_by_url": {"input_schema": [{"name": "url", "required": True}]},
            "discover_by_keyword": {"input_schema": inputs},
        }
    }
    rsps.add(responses.GET, "https://docs.brightdata.com/scrapers.json", json={"scrapers": [entry]})
    rsps.add(responses.GET, f"https://docs.brightdata.com/scrapers/{WALMART}.json", json=details)
    serve(rsps, SAID["discover with fields"])

    found = json.loads(BrightDataSearchScrapers().invoke({"query": "walmart"}))
    option = found["results"][0]["options"][1]
    values = {"keyword": "coca cola 12 pack", "domain": "walmart.com"}
    reply = run(scraper=option["scraper"], params={name: values[name] for name in option["params"]})

    assert option == {
        "scraper": f"{WALMART}/discover_by_keyword",
        "params": ["keyword", "domain"],
        "optional": ["all_variations"],
    }
    assert reply["scraper"] == {"id": WALMART, "method": "discover_by_keyword"}
    assert json.loads(rsps.calls[-1].request.body) == [values]


# The length of the reply.


def test_a_long_reply_is_cut_at_whole_records(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    whole = json.loads(SAID["job ready"]["body"])
    sizes = [len(json.dumps(record, ensure_ascii=False, separators=(",", ":"))) for record in whole]
    most = sizes[0] + sizes[1] + 1000
    assert sum(sizes) > most

    text = BrightDataRunScraper(max_output_chars=most).invoke({"job_id": JOB})

    assert len(text) <= most
    reply = json.loads(text)
    assert reply["status"] == "done"
    assert reply["count"] == 2
    # The records that stay are whole.
    assert reply["records"] == whole[:2]
    assert reply["note"] == (
        f"Dropped the last 1 of 3 records to keep the reply under {most} characters. "
        "Use fields or a lower limit to get them."
    )


def test_a_reply_under_the_limit_is_not_cut(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB)

    assert reply["count"] == 3 and "note" not in reply


def test_max_output_chars_none_never_cuts(rsps):
    many = json.loads(SAID["job ready"]["body"]) * 40
    rsps.add(responses.GET, SNAPSHOT, json=many, status=200)

    text = BrightDataRunScraper(max_output_chars=None).invoke({"job_id": JOB, "limit": 1000})

    assert len(text) > 500_000
    assert json.loads(text)["count"] == 120


def test_many_records_are_cut_to_the_default_50_000_characters(rsps):
    many = json.loads(SAID["job ready"]["body"]) * 40
    rsps.add(responses.GET, SNAPSHOT, json=many, status=200)

    text = BrightDataRunScraper().invoke({"job_id": JOB, "limit": 100})

    assert 40_000 < len(text) <= 50_000
    reply = json.loads(text)
    assert reply["records"] == many[: reply["count"]]
    assert f"Dropped the last {100 - reply['count']} of 100 records" in reply["note"]
    assert "Returned 100 records, the limit." in reply["note"]


def test_one_record_that_is_too_long_comes_back_with_its_longest_texts_cut(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    whole = json.loads(SAID["job ready"]["body"])[0]

    text = BrightDataRunScraper(max_output_chars=5000).invoke({"job_id": JOB})

    assert 4500 < len(text) <= 5000
    reply = json.loads(text)
    assert reply["count"] == 1
    (record,) = reply["records"]
    # Every field is still there, and short values are untouched.
    assert list(record) == list(whole)
    assert record["asin"] == whole["asin"] and record["final_price"] == whole["final_price"]
    assert record["title"].endswith("...") and whole["title"].startswith(record["title"][:-3])
    assert reply["note"] == (
        "The first record alone is longer than 5000 characters, so its longest text values "
        'were cut (they end with "..."). The other 2 records were dropped. Use fields to get '
        "whole values."
    )


def test_a_record_of_many_short_values_is_never_cut_inside(rsps):
    # About 100 fields: with every text cut to 20 characters it is still over 3,000.
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    whole = json.loads(SAID["job ready"]["body"])[0]

    reply = run(BrightDataRunScraper(max_output_chars=3000), job_id=JOB, limit=1)

    assert list(reply["records"][0]) == list(whole)
    assert reply["note"] == (
        "Returned 1 records, the limit. The job holds 3: call again with this job_id and a "
        "higher limit to get more. The first record alone is longer than 3000 characters, so "
        'its longest text values were cut (they end with "..."). It is still longer than '
        "that. Use fields to get whole values."
    )


def test_a_reply_with_no_records_is_never_cut(rsps):
    # The job id of a paid job, and the reason of a failure, matter more than the length.
    serve(rsps, SAID["discover still running"])
    serve(rsps, SAID["dead page"])
    tool = BrightDataRunScraper(max_output_chars=100)

    running = run(tool, scraper=KEYWORD, params=CABLE)
    failed = run(tool, scraper=AMAZON, params=DEAD)

    assert running["status"] == "running" and running["job_id"] == JOB
    assert failed["status"] == "failed" and failed["errors"][0]["code"] == "dead_page"


# The paid request is sent once, whatever happens.


@pytest.mark.parametrize(
    "failure",
    [
        {"body": requests.exceptions.ReadTimeout("no reply")},
        {"body": requests.exceptions.ConnectionError("reset")},
        {"body": "Bad Gateway", "status": 502},
        {"body": "Internal Server Error", "status": 500},
        {"body": "Too Many Requests", "status": 429},
    ],
)
def test_the_request_that_starts_a_run_is_never_sent_twice(rsps, failure):
    for _ in range(3):
        rsps.add(responses.POST, SCRAPE, **failure)

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})

    assert len(posts(rsps)) == 1 and len(rsps.calls) == 1
    assert isinstance(result, str) and not result.startswith("{")


def test_a_run_that_gets_no_reply_warns_that_it_may_be_billed(rsps):
    rsps.add(responses.POST, SCRAPE, body=requests.exceptions.ReadTimeout("no reply"))

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})

    assert result == (
        "Bright Data sent no reply to gd_l7q7dkf244hwjntr0/discover_by_keyword in 90 seconds. "
        "The job may have started and may be billed, and its job_id is not known. The request "
        "was not sent again. Sending it again can bill a second time."
    )


def test_a_success_is_one_request(rsps):
    serve(rsps, SAID["collect done"])

    run(scraper=LINKEDIN, params=COMPANY)

    assert len(rsps.calls) == 1


def test_the_first_request_waits_longer_than_bright_datas_own_minute(rsps):
    serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["snapshot running"], responses.GET, SNAPSHOT)

    tool = BrightDataRunScraper(wait_seconds=0)
    run(tool, scraper=KEYWORD, params=CABLE)
    run(tool, job_id=JOB)

    assert [call.request.req_kwargs.get("timeout") for call in rsps.calls] == [90, 60]
    # The recorded 202 came after 25.6 seconds, and an earlier one after 61.
    assert SAID["discover still running"]["seconds"] < 90


# The key.

SECRET = "another-fake-key"
REFUSALS = [
    "missing required input",
    "unknown input name",
    "unknown field name",
    "unknown discover method",
]


@pytest.mark.parametrize("name", [name for name in SAID if name != "_note"])
def test_the_key_is_in_no_reply(rsps, name):
    method = responses.GET if name in ("job ready", "unknown job") else responses.POST
    serve(rsps, SAID[name], method, SNAPSHOT if method == responses.GET else SCRAPE)
    tool = BrightDataRunScraper(bright_data_api_key=SECRET)
    args = {"job_id": JOB} if method == responses.GET else {"scraper": KEYWORD, "params": CABLE}

    result = tool.invoke(args)

    assert rsps.calls[0].request.headers["Authorization"] == f"Bearer {SECRET}"
    assert SECRET not in result
    assert SECRET not in rsps.calls[0].request.url
    assert SECRET not in repr(tool) and SECRET not in str(tool.api_wrapper)


@pytest.mark.parametrize(
    "failure",
    [
        requests.exceptions.ReadTimeout,
        requests.exceptions.ConnectionError,
        requests.exceptions.SSLError,
    ],
)
def test_the_key_is_in_no_error_when_the_request_breaks(rsps, failure):
    # A broken request can carry the request, headers and all, in its text.
    rsps.add(responses.POST, SCRAPE, body=failure(f"Bearer {SECRET}"))
    rsps.add(responses.GET, SNAPSHOT, body=failure(f"Bearer {SECRET}"))
    tool = BrightDataRunScraper(bright_data_api_key=SECRET, handle_tool_error=False)

    for args in ({"scraper": KEYWORD, "params": CABLE}, {"job_id": JOB}):
        with pytest.raises(ToolException) as error:
            tool.invoke(args)
        assert SECRET not in str(error.value)
        assert SECRET not in repr(error.value.__cause__)


def test_every_request_goes_to_bright_datas_api_only(rsps):
    serve(rsps, SAID["discover still running"])
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    run(scraper=KEYWORD, params=CABLE)
    run(job_id=JOB)

    # The start, the looks at the job while the tool waits for it, and the download.
    assert len(rsps.calls) > 2
    assert {urlsplit(call.request.url).netloc for call in rsps.calls} == {"api.brightdata.com"}


def test_the_key_comes_from_the_environment_or_the_constructor(fake_api_key):
    assert BrightDataRunScraper().api_wrapper.bright_data_api_key.get_secret_value() == fake_api_key
    given = BrightDataRunScraper(bright_data_api_key=SECRET)
    assert given.api_wrapper.bright_data_api_key.get_secret_value() == SECRET


# What the model sees.


def test_the_model_sees_five_optional_inputs():
    fields = BrightDataRunScraper().get_input_schema().model_fields

    assert list(fields) == ["scraper", "params", "limit", "fields", "job_id"]
    assert not [name for name, field in fields.items() if field.is_required()]


def test_creating_the_tool_sends_no_request(rsps):
    tool = BrightDataRunScraper()

    assert tool.name == "brightdata_run_scraper"
    assert (tool.default_limit, tool.max_limit, tool.max_output_chars) == (10, 1000, 50_000)
    assert tool.wait_seconds == 120
    assert len(rsps.calls) == 0


# Waiting for a slow job. The clock is a fake one, so no test really waits.

STILL_RUNNING = (
    'The job is still running (Bright Data says "running") after this tool waited 120 '
    'seconds for it. Call this tool again with job_id "sd_example": that call waits for the '
    "job again."
)


def urls(rsps):
    return [
        (call.request.method, urlsplit(call.request.url).path.split("/")[-2]) for call in rsps.calls
    ]


def test_a_slow_job_is_waited_for_and_its_records_come_back_in_the_same_call(rsps, clock):
    serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["progress starting"], responses.GET, PROGRESS)
    serve(rsps, OLDER_JOBS["progress running"], responses.GET, PROGRESS)
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(scraper=KEYWORD, params=CABLE, limit=3)

    assert list(reply) == ["scraper", "status", "job_id", "note", "count", "records"]
    assert reply["status"] == "done" and reply["job_id"] == JOB and reply["count"] == 3
    assert reply["scraper"] == {"id": AMAZON, "method": "discover_by_keyword"}
    assert urls(rsps) == [
        ("POST", "v3"),
        ("GET", "progress"),
        ("GET", "progress"),
        ("GET", "progress"),
        ("GET", "snapshot"),
    ]
    assert clock.slept == [5, 5, 5]
    # The free requests carry no input: only the download names its format.
    assert [query(call) for call in rsps.calls[1:]] == [{}, {}, {}, {"format": "json"}]


def test_a_job_that_outlasts_the_wait_is_running_and_the_note_says_what_to_do(rsps, clock):
    serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["progress running"], responses.GET, PROGRESS)

    reply = run(scraper=KEYWORD, params=CABLE, limit=3)

    assert list(reply) == ["scraper", "status", "job_id", "note", "count", "records"]
    assert reply["status"] == "running" and reply["job_id"] == JOB
    assert reply["count"] == 0 and reply["records"] == []
    assert reply["note"] == (
        STILL_RUNNING + " Repeat limit and fields in that call if you set them."
    )
    assert len(posts(rsps)) == 1 and len(rsps.calls) == 1 + 24
    assert sum(clock.slept) == 120 and clock.now - 1000.0 == 120


def test_a_pickup_waits_too(rsps, clock):
    serve(rsps, OLDER_JOBS["snapshot running"], responses.GET, SNAPSHOT)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    serve(rsps, OLDER_JOBS["progress running"], responses.GET, PROGRESS)
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)

    reply = run(job_id=JOB, limit=3)

    assert reply["status"] == "done" and reply["count"] == 3
    assert urls(rsps) == [
        ("GET", "snapshot"),
        ("GET", "progress"),
        ("GET", "progress"),
        ("GET", "snapshot"),
    ]
    assert clock.slept == [5, 5]
    assert len(posts(rsps)) == 0


def test_a_pickup_that_outlasts_the_wait_is_running(rsps, clock):
    serve(rsps, OLDER_JOBS["snapshot running"], responses.GET, SNAPSHOT)
    serve(rsps, OLDER_JOBS["progress running"], responses.GET, PROGRESS)

    reply = run(job_id=JOB)

    assert reply == {
        "status": "running",
        "job_id": JOB,
        "note": STILL_RUNNING,
        "count": 0,
        "records": [],
    }
    assert sum(clock.slept) == 120


def test_wait_seconds_is_the_developers_setting(rsps, clock):
    serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["progress running"], responses.GET, PROGRESS)

    reply = run(BrightDataRunScraper(wait_seconds=12), scraper=KEYWORD, params=CABLE)

    assert reply["status"] == "running"
    assert "after this tool waited 12 seconds" in reply["note"]
    assert clock.slept == [5, 5, 2]
    with pytest.raises(ValueError):
        BrightDataRunScraper(wait_seconds=-1)


def test_a_job_that_is_ready_but_not_built_yet_is_asked_for_again(rsps, clock):
    serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)
    serve(rsps, OLDER_JOBS["snapshot running"], responses.GET, SNAPSHOT)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(scraper=KEYWORD, params=CABLE, limit=3)

    assert reply["status"] == "done" and reply["count"] == 3
    assert clock.slept == [5, 5]


def test_a_job_that_fails_while_waited_for_is_failed(rsps, clock):
    # Written by hand, in the shape of the recorded progress replies.
    serve(rsps, SAID["discover still running"])
    rsps.add(responses.GET, PROGRESS, json={"status": "failed", "snapshot_id": JOB}, status=200)
    rsps.add(responses.GET, SNAPSHOT, json={"status": "failed"}, status=202)

    reply = run(scraper=KEYWORD, params=CABLE)

    assert reply["status"] == "failed" and reply["job_id"] == JOB
    assert reply["note"].startswith("The job ended without records")
    assert clock.slept == [5]


@pytest.mark.parametrize(
    "trouble",
    [
        {"body": requests.exceptions.ReadTimeout("slow")},
        {"body": requests.exceptions.ConnectionError("reset")},
        {"body": "Bad Gateway", "status": 502},
    ],
)
def test_trouble_while_waiting_never_loses_the_job_id_of_a_paid_job(rsps, clock, trouble):
    serve(rsps, SAID["discover still running"])
    rsps.add(responses.GET, PROGRESS, **trouble)
    rsps.add(responses.GET, SNAPSHOT, **trouble)

    reply = run(scraper=KEYWORD, params=CABLE)

    assert reply["status"] == "running" and reply["job_id"] == JOB
    assert 'Call this tool again with job_id "sd_example"' in reply["note"]
    assert len(posts(rsps)) == 1
    assert sum(clock.slept) == 120


def test_one_look_that_fails_does_not_end_the_wait(rsps, clock):
    serve(rsps, SAID["discover still running"])
    rsps.add(responses.GET, PROGRESS, body=requests.exceptions.ConnectionError("reset"))
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(scraper=KEYWORD, params=CABLE, limit=3)

    assert reply["status"] == "done" and reply["count"] == 3
    assert clock.slept == [5, 5]


def test_the_request_that_starts_a_job_is_sent_once_however_long_the_wait(rsps, clock):
    for _ in range(3):
        serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["progress running"], responses.GET, PROGRESS)
    serve(rsps, OLDER_JOBS["snapshot running"], responses.GET, SNAPSHOT)
    tool = BrightDataRunScraper()

    started = run(tool, scraper=KEYWORD, params=CABLE)
    run(tool, job_id=started["job_id"])

    assert len(posts(rsps)) == 1
    assert {call.request.method for call in rsps.calls[1:]} == {"GET"}


def test_no_request_of_the_wait_is_given_more_than_a_minute(rsps, clock):
    serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["progress running"], responses.GET, PROGRESS)

    run(scraper=KEYWORD, params=CABLE)

    timeouts = [call.request.req_kwargs.get("timeout") for call in rsps.calls]
    assert timeouts[0] == 90
    assert all(10 <= timeout <= 60 for timeout in timeouts[1:])
    # Near the end of the wait a request gets the time that is left, 10 seconds at least.
    assert timeouts[-1] == 10


def test_the_description_tells_the_model_that_the_tool_waits():
    description = BrightDataRunScraper().description

    assert "The tool waits for a slow job to finish." in description
    assert "30 seconds" not in description
