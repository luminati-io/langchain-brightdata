"""BrightDataRunScraper runs a ready-made scraper and returns its records as JSON.

The replies come from tests/fixtures/run_scraper/replies.json, captured live on
2026-12-02. Three more are taken from the older recordings of the same API: the 202 of a
job download that is not ready (fetch-snapshot.json), and the replies to an unknown
dataset id and to a wrong key (fetch-errors.json). The few replies written by hand say so.
"""

import datetime
import json
import traceback
from importlib.metadata import version
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
import responses
from langchain_core.tools import ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool

from langchain_brightdata import (
    BrightDataRunScraper,
    BrightDataSearchScrapers,
    brightdata_search_scrapers,
)
from langchain_brightdata import brightdata_run_scraper as run_module
from langchain_brightdata.brightdata_run_scraper import _parse_scraper
from langchain_brightdata.brightdata_search_scrapers import _hit

FIXTURES = Path(__file__).parents[1] / "fixtures"
SAID = json.loads((FIXTURES / "run_scraper" / "replies.json").read_text("utf-8"))
OLDER_JOBS = json.loads((FIXTURES / "fetch-snapshot.json").read_text("utf-8"))
OLDER_ERRORS = json.loads((FIXTURES / "fetch-errors.json").read_text("utf-8"))
# Bright Data's public short list of scrapers (scrapers.json) of 2026-12-02, 1,304 scrapers.
CATALOGUE = FIXTURES / "search_scrapers" / "catalogue_snapshot.json"
# Entries of the full catalogue as Bright Data published it on 2026-12-02, by dataset id.
CATALOGUE_ENTRY = {
    item["id"]: item
    for item in json.loads((FIXTURES / "search_scrapers" / "scrapers-full.json").read_text("utf-8"))
}
FULL_CATALOGUE = "https://docs.brightdata.com/scrapers-full.json"
SHORT_LIST = "https://docs.brightdata.com/scrapers.json"

SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
JOB = "sd_example"
SNAPSHOT = f"https://api.brightdata.com/datasets/v3/snapshot/{JOB}"
PROGRESS = f"https://api.brightdata.com/datasets/v3/progress/{JOB}"
LINKEDIN = "gd_l1vikfnt1wgvvqz95w"
AMAZON = "gd_l7q7dkf244hwjntr0"
WALMART = "gd_l95fol7l1ru6rlo116"
COMPANY = {"url": "https://www.linkedin.com/company/bright-data"}
CABLE = {"keyword": "usb c cable"}
# The "discovery_input" Bright Data put in each record of that search.
SENT_BACK = {"keyword": "usb c cable", "zipcode": ""}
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
    assert reply["scraper"] == f"{LINKEDIN}/collect_by_url"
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

    # The same form the input takes, so it can be passed back as it is.
    assert reply["scraper"] == f"{LINKEDIN}/collect_by_url"
    assert "type" not in query(rsps.calls[0])


def test_a_discover_sends_its_method_and_the_limit(rsps):
    serve(rsps, SAID["discover with fields"])

    reply = run(scraper=KEYWORD, params=CABLE, limit=3)

    sent = query(rsps.calls[0])
    assert sent["type"] == "discover_new"
    assert sent["discover_by"] == "keyword"
    assert sent["limit_per_input"] == "3"
    assert json.loads(rsps.calls[0].request.body) == [CABLE]
    assert reply["scraper"] == KEYWORD
    assert reply["count"] == 3 and len(reply["records"]) == 3
    assert reply["note"] == (
        "Returned 3 records, the limit. More may exist. A new run that asks for more is "
        "billed again."
    )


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
    assert reply["note"] == (
        "Bright Data returned 3 records, and the reply holds the first 2, the limit. Getting "
        "the others takes a new run, which is billed again."
    )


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


def test_records_have_the_same_shape_at_once_and_at_pickup(rsps):
    # Both recordings carry "discovery_input" in every record: the direct answer of a
    # discover run and the download of a job. One call takes one input, so it is left out.
    assert all("discovery_input" in row for row in json.loads(SAID["job ready"]["body"]))
    assert all(
        "discovery_input" in row for row in json.loads(SAID["discover with fields"]["body"])
    )
    serve(rsps, SAID["discover with fields"])
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    direct = run(scraper=KEYWORD, params=CABLE, limit=3)
    picked_up = run(job_id=JOB, limit=3)

    for reply in (direct, picked_up):
        assert reply["count"] == 3
        assert not [record for record in reply["records"] if "discovery_input" in record]
    assert list(direct["records"][0]) == ["title", "asin", "final_price"]


def test_discovery_input_is_kept_when_fields_names_it(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, limit=3, fields=["asin", "discovery_input"])

    assert reply["records"][0] == {
        "asin": "B088NRLMPV",
        "discovery_input": {"keyword": "usb c cable", "zipcode": ""},
    }


def test_discovery_input_named_in_fields_is_not_asked_of_bright_data(rsps):
    # The catalogue lists no such field, and Bright Data adds it to every record without
    # being asked: the recording was asked for title, asin and final_price only.
    serve(rsps, SAID["discover with fields"])

    reply = run(scraper=KEYWORD, params=CABLE, limit=3, fields=["asin", "discovery_input"])

    assert query(rsps.calls[0])["custom_output_fields"] == "asin"
    assert reply["records"][1] == {"asin": "B088NRLMPV", "discovery_input": SENT_BACK}


def test_discovery_input_alone_in_fields_asks_for_no_fields(rsps):
    serve(rsps, SAID["discover with fields"])

    reply = run(scraper=KEYWORD, params=CABLE, limit=3, fields=["discovery_input"])

    assert "custom_output_fields" not in query(rsps.calls[0])
    assert reply["records"] == [{"discovery_input": SENT_BACK}] * 3


def test_a_value_in_a_list_is_a_value(rsps):
    serve(rsps, SAID["discover with fields"])

    reply = run(scraper=KEYWORD, params={"keyword": ["usb c cable", ""]}, limit=3)

    assert reply["status"] == "done" and len(posts(rsps)) == 1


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

    # This tool started the job, so a pickup names the scraper, as the first answer did.
    assert waiting == {
        "scraper": KEYWORD,
        "status": "running",
        "job_id": JOB,
        "note": (
            'The job is still running (Bright Data says "running"). Call this tool again in '
            'about 30 seconds with job_id "sd_example".'
        ),
        "count": 0,
        "records": [],
    }
    assert list(done) == ["scraper", "status", "job_id", "note", "count", "records"]
    assert done["scraper"] == KEYWORD
    assert done["status"] == "done" and done["job_id"] == JOB
    assert done["count"] == 3
    # The run was started with limit 3 and the job holds 3, as a direct answer would say.
    assert done["note"] == (
        "Returned 3 records, the limit. More may exist. A new run that asks for more is "
        "billed again."
    )
    asins = [record["asin"] for record in done["records"]]
    assert asins == ["B088NRLMPV", "B0DDQ9HSRJ", "B08FYNN55Z"]
    # One paid request, and two free ones that carry only the format.
    assert [call.request.method for call in rsps.calls] == ["POST", "GET", "GET"]
    assert [query(call) for call in rsps.calls[1:]] == [{"format": "json"}] * 2


@pytest.mark.parametrize(
    "extra",
    [{"scraper": KEYWORD}, {"params": CABLE}, {"scraper": KEYWORD, "params": CABLE}],
)
def test_a_job_id_with_a_scraper_or_params_is_refused_before_any_request(rsps, extra):
    # Otherwise the old job's records would come back as the answer to the new params.
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    result = BrightDataRunScraper().invoke(dict(extra, job_id=JOB, limit=3))

    assert result == (
        "job_id picks up a job that was already started, so it comes alone: this call has "
        "scraper or params too. Call again with job_id alone, or leave job_id out to start a "
        "run. Nothing was run."
    )
    assert len(rsps.calls) == 0


def test_empty_values_next_to_a_job_id_are_taken_as_left_out(rsps):
    # Models often send empty values for the inputs they do not use.
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, scraper="", params={"keyword": "  ", "domain": None}, limit=3)

    assert reply["status"] == "done" and reply["count"] == 3
    assert "scraper" not in reply
    assert len(rsps.calls) == 1 and rsps.calls[0].request.method == "GET"


@pytest.mark.parametrize(
    "params", [{"keyword": []}, {"url": {}}, {"keyword": ["", None]}, {"url": {"href": " "}}]
)
def test_empty_lists_and_objects_next_to_a_job_id_are_taken_as_left_out(rsps, params):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, params=params, limit=3)

    assert reply["status"] == "done" and reply["count"] == 3


def test_a_pickup_of_a_job_started_with_another_limit_says_what_it_was_started_with(rsps):
    serve(rsps, SAID["discover still running"])
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    tool = BrightDataRunScraper(wait_seconds=0)

    run(tool, scraper=KEYWORD, params=CABLE, limit=3)
    done = run(tool, job_id=JOB, limit=10)

    assert done["scraper"] == KEYWORD and done["count"] == 3
    assert done["note"] == (
        "Returned 3 records. The run was started with limit 3, so more may exist. A new run "
        "that asks for more is billed again."
    )


def test_a_pickup_of_a_job_started_elsewhere_at_the_limit_may_have_been_capped(rsps):
    # A fresh tool did not start the job: its scraper and the limit it was started with are
    # not known, so the answer has no "scraper", and the note only says what may be.
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, limit=3)

    assert list(reply) == ["status", "job_id", "note", "count", "records"]
    assert reply["note"] == (
        "Returned 3 records, the limit. If the job was started with the same limit, more may "
        "exist: a new run that asks for more is billed again."
    )


def test_a_tool_remembers_the_last_1000_jobs_it_started():
    tool = BrightDataRunScraper()

    for number in range(1001):
        tool._remember(f"sd_{number}", KEYWORD, 3)
    tool._remember("sd_1", KEYWORD, 5)

    assert len(tool._jobs) == 1000
    assert "sd_0" not in tool._jobs
    assert tool._jobs["sd_1000"] == (KEYWORD, 3)
    # Seen again, a job counts as the newest.
    assert list(tool._jobs)[-1] == "sd_1" and tool._jobs["sd_1"] == (KEYWORD, 5)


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
        'Returned 2 of the 3 records this job holds. Call again with job_id "sd_example" and '
        "limit 3 to get them all: asking for the records of a job again is free."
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


def test_a_400_while_waiting_for_a_job_whose_progress_ended_is_failed(rsps, clock):
    # The recorded progress reply with its status turned to "failed", and the one recorded
    # 400 of the download endpoint, whose text says nothing about the job. The progress
    # decides: the job ended, so it is not reported as running after the wait.
    recorded = OLDER_JOBS["progress running"]
    progress = dict(json.loads(recorded["body"]), status="failed")
    serve(rsps, SAID["discover still running"])
    serve(rsps, dict(recorded, body=json.dumps(progress)), responses.GET, PROGRESS)
    serve(rsps, SAID["fields on a job download"], responses.GET, SNAPSHOT)

    reply = run(scraper=KEYWORD, params=CABLE)

    assert reply["status"] == "failed" and reply["job_id"] == JOB
    assert reply["note"].endswith('Its progress says "failed".')
    assert clock.slept == [5]


@pytest.mark.parametrize("wait_seconds", [0, 120])
def test_a_400_at_pickup_that_is_not_about_the_job_is_not_the_job_failing(rsps, wait_seconds):
    # The one 400 recorded from this endpoint. It refuses the request, not the job, and the
    # job's progress says it is ready, so asking again the same way cannot help.
    serve(rsps, SAID["fields on a job download"], responses.GET, SNAPSHOT)
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)

    result = BrightDataRunScraper(wait_seconds=wait_seconds).invoke({"job_id": JOB})

    assert result == (
        "Could not get the records of job sd_example (Bright Data replied: HTTP 400: "
        '{"validation_errors":["\\"custom_output_fields\\" is not allowed"]}).'
    )
    assert not result.startswith("{")
    # The download, then one look at the progress before the 400 is reported.
    assert urls(rsps) == [("GET", "snapshot"), ("GET", "progress")]


@pytest.mark.parametrize("wait_seconds", [0, 120])
def test_a_400_at_pickup_for_a_job_whose_progress_ended_is_failed(rsps, clock, wait_seconds):
    # As in the wait: the recorded progress reply with its status turned to "failed", and
    # the one recorded 400 of the download endpoint.
    recorded = OLDER_JOBS["progress running"]
    progress = dict(json.loads(recorded["body"]), status="failed")
    serve(rsps, SAID["fields on a job download"], responses.GET, SNAPSHOT)
    serve(rsps, dict(recorded, body=json.dumps(progress)), responses.GET, PROGRESS)

    reply = run(BrightDataRunScraper(wait_seconds=wait_seconds), job_id=JOB)

    assert reply["status"] == "failed" and reply["job_id"] == JOB
    assert reply["note"].endswith('Its progress says "failed".')
    assert clock.slept == []


def test_a_400_at_pickup_for_a_job_still_running_is_running(rsps):
    serve(rsps, SAID["fields on a job download"], responses.GET, SNAPSHOT)
    serve(rsps, OLDER_JOBS["progress running"], responses.GET, PROGRESS)

    reply = run(BrightDataRunScraper(wait_seconds=0), job_id=JOB)

    assert reply["status"] == "running" and reply["job_id"] == JOB
    assert reply["note"].startswith('The job is still running (Bright Data says "running").')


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
    # A tool that does not wait reports the failure at once.
    rsps.add(responses.GET, SNAPSHOT, body=requests.exceptions.ReadTimeout("slow"))
    rsps.add(responses.GET, SNAPSHOT, body=requests.exceptions.ConnectionError("reset"))
    tool = BrightDataRunScraper(wait_seconds=0)

    assert tool.invoke({"job_id": JOB}) == (
        "Bright Data sent no reply about job sd_example in 60 seconds. The job is not lost: "
        "asking again with the same job_id is free."
    )
    assert tool.invoke({"job_id": JOB}) == (
        "Could not reach Bright Data to ask about job sd_example (ConnectionError). The job is "
        "not lost: asking again with the same job_id is free."
    )


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
def test_a_pickup_that_gets_a_server_error_says_the_job_is_not_lost(rsps, status):
    # The recorded HTTP 500 of this API stands in: no 429, 502, 503 or 504 to a pickup is
    # recorded, so its status is changed here. The body is Bright Data's own text.
    recorded = SAID["unknown field name"]
    serve(rsps, dict(recorded, status=status), responses.GET, SNAPSHOT)

    result = BrightDataRunScraper(wait_seconds=0).invoke({"job_id": JOB})

    assert result == (
        f"Could not get the records of job sd_example (Bright Data replied: HTTP {status}: "
        "Invalid custom output fields: \"no_such_field_zz\" doesn't exist in output schema). "
        "The job is not lost: asking again with the same job_id is free."
    )
    assert len(rsps.calls) == 1 and rsps.calls[0].request.method == "GET"


@pytest.mark.parametrize(
    "trouble",
    [
        {"body": requests.exceptions.ReadTimeout("slow")},
        {"body": requests.exceptions.ConnectionError("reset")},
        # The recorded HTTP 500 of this API, with its status changed where it is not 500.
        dict(SAID["unknown field name"], status=429),
        dict(SAID["unknown field name"], status=500),
        dict(SAID["unknown field name"], status=503),
    ],
)
def test_a_pickup_whose_first_ask_fails_for_a_moment_waits_for_the_job(rsps, clock, trouble):
    if "sent" in trouble:
        serve(rsps, trouble, responses.GET, SNAPSHOT)
    else:
        rsps.add(responses.GET, SNAPSHOT, **trouble)
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, limit=5)

    assert reply["status"] == "done" and reply["count"] == 3
    assert urls(rsps) == [("GET", "snapshot"), ("GET", "progress"), ("GET", "snapshot")]
    assert clock.slept == [5]


def test_a_pickup_told_not_ready_is_running(rsps, clock):
    # Bright Data's docs give 409 "Snapshot is not ready for download"; none is recorded.
    # The recorded not-ready reply of this endpoint stands in, with its status changed.
    serve(rsps, dict(OLDER_JOBS["snapshot running"], status=409), responses.GET, SNAPSHOT)

    reply = run(BrightDataRunScraper(wait_seconds=0), job_id=JOB)

    assert reply["status"] == "running" and reply["job_id"] == JOB
    assert reply["note"] == (
        'The job is still running. Call this tool again in about 30 seconds with job_id '
        '"sd_example".'
    )


def test_a_job_that_answers_not_ready_while_waited_for_is_waited_for(rsps, clock):
    # As above: the recorded not-ready reply with the status 409 of the docs.
    serve(rsps, dict(OLDER_JOBS["snapshot running"], status=409), responses.GET, SNAPSHOT)
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    reply = run(job_id=JOB, limit=3)

    assert reply["status"] == "done" and reply["count"] == 3
    assert clock.slept == [5]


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


def test_an_unknown_field_name_points_to_the_names_the_search_shows(rsps):
    # No search ran in this process, so the field names are not in memory.
    serve(rsps, SAID["unknown field name"])

    result = BrightDataRunScraper().invoke(
        {"scraper": LINKEDIN, "params": COMPANY, "fields": ["name", "no_such_field_zz"]}
    )

    assert result == (
        "fields names a field that gd_l1vikfnt1wgvvqz95w/collect_by_url does not return "
        '(Bright Data replied: HTTP 500: Invalid custom output fields: "no_such_field_zz" '
        'doesn\'t exist in output schema). Take the names for fields from "returns" of this '
        "scraper in the brightdata_search_scrapers result. Nothing was run."
    )
    assert "leave fields out" not in result
    # A refusal of the fields: nothing ran, so there is no word of a bill.
    assert "billed" not in result
    assert len(rsps.calls) == 1


def test_an_unknown_field_name_lists_the_fields_the_scraper_returns(rsps):
    # The LinkedIn company entry of the full catalogue, as Bright Data published it on
    # 2026-12-02. A search loads it; the run tool then names the fields from memory.
    rsps.add(responses.GET, FULL_CATALOGUE, json=[CATALOGUE_ENTRY[LINKEDIN]])
    BrightDataSearchScrapers().invoke({"query": "linkedin company"})
    serve(rsps, SAID["unknown field name"])

    result = BrightDataRunScraper().invoke(
        {"scraper": LINKEDIN, "params": COMPANY, "fields": ["name", "no_such_field_zz"]}
    )

    outputs = CATALOGUE_ENTRY[LINKEDIN]["scrapers"]["collect_by_url"]["output_fields"]
    expected = [field["name"] for field in outputs]
    assert result.endswith(
        f"The fields it returns are: {', '.join(expected)}. Not among them: no_such_field_zz. "
        "Nothing was run."
    )
    assert "name, " in result and "followers" in result
    # The run tool sent no request for the catalogue: only the search did.
    assert [call.request.method for call in rsps.calls] == ["GET", "POST"]


def test_a_refused_field_that_returns_lists_is_not_called_valid(rsps):
    # "returns" of Amazon products shows the 107 fields of collect_by_url: its
    # discover_by_keyword lists 8. So Bright Data can refuse, for that method, a name that
    # "returns" lists. No such reply is recorded: the recorded refusal of an unknown field
    # stands in, with the name it quotes changed to final_price_high.
    rsps.add(responses.GET, FULL_CATALOGUE, json=[CATALOGUE_ENTRY[AMAZON]])
    BrightDataSearchScrapers().invoke({"query": "amazon products"})
    recorded = SAID["unknown field name"]
    body = recorded["body"].replace("no_such_field_zz", "final_price_high")
    serve(rsps, dict(recorded, body=body))

    result = BrightDataRunScraper().invoke(
        {"scraper": KEYWORD, "params": CABLE, "fields": ["title", "final_price_high"]}
    )

    assert result == (
        "fields names a field that gd_l7q7dkf244hwjntr0/discover_by_keyword does not return "
        '(Bright Data replied: HTTP 500: Invalid custom output fields: "final_price_high" '
        "doesn't exist in output schema). Each name in fields is in \"returns\" of this "
        "scraper, but its methods can return different fields, so they may not all apply to "
        "discover_by_keyword. Call again without final_price_high in fields. Nothing was run."
    )
    assert "The fields it returns are" not in result


def test_the_fields_a_search_loaded_are_not_used_after_24_hours(rsps, monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(brightdata_search_scrapers, "_now", lambda: clock["now"])
    rsps.add(responses.GET, FULL_CATALOGUE, json=[CATALOGUE_ENTRY[LINKEDIN]])
    BrightDataSearchScrapers().invoke({"query": "linkedin company"})
    serve(rsps, SAID["unknown field name"])
    serve(rsps, SAID["unknown field name"])
    args = {"scraper": LINKEDIN, "params": COMPANY, "fields": ["name", "no_such_field_zz"]}

    clock["now"] = 24 * 60 * 60 - 1
    fresh = BrightDataRunScraper().invoke(args)
    clock["now"] += 1
    old = BrightDataRunScraper().invoke(args)

    assert "The fields it returns are: " in fresh
    assert old.endswith(
        'Take the names for fields from "returns" of this scraper in the '
        "brightdata_search_scrapers result. Nothing was run."
    )


def test_a_search_that_falls_back_to_the_short_list_drops_the_loaded_fields(rsps):
    # The full catalogue loads for one search tool and fails for the next one, which uses
    # the short list: the fields the run tool can name are those of the last search, none.
    rsps.add(responses.GET, FULL_CATALOGUE, json=[CATALOGUE_ENTRY[LINKEDIN]])
    BrightDataSearchScrapers().invoke({"query": "linkedin company"})
    assert brightdata_search_scrapers._loaded_fields(LINKEDIN, "collect_by_url")
    rsps.add(responses.GET, FULL_CATALOGUE, status=503)
    # The LinkedIn company entry of the pinned short list (scrapers.json).
    entry = next(
        item
        for item in json.loads(CATALOGUE.read_text("utf-8"))["scrapers"]
        if item["dataset_id"] == LINKEDIN
    )
    rsps.add(responses.GET, SHORT_LIST, json={"scrapers": [entry]})
    second = BrightDataSearchScrapers()

    second.invoke({"query": "linkedin company"})

    assert second._described is None
    assert brightdata_search_scrapers._loaded_fields(LINKEDIN, "collect_by_url") is None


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


def stopped_page(reply):
    """A recorded reply whose failed row is turned into the row of a page Bright Data
    stopped. No raw aborted_page row is recorded: two saved real tool replies of Walmart
    discover_by_keyword (2026-12-02) show its code and text, "aborted_page" and "Crawl
    aborted on job cancel", and the rest of the row is the recorded dead page row."""
    rows = json.loads(reply["body"])
    for row in rows:
        if row.get("error_code"):
            row["error_code"] = "aborted_page"
            row["error"] = "Crawl aborted on job cancel"
    return dict(reply, body=json.dumps(rows))


def test_a_page_bright_data_stopped_is_not_a_failure_when_records_came_back(rsps):
    serve(rsps, stopped_page(SAID["one good and one dead with fields"]), responses.GET, SNAPSHOT)

    reply = run(job_id=JOB)

    assert reply["status"] == "done" and reply["count"] == 1
    assert "errors" not in reply
    assert reply["note"] == "Bright Data stopped 1 page before it was read (code aborted_page)."


def test_a_stopped_page_next_to_a_failed_one_is_counted_apart(rsps):
    # The recording above with its failed row twice: once as it was recorded, once turned
    # into a stopped page.
    rows = json.loads(SAID["one good and one dead with fields"]["body"])
    stopped = json.loads(stopped_page(SAID["one good and one dead with fields"])["body"])[1]
    rsps.add(responses.GET, SNAPSHOT, json=rows + [stopped], status=200)

    reply = run(job_id=JOB)

    # The stopped page is counted in its own note, not among the rows that failed.
    assert reply["note"] == (
        "1 of 2 rows failed. See errors. Bright Data stopped 1 page before it was read "
        "(code aborted_page)."
    )
    assert reply["errors"] == [{"code": "dead_page", "message": "HTTP 404 - dead page"}]


def test_only_stopped_pages_and_no_record_is_failed(rsps):
    rows = json.loads(stopped_page(SAID["one good and one dead with fields"])["body"])[1:]
    rsps.add(responses.GET, SNAPSHOT, json=rows, status=200)

    reply = run(job_id=JOB)

    assert reply["status"] == "failed"
    assert reply["errors"] == [{"code": "aborted_page", "message": "Crawl aborted on job cancel"}]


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
        "a JSON list (Bright Data replied: HTTP 200: <html>oops</html>). The run very likely "
        "finished and may be billed. Calling again starts a new paid run."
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


@pytest.mark.parametrize(
    "params",
    [
        None,
        {},
        {"upc": ""},
        {"upc": None},
        {"keyword": "   "},
        {"upc": " ", "zipcode": None},
        # Empty lists and objects, and those that hold only blank values.
        {"keyword": []},
        {"url": {}},
        {"upc": ["", None]},
        {"upc": {"code": " "}, "zipcode": [[]]},
    ],
)
def test_params_that_hold_no_value_are_refused_before_any_request(rsps, params):
    # A method with no required input accepts an input that holds nothing, and bills for it.
    args = {"scraper": f"{AMAZON}/discover_by_upc"}
    if params is not None:
        args["params"] = params

    result = BrightDataRunScraper().invoke(args)

    assert result == (
        'params holds no value. Give a value for each name in "params" of the '
        "gd_l7q7dkf244hwjntr0/discover_by_upc option of brightdata_search_scrapers, or, when "
        '"params" is [], for at least one name in its "optional". Nothing was run.'
    )
    assert len(rsps.calls) == 0


def test_an_option_with_no_required_input_names_the_inputs_it_takes(rsps):
    # The Amazon products entry of the full catalogue (2026-12-02): discover_by_upc lists
    # upc, zipcode and all_variations, none of them required, so its "params" is [].
    rsps.add(responses.GET, FULL_CATALOGUE, json=[CATALOGUE_ENTRY[AMAZON]])
    found = json.loads(BrightDataSearchScrapers().invoke({"query": "amazon products"}))
    option = next(o for o in found["results"][0]["options"] if o["scraper"].endswith("_upc"))

    # The recipe, word for word: a value for each name in "params".
    result = BrightDataRunScraper().invoke(
        {"scraper": option["scraper"], "params": {name: "x" for name in option["params"]}}
    )

    assert option["params"] == [] and option["optional"] == ["upc", "zipcode", "all_variations"]
    assert result == (
        "params holds no value. gd_l7q7dkf244hwjntr0/discover_by_upc has no required input. "
        "Give a value for at least one of its inputs: upc, zipcode, all_variations. "
        "Nothing was run."
    )
    assert [call.request.method for call in rsps.calls] == ["GET"]


def test_a_missing_required_input_is_named_from_the_catalogue(rsps):
    rsps.add(responses.GET, FULL_CATALOGUE, json=[CATALOGUE_ENTRY[WALMART]])
    BrightDataSearchScrapers().invoke({"query": "walmart"})

    result = BrightDataRunScraper().invoke(
        {"scraper": f"{WALMART}/discover_by_keyword", "params": {"keyword": ""}}
    )

    assert result == (
        "params holds no value. gd_l95fol7l1ru6rlo116/discover_by_keyword needs: keyword, "
        "domain. Nothing was run."
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), datetime.date(2026, 12, 2), {1, 2}])
def test_a_value_that_cannot_be_sent_as_json_is_refused_before_any_request(rsps, value):
    result = BrightDataRunScraper().invoke(
        {"scraper": KEYWORD, "params": {"keyword": "usb c cable", "zipcode": value}}
    )

    assert result == (
        'The value of "zipcode" in params cannot be sent as JSON (NaN, infinity, a date or '
        "another value JSON has no form for). Nothing was sent, so nothing was run."
    )
    assert len(rsps.calls) == 0


def test_a_job_id_alone_needs_no_scraper(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)

    assert run(job_id=JOB, limit=3)["count"] == 3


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


@pytest.mark.parametrize("fields", [["title|asin"], [""], ["title", "  "], [".asin"]])
def test_field_names_that_cannot_be_sent_are_refused(rsps, fields):
    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE, "fields": fields})

    assert result.startswith("fields must be a list of field names.")
    assert len(rsps.calls) == 0


def test_a_dotted_field_name_is_refused_with_the_top_level_name_the_scraper_returns(rsps):
    # The tool keeps fields by their top-level name, so a nested one would be dropped.
    # No top-level name has a dot: 0 of 42,047 output field names in Bright Data's
    # catalogue of 2026-10-12, and 0 in the recorded full catalogue. The Amazon products
    # entry (2026-12-02) lists buybox_prices, so that name is offered.
    rsps.add(responses.GET, FULL_CATALOGUE, json=[CATALOGUE_ENTRY[AMAZON]])
    BrightDataSearchScrapers().invoke({"query": "amazon products"})
    serve(rsps, SAID["discover still running"])
    tool = BrightDataRunScraper(wait_seconds=0)
    run(tool, scraper=KEYWORD, params=CABLE)

    # The start names its scraper; a pickup of a job this tool started knows it too.
    for args in ({"scraper": KEYWORD, "params": CABLE}, {"job_id": JOB}):
        result = tool.invoke(dict(args, fields=["title", "buybox_prices.final_price"]))

        assert result == (
            'fields takes top-level field names only. Got "buybox_prices.final_price": ask '
            'for "buybox_prices" instead, and read the value inside it. Nothing was run.'
        )
    assert [call.request.method for call in rsps.calls] == ["GET", "POST"]


@pytest.mark.parametrize(
    "catalogue, args, name",
    [
        # Amazon products lists no field "about".
        (True, {"scraper": KEYWORD, "params": CABLE}, "about.updated_on"),
        # A job this tool did not start: its scraper is not known.
        (True, {"job_id": JOB}, "buybox_prices.final_price"),
        # No search in this process: no field is known at all.
        (False, {"scraper": KEYWORD, "params": CABLE}, "buybox_prices.final_price"),
        (False, {"job_id": JOB}, "buybox_prices.final_price"),
    ],
)
def test_a_dotted_field_name_with_no_known_top_level_name_points_to_returns(
    rsps, catalogue, args, name
):
    if catalogue:
        rsps.add(responses.GET, FULL_CATALOGUE, json=[CATALOGUE_ENTRY[AMAZON]])
        BrightDataSearchScrapers().invoke({"query": "amazon products"})

    result = BrightDataRunScraper().invoke(dict(args, fields=["title", name]))

    assert result == (
        f'fields takes top-level field names only. Got "{name}". Take the names for fields '
        'from "returns" of this scraper in the brightdata_search_scrapers result. Nothing was '
        "run."
    )
    assert [call.request.method for call in rsps.calls] == (["GET"] if catalogue else [])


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
    # The Walmart entry of the full catalogue, as Bright Data published it on 2026-12-02.
    recorded = json.loads((FIXTURES / "search_scrapers" / "scrapers-full.json").read_text("utf-8"))
    entry = next(item for item in recorded if item["id"] == WALMART)
    rsps.add(responses.GET, "https://docs.brightdata.com/scrapers-full.json", json=[entry])
    serve(rsps, SAID["discover with fields"])

    found = json.loads(BrightDataSearchScrapers().invoke({"query": "walmart"}))
    hit = found["results"][0]
    option = next(o for o in hit["options"] if o["scraper"].endswith("/discover_by_keyword"))
    # Bright Data refuses a domain without https:// in front: it must be a URL.
    values = {"keyword": "coca cola 12 pack", "domain": "https://www.walmart.com"}
    reply = run(
        scraper=option["scraper"],
        params={name: values[name] for name in option["params"]},
        fields=hit["returns"][:2],
    )

    assert option == {
        "scraper": f"{WALMART}/discover_by_keyword",
        "params": ["keyword", "domain"],
        "optional": ["all_variations"],
    }
    assert hit["returns"][:2] == ["url", "final_price"]
    assert reply["scraper"] == option["scraper"]
    assert json.loads(rsps.calls[-1].request.body) == [values]
    # The names in "returns" go to Bright Data as they are.
    assert query(rsps.calls[-1])["custom_output_fields"] == "url|final_price"


# The length of the reply.


def test_every_record_comes_back_whole_however_long_the_reply(rsps):
    many = json.loads(SAID["job ready"]["body"]) * 40
    rsps.add(responses.GET, SNAPSHOT, json=many, status=200)

    text = BrightDataRunScraper().invoke({"job_id": JOB, "limit": 1000})

    assert len(text) > 500_000
    reply = json.loads(text)
    # Whole but for discovery_input, which no record keeps unless fields names it.
    expected = [
        {name: value for name, value in record.items() if name != "discovery_input"}
        for record in many
    ]
    assert reply["count"] == 120 and reply["records"] == expected
    assert "note" not in reply


def test_the_reply_has_no_length_setting():
    assert "max_output_chars" not in BrightDataRunScraper.model_fields


def test_a_lone_surrogate_in_a_record_becomes_a_replacement_character(rsps):
    # No recorded record holds one. The recorded "job ready" reply stands in, with half of
    # an emoji (an escape JSON allows) put at the end of its first title, as a scraper that
    # cuts text by length could send it.
    body = SAID["job ready"]["body"].replace(
        '"title": "Anker USB C to USB C Cable', '"title": "\\ud83d Anker USB C to USB C Cable', 1
    )
    assert body != SAID["job ready"]["body"]
    rsps.add(responses.GET, SNAPSHOT, body=body, status=200, content_type="application/json")

    text = BrightDataRunScraper().invoke({"job_id": JOB, "limit": 3})

    assert text.encode("utf-8")
    reply = json.loads(text)
    assert reply["records"][0]["title"].startswith("� Anker USB C")


# What the limit left out, and what getting it costs.


def test_a_collect_says_the_limit_only_trimmed_the_reply(rsps):
    # No collect reply with more than one record is recorded. The recorded discover reply
    # (3 records, same endpoint, same row shape) stands in for a collect that gave 3.
    serve(rsps, SAID["discover with fields"])

    reply = run(scraper=f"{LINKEDIN}/collect_by_url", params=COMPANY, limit=1)

    # For a collect the limit is not sent: Bright Data collects every record of the URL.
    assert "limit_per_input" not in query(rsps.calls[0])
    assert reply["count"] == 1
    assert reply["note"] == (
        "Bright Data collected 3 records for this input, and the reply holds the first "
        "record: for collect_by_url, limit only trims the reply. Getting the others takes a "
        "new run, which is billed again."
    )


def test_a_collect_with_no_more_records_than_the_limit_has_no_note(rsps):
    serve(rsps, SAID["collect done"])

    reply = run(scraper=f"{LINKEDIN}/collect_by_url", params=COMPANY, limit=1)

    assert reply["count"] == 1 and "note" not in reply


def test_a_picked_up_job_that_holds_less_than_its_limit_has_no_note(rsps):
    serve(rsps, SAID["discover still running"])
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    tool = BrightDataRunScraper(wait_seconds=0)

    run(tool, scraper=KEYWORD, params=CABLE, limit=5)
    reply = run(tool, job_id=JOB, limit=5)

    assert reply["count"] == 3 and "note" not in reply


def test_one_record_at_the_limit_is_one_record(rsps):
    # The recorded one-record reply stands in for a discover that gave one record.
    serve(rsps, SAID["collect with limit_per_input and fields"])

    reply = run(scraper=KEYWORD, params=CABLE, limit=1)

    assert reply["note"] == (
        "Returned 1 record, the limit. More may exist. A new run that asks for more is billed "
        "again."
    )


def test_the_notes_never_ask_for_a_limit_over_max_limit(rsps):
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    serve(rsps, SAID["job ready"], responses.GET, SNAPSHOT)
    serve(rsps, SAID["discover with fields"])
    tool = BrightDataRunScraper(max_limit=2)

    under = run(tool, job_id=JOB, limit=1)
    at = run(tool, job_id=JOB, limit=2)
    started = run(tool, scraper=KEYWORD, params=CABLE, limit=2)

    assert under["note"] == (
        'Returned 1 of the 3 records this job holds. Call again with job_id "sd_example" and '
        "limit 2 to get more: asking for the records of a job again is free. This tool returns "
        "2 at most."
    )
    assert at["note"] == (
        "Returned 2 of the 3 records this job holds. 2 is the most this tool returns in one call."
    )
    assert started["note"] == (
        "Bright Data returned 3 records, and the reply holds the first 2, the limit. Getting "
        "the others takes a new run, which is billed again."
    )


def test_no_note_asks_for_a_new_paid_run():
    source = Path(run_module.__file__).read_text("utf-8")

    assert "Ask for a higher limit" not in source
    assert "higher limit" not in source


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
        "Could not run gd_l7q7dkf244hwjntr0/discover_by_keyword: Bright Data sent no reply in "
        "90 seconds. The job may have started and may be billed, and its job_id is not known. "
        "The request was not sent again: calling again starts a new paid run. [ReadTimeout]"
    )


def test_a_run_that_could_not_connect_says_nothing_was_sent(rsps):
    # A ConnectTimeout is also a Timeout, but no connection was made: nothing left.
    rsps.add(responses.POST, SCRAPE, body=requests.exceptions.ConnectTimeout("connect"))
    rsps.add(responses.POST, SCRAPE, body=requests.exceptions.ConnectTimeout("connect"))

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})

    assert result == (
        "Could not connect to Bright Data to run gd_l7q7dkf244hwjntr0/discover_by_keyword. "
        "Nothing was sent, so nothing was run. [ConnectTimeout]"
    )
    assert "billed" not in result
    assert len(rsps.calls) == 1


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_a_server_error_to_the_paid_request_warns_that_it_may_be_billed(rsps, status):
    # No such reply to this request is recorded. The recorded "wrong key" reply of the same
    # endpoint stands in, with its status changed; its text matches no known refusal.
    serve(rsps, dict(OLDER_ERRORS["wrong key"], status=status))

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})

    assert result == (
        f"Could not run gd_l7q7dkf244hwjntr0/discover_by_keyword (Bright Data replied: HTTP "
        f"{status}: Invalid credentials). The job may have started and may be billed, and its "
        "job_id is not known. The request was not sent again: calling again starts a new paid "
        "run."
    )
    assert len(posts(rsps)) == 1


def test_a_running_reply_with_no_job_id_warns_that_it_may_be_billed(rsps):
    # The recorded 202, without its snapshot id.
    recorded = SAID["discover still running"]
    body = json.loads(recorded["body"])
    del body["snapshot_id"]
    serve(rsps, dict(recorded, body=json.dumps(body)))

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})

    assert result.startswith("gd_l7q7dkf244hwjntr0/discover_by_keyword is still running, but")
    assert result.endswith("The job may be billed. Calling again starts a new paid run.")
    assert len(rsps.calls) == 1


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
    # A recording with no request body is the reply to a GET: a pickup.
    method = responses.GET if SAID[name]["sent"]["body"] is None else responses.POST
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
    # A tool that waits would wait out these failures; this one reports them at once.
    tool = BrightDataRunScraper(
        bright_data_api_key=SECRET, handle_tool_error=False, wait_seconds=0
    )

    for args in ({"scraper": KEYWORD, "params": CABLE}, {"job_id": JOB}):
        with pytest.raises(ToolException) as error:
            tool.invoke(args)
        assert SECRET not in str(error.value)
        # What a log that prints the traceback shows, causes included, and what code can
        # still reach behind it.
        printed = traceback.format_exception(
            type(error.value), error.value, error.value.__traceback__
        )
        assert SECRET not in "".join(printed)
        links, todo = [], [error.value]
        while todo:
            link = todo.pop()
            if link is not None and not any(link is seen for seen in links):
                links.append(link)
                todo += [link.__cause__, link.__context__]
        assert not [link for link in links if SECRET in repr(link) or SECRET in str(link)]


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


def params_objects(tool_schema):
    """The object schemas that "params" may take, in an OpenAI tool schema."""
    params = tool_schema["function"]["parameters"]["properties"]["params"]
    shapes = params.get("anyOf") or [params]
    return [shape for shape in shapes if shape.get("type") == "object"]


def test_under_strict_tool_calling_params_can_hold_no_key():
    # Why the README and the class docstring say not to bind this tool with strict=True:
    # LangChain turns the free-form params into an object that allows no keys, so the
    # model could not start a run. Built offline; nothing is sent.
    tool = BrightDataRunScraper()

    (strict,) = params_objects(convert_to_openai_tool(tool, strict=True))
    (default,) = params_objects(convert_to_openai_tool(tool))

    # No key is named under strict, and langchain-core 1.x allows no other key either.
    # (Some 0.3 releases leave the object open, which strict mode does not accept.)
    assert not strict.get("properties")
    if int(version("langchain-core").split(".")[0]) >= 1:
        assert strict["additionalProperties"] is False
    assert default.get("additionalProperties", True) is not False
    docs = (Path(__file__).parents[2] / "README.md").read_text("utf-8")
    for text in (BrightDataRunScraper.__doc__, docs):
        assert "strict=True" in text and "ToolStrategy" in text


def test_creating_the_tool_sends_no_request(rsps):
    tool = BrightDataRunScraper()

    assert tool.name == "brightdata_run_scraper"
    assert (tool.default_limit, tool.max_limit) == (10, 1000)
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
    assert reply["scraper"] == KEYWORD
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


@pytest.mark.parametrize(
    "reply, said",
    [
        # The recorded reply to a wrong key, at the download of the job.
        (OLDER_ERRORS["wrong key"], "HTTP 401: Invalid credentials"),
        # The same with its status changed: no 403 is recorded.
        (dict(OLDER_ERRORS["wrong key"], status=403), "HTTP 403: Invalid credentials"),
    ],
)
def test_an_error_asking_again_cannot_fix_ends_the_wait_and_names_the_job(
    rsps, clock, reply, said
):
    serve(rsps, SAID["discover still running"])
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)
    serve(rsps, reply, responses.GET, SNAPSHOT)

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE, "limit": 3})

    assert result == (
        f"Could not get the records of job sd_example (Bright Data replied: {said}). The job "
        'was started: call this tool again with job_id "sd_example" to ask for its records, '
        "which is free. Repeat limit and fields in that call if you set them."
    )
    # One look and one download, then no more: it does not wait out the 120 seconds.
    assert urls(rsps) == [("POST", "v3"), ("GET", "progress"), ("GET", "snapshot")]
    assert clock.slept == [5]


def test_a_200_that_is_not_a_list_ends_the_wait_and_names_the_job(rsps, clock):
    # The recorded text reply "Snapshot does not exist", served with status 200: a body
    # that is not a JSON list. No such 200 is recorded.
    serve(rsps, OLDER_JOBS["snapshot running"], responses.GET, SNAPSHOT)
    serve(rsps, OLDER_JOBS["progress ready"], responses.GET, PROGRESS)
    serve(rsps, dict(SAID["unknown job"], status=200), responses.GET, SNAPSHOT)

    result = BrightDataRunScraper().invoke({"job_id": JOB})

    assert result == (
        "Could not read the records of job sd_example: the reply is not a JSON list (Bright "
        "Data replied: HTTP 200: Snapshot does not exist)."
    )
    assert urls(rsps) == [("GET", "snapshot"), ("GET", "progress"), ("GET", "snapshot")]
    assert clock.slept == [5]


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


def test_the_docs_say_that_only_successful_answers_are_json(rsps):
    # A refusal is a plain sentence, raised as a tool error like every tool of the package.
    said = "Successful answers are one JSON string; refusals and errors are a plain sentence."
    readme = (Path(__file__).parents[2] / "README.md").read_text("utf-8")
    refusal = BrightDataRunScraper().invoke({})

    assert said in " ".join(BrightDataRunScraper.__doc__.split())
    assert said in readme
    assert "The answer is one JSON string" not in readme
    assert not refusal.startswith("{")


def test_the_search_description_says_a_listed_field_can_be_missing():
    # The LinkedIn company scraper returned records that lacked 6 of the fields it lists.
    description = BrightDataSearchScrapers().description

    assert 'A field named in "returns" can be missing or empty in a record.' in description
