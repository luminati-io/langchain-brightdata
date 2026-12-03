"""The live check of BrightDataRunScraper (evals/run_scraper) is paid, so no test runs it.

These tests run its checks offline, on the recorded replies, and prove that a wrong answer
is caught. They also hold it to its promises: the dry run calls nothing, no integration
test starts it, and the one workflow that does (evals.yml, weekly and on demand) is in
observe mode and never runs on a pull request or in a release.
"""

import json
from pathlib import Path

import pytest
import requests
import responses

from evals.run_scraper import live_check
from langchain_brightdata import BrightDataRunScraper

ROOT = Path(__file__).parents[2]
SAID = json.loads((ROOT / "tests" / "fixtures" / "run_scraper" / "replies.json").read_text("utf-8"))
SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
SNAPSHOT = "https://api.brightdata.com/datasets/v3/snapshot/sd_example"
KEY = live_check.load_cases()
CASES = {case["name"]: case for case in KEY["cases"]}


def serve(rsps, name, method=responses.POST, url=SCRAPE):
    reply = SAID[name]
    rsps.add(method, url, body=reply["body"], status=reply["status"])


def answer(case, *served):
    """What the tool says to a case when Bright Data sends the recorded replies."""
    with responses.RequestsMock() as rsps:
        for name, method, url in served:
            serve(rsps, name, method, url)
        tool = BrightDataRunScraper(wait_seconds=0)
        return live_check.run_case(case, tool.invoke, 30, 300, lambda s: None)


def test_the_dry_run_lists_the_cases_and_calls_nothing(capsys):
    # pytest-socket would fail any request, and no key is asked for.
    assert live_check.main(["--dry-run"]) == 0

    said = capsys.readouterr().out
    assert said.startswith("8 cases, 17 billable records expected")
    assert said.rstrip().endswith("Dry run: nothing was called.")
    assert all(case["name"] in said for case in KEY["cases"])


def test_the_readme_states_the_same_number_of_records():
    readme = (ROOT / "evals" / "run_scraper" / "README.md").read_text("utf-8")
    total = live_check.max_records(KEY["cases"])

    assert f"billed for {total} records ({len(KEY['cases'])} cases)" in readme


def test_no_case_expects_fewer_records_than_it_asks_for():
    # A discover case with no limit asks for the tool's default limit. A collect is
    # expected to give one record per URL; the check fails it when Bright Data serves more.
    default = BrightDataRunScraper().default_limit
    for case in KEY["cases"]:
        expect = case["expect"]
        if expect.get("status") == "done":
            discover = "/discover_by_" in case["args"]["scraper"]
            limit = case["args"].get("limit", default if discover else 1)
            assert case["bills_at_most"] == limit and expect["count_max"] == limit, case["name"]
        else:
            assert case["bills_at_most"] == 0, case["name"]
        assert len(case["args"]["params"]) >= 1


def test_every_case_holds_what_its_checks_read():
    assert live_check.problems(KEY) == []


@pytest.mark.parametrize(
    "drop", ["seconds_under", "chars_under", "status", "count_min", "count_max"]
)
def test_a_case_that_cannot_be_judged_stops_the_run_before_any_call(monkeypatch, capsys, drop):
    broken = json.loads(json.dumps(KEY))
    del broken["cases"][0]["expect"][drop]
    monkeypatch.setattr(live_check, "load_cases", lambda: broken)
    monkeypatch.setattr(BrightDataRunScraper, "_run", lambda *a, **k: pytest.fail("called"))

    assert live_check.main([]) == 2
    said = capsys.readouterr().out
    assert said.startswith("cases.json is not complete, so nothing was called:")
    assert f"linkedin company, two fields: expect needs {drop}" in said


def test_an_only_text_that_matches_no_case_calls_nothing(capsys):
    assert live_check.main(["--only", "amazn"]) == 2
    assert capsys.readouterr().out == 'No case name holds "amazn". Nothing was called.\n'


def test_without_a_key_nothing_is_called(monkeypatch, capsys):
    monkeypatch.delenv("BRIGHT_DATA_API_KEY")

    assert live_check.main([]) == 2
    assert "Set BRIGHT_DATA_API_KEY" in capsys.readouterr().out


def test_a_good_answer_passes():
    case = CASES["linkedin company, two fields"]
    text, seconds, picked_up = answer(
        case, ("collect with limit_per_input and fields", responses.POST, SCRAPE)
    )

    assert live_check.check(case, text, seconds, picked_up) == []
    assert picked_up is False


def test_a_running_job_is_picked_up_with_the_same_limit_and_fields():
    case = CASES["amazon keyword, limit 10 (slow)"]
    with responses.RequestsMock() as rsps:
        serve(rsps, "discover still running")
        serve(rsps, "job ready", responses.GET, SNAPSHOT)
        calls = []

        def invoke(args):
            calls.append(args)
            return BrightDataRunScraper(wait_seconds=0).invoke(args)

        text, seconds, picked_up = live_check.run_case(case, invoke, 30, 300, lambda s: None)

    assert picked_up is True
    assert calls[1] == {"job_id": "sd_example", "limit": 10, "fields": ["title", "asin"]}
    assert live_check.check(case, text, seconds, picked_up) == []


@pytest.mark.parametrize(
    "trouble",
    [
        {"body": requests.exceptions.ReadTimeout("slow")},
        # The recorded HTTP 500 of this API, served to the pickup.
        {"body": SAID["unknown field name"]["body"], "status": 500},
    ],
)
def test_a_pickup_that_gets_no_answer_is_made_again(trouble):
    case = CASES["amazon keyword, limit 10 (slow)"]
    with responses.RequestsMock() as rsps:
        serve(rsps, "discover still running")
        rsps.add(responses.GET, SNAPSHOT, **trouble)
        serve(rsps, "job ready", responses.GET, SNAPSHOT)

        text, seconds, picked_up = answer_with(case, BrightDataRunScraper(wait_seconds=0))

    assert picked_up is True
    assert live_check.check(case, text, seconds, picked_up) == []


def test_no_pickup_starts_after_the_longest_wait(monkeypatch):
    # A fake clock and a stand-in tool that always answers "running" in 1 second.
    case = CASES["amazon keyword, limit 10 (slow)"]
    clock = {"now": 0.0}
    started = []

    def invoke(args):
        started.append(clock["now"])
        clock["now"] += 1
        return json.dumps({"status": "running", "job_id": "sd_example", "count": 0, "records": []})

    def sleep(seconds):
        clock["now"] += seconds

    monkeypatch.setattr(live_check.time, "monotonic", lambda: clock["now"])
    live_check.run_case(case, invoke, 30, 300, sleep)

    assert started[-1] < 300 and len(started) == 10


def test_records_served_over_the_expected_number_fail_the_case():
    # The tool cuts the reply to the limit, so only Bright Data's own reply shows how many
    # records it served. The recorded discover reply holds 3; the case expects 2.
    case = CASES["walmart keyword and domain, limit 2"]
    with responses.RequestsMock() as rsps:
        serve(rsps, "discover with fields")
        with live_check.Served() as served:
            text, seconds, picked_up = live_check.run_case(
                case, BrightDataRunScraper(wait_seconds=0).invoke, 30, 300, lambda s: None
            )

    assert served.records == 3
    assert json.loads(text)["count"] == 2
    assert live_check.check(case, text, seconds, picked_up, served.records)[0] == (
        "Bright Data served 3 records, the case expects 2 at most"
    )
    assert requests.post.__name__ == "post"


def answer_with(case, tool):
    return live_check.run_case(case, tool.invoke, 30, 300, lambda s: None)


def test_the_dead_page_case_passes_on_the_recorded_dead_page():
    case = CASES["amazon dead product page"]
    text, seconds, picked_up = answer(case, ("dead page", responses.POST, SCRAPE))

    assert live_check.check(case, text, seconds, picked_up) == []


@pytest.mark.parametrize(
    "name, served",
    [
        ("walmart keyword without domain is refused", "missing required input"),
        ("unknown field name is refused", "unknown field name"),
    ],
)
def test_the_refused_cases_pass_on_the_recorded_refusals(name, served):
    case = CASES[name]
    text, seconds, picked_up = answer(case, (served, responses.POST, SCRAPE))

    assert live_check.check(case, text, seconds, picked_up) == []


def test_wrong_answers_are_caught():
    case = CASES["linkedin company, two fields"]
    good = {"status": "done", "count": 1, "records": [{"name": "Bright Data", "followers": 5}]}

    def wrong(reply, seconds=1.0):
        return live_check.check(case, json.dumps(reply), seconds, False)

    assert wrong(good) == []
    assert wrong(dict(good, status="failed")) == ["status 'failed', expected 'done'"]
    assert wrong(dict(good, count=2)) == ["count 2 but 1 records"]
    assert wrong(dict(good, count=0, records=[])) == ["0 records, expected 1 to 1"]
    assert wrong(dict(good, records=[{"name": "", "followers": 5}])) == [
        "field 'name' is missing or empty in 1 records"
    ]
    dead = {"name": "x", "followers": 5, "error_code": "dead_page"}
    assert wrong(dict(good, records=[dead])) == ["a failed row is among the records"]
    assert wrong(good, seconds=90.0) == ["took 90 s, the bound is 90"]
    assert live_check.check(case, "Could not run it", 1.0, False) == ["not JSON: Could not run it"]
    assert "characters, the bound is 2000" in live_check.check(case, "x" * 2000, 1.0, False)[0]


def test_a_dead_page_that_looks_like_success_is_caught():
    case = CASES["amazon dead product page"]
    text, seconds, picked_up = answer(
        case, ("collect with limit_per_input and fields", responses.POST, SCRAPE)
    )

    assert live_check.check(case, text, seconds, picked_up) == [
        "status 'done', expected 'failed'",
        "1 records, expected 0 to 0",
        "error code None, expected 'dead_page'",
    ]


def test_a_refusal_case_fails_when_the_tool_runs_the_scraper():
    case = CASES["walmart keyword without domain is refused"]
    text, seconds, picked_up = answer(
        case, ("collect with limit_per_input and fields", responses.POST, SCRAPE)
    )

    assert live_check.check(case, text, seconds, picked_up) == [
        "expected a refusal, got a JSON reply"
    ]


def test_only_the_evals_workflow_starts_the_paid_check():
    started_by = [
        path.relative_to(ROOT).as_posix()
        for folder in (ROOT / ".github" / "workflows", ROOT / "tests" / "integration_tests")
        for path in folder.rglob("*")
        if path.is_file() and "run_scraper" in path.read_text("utf-8", errors="ignore")
    ]

    assert started_by == [".github/workflows/evals.yml"]


def test_the_paid_check_is_in_observe_mode_and_off_pull_requests_and_releases():
    evals = (ROOT / ".github" / "workflows" / "evals.yml").read_text("utf-8")
    job = evals.split("\n  run-scraper:\n", 1)[1]

    # No pull request and no push starts the workflow, so a PR push never pays for a run.
    assert "pull_request" not in evals and "\n  push:" not in evals
    # Weekly and on demand only: a release run (a tag push that calls evals.yml) is neither.
    assert (
        "\n    if: github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'\n"
        in job
    )
    # A failed check does not fail the run.
    assert "\n    continue-on-error: true\n" in job
    assert "BRIGHT_DATA_API_KEY: ${{ secrets.BRIGHTDATA_TEST_API_KEY }}" in job
    assert "python -u -m evals.run_scraper.live_check" in job
    # It is the last job of the file, and the judge's key is not given to it.
    assert "ANTHROPIC_API_KEY" not in job
