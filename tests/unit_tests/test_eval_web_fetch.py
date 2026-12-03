"""The BrightDataWebFetch eval's own rules, checked offline.

The eval runs against the live API (`evals/web_fetch/run.py`) and stops a release. These
tests pin how it decides: what counts as the tool's fault, what counts as Bright Data's,
where the bar is, and that a run with nothing to judge is never a pass. The content
judge is a program outside Python; here its answers are given by hand.
"""

import json
from pathlib import Path

import pytest
import responses

from evals.web_fetch import grade as grading
from evals.web_fetch import run as runner
from evals.web_fetch.grade import (
    CONTENT,
    NO_PAGE,
    OURS,
    PASS,
    UNDECIDED,
    decide,
    grade,
    judged,
)

URL = "https://example.com/page"
SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
RECORD = {
    "markdown": "# Title\n\nHello page",
    "html2text": "Hello page",
    "page_html": "<p>Hello page</p>",
}


def reply(status=200, body="", method="POST", path="/datasets/v3/scrape"):
    if not isinstance(body, str):
        body = json.dumps(body)
    return {"method": method, "path": path, "status": status, "body": body}


def no_reply(timeout=True):
    return {
        "method": "POST",
        "path": "/datasets/v3/scrape",
        "status": None,
        "exception": "ReadTimeout" if timeout else "ConnectionError",
        "timeout": timeout,
    }


def a_run(output, http, **changes):
    run = {
        "case": "plain.markdown",
        "mode": "invoke",
        "expect": "page",
        "url": URL,
        "format": "markdown",
        "must_contain": "Hello page",
        "output": output,
        "raised": None,
        "secs": 4.0,
        "limit": 120,
        "http": http,
    }
    run.update(changes)
    return run


def status(run):
    return grade(run)["status"]


# ---- a page arrived ----


@pytest.mark.parametrize("format, field", sorted(grading.FIELDS.items()))
def test_the_page_as_bright_data_sent_it_passes(format, field):
    assert status(a_run(RECORD[field], [reply(body=[RECORD])], format=format)) == PASS


def test_a_page_that_differs_from_the_reply_is_the_tools_fault():
    assert status(a_run(RECORD["markdown"] + " ", [reply(body=[RECORD])])) == OURS


def test_the_wrong_format_is_the_tools_fault():
    assert status(a_run(RECORD["html2text"], [reply(body=[RECORD])], format="markdown")) == OURS


def test_an_error_when_the_page_arrived_is_the_tools_fault():
    output = f"Could not read {URL} (Bright Data replied: HTTP 200: {json.dumps([RECORD])})."

    assert status(a_run(output, [reply(body=[RECORD])])) == OURS


@pytest.mark.parametrize(
    "format, record, output",
    [
        ("markdown", {"markdown": "", "html2text": "plain"}, "plain"),
        ("html", {"page_html": " ", "markdown": "md", "html2text": "plain"}, "md"),
        ("text", {"html2text": None, "markdown": "md"}, "md"),
    ],
)
def test_the_fallback_format_passes_and_no_other(format, record, output):
    runs = [reply(body=[record])]

    assert status(a_run(output, runs, format=format, must_contain=None)) == PASS
    assert status(a_run("other", runs, format=format, must_contain=None)) == OURS


def test_a_page_without_the_known_sentence_is_not_the_tools_fault():
    run = a_run(RECORD["markdown"], [reply(body=[RECORD])], must_contain="Albert Einstein")

    assert status(run) == CONTENT


def test_the_known_sentence_is_found_through_markup():
    record = {"page_html": "<p>Hello&nbsp;<b>page</b></p><script>var x = 'no';</script>"}
    run = a_run(record["page_html"], [reply(body=[record])], format="html")

    assert status(run) == PASS
    assert status(dict(run, must_contain="Goodbye page")) == CONTENT


def test_in_html_the_sentence_may_sit_in_the_page_source():
    record = {
        "page_html": '<a title="A Light in the Attic">A Light in the ...</a>'
        '<script>var quotes = [{"author": "Albert Einstein"}];</script>',
        "markdown": "[A Light in the ...](a.html) <script>var a = 'Albert Einstein';</script>",
    }
    http = [reply(body=[record])]
    as_html = a_run(record["page_html"], http, format="html", must_contain="A Light in the Attic")
    as_markdown = a_run(record["markdown"], http, must_contain="A Light in the Attic")

    assert status(as_html) == PASS
    assert status(dict(as_html, must_contain="Albert Einstein")) == PASS
    assert status(as_markdown) == CONTENT
    assert status(dict(as_markdown, must_contain="Albert Einstein")) == CONTENT


def test_pdf_bytes_are_not_the_tools_fault():
    record = {"markdown": "%PDF-1.4\n%\x00\x01\x02 binary"}
    run = a_run(record["markdown"], [reply(body=[record])], expect="either", must_contain=None)

    assert status(run) == CONTENT


def test_a_page_where_an_error_is_expected_is_not_the_tools_fault():
    assert status(a_run(RECORD["markdown"], [reply(body=[RECORD])], expect="error")) == CONTENT


# ---- no page arrived ----


def test_an_error_that_carries_the_reply_is_no_page():
    http = [reply(401, "Invalid credentials")]
    output = f"Could not read {URL} (Bright Data replied: HTTP 401: Invalid credentials)."

    assert status(a_run(output, http)) == NO_PAGE
    assert status(a_run(output, http, expect="error")) == PASS
    assert status(a_run(output, http, expect="either")) == PASS


@pytest.mark.parametrize(
    "output",
    [
        f"Could not read {URL}: Bright Data refused the API key.",
        f"Could not read {URL} (Bright Data replied: HTTP 403: Invalid credentials).",
        f"Could not read {URL} (Bright Data replied: HTTP 401: Invalid).",
    ],
)
def test_an_error_that_changes_the_reply_is_the_tools_fault(output):
    assert status(a_run(output, [reply(401, "Invalid credentials")], expect="error")) == OURS


def test_a_long_reply_has_to_be_carried_up_to_the_limit():
    body = "x" * 700
    http = [reply(400, body)]
    carried = f"Could not read {URL} (Bright Data replied: HTTP 400: {'x' * 600}...)."
    cut_short = f"Could not read {URL} (Bright Data replied: HTTP 400: {'x' * 200}...)."

    assert status(a_run(carried, http, expect="error")) == PASS
    assert status(a_run(cut_short, http, expect="error")) == OURS


def test_an_empty_reply_is_named_as_empty():
    http = [reply(503, "  ")]

    assert status(a_run("x (Bright Data replied: HTTP 503 with an empty reply).", http)) == NO_PAGE
    assert status(a_run("x (Bright Data replied: HTTP 503: ).", http)) == OURS


def test_a_failed_page_needs_bright_datas_error_and_code():
    record = {"error": "Page not found: dead link", "error_code": "dead_page"}
    http = [reply(body=[record])]

    assert (
        status(a_run(f"Could not read {URL}: Page not found: dead link (dead_page)", http))
        == NO_PAGE
    )
    assert status(a_run(f"Could not read {URL}: Page not found (dead_page)", http)) == OURS
    assert status(a_run(f"Could not read {URL}: Page not found: dead link", http)) == OURS


def test_a_page_with_none_of_the_formats_needs_the_reply():
    body = json.dumps([{"markdown": "", "html2text": "", "page_html": ""}])
    http = [reply(body=body)]

    assert (
        status(a_run(f"... no markdown or text (Bright Data replied: HTTP 200: {body}).", http))
        == NO_PAGE
    )
    assert status(a_run("... the page returned no text.", http)) == OURS


def test_the_last_reply_is_the_one_that_counts():
    still = '{"status":"running"}'
    http = [
        reply(202, '{"snapshot_id":"s_1"}'),
        reply(200, still, "GET", "/datasets/v3/progress/s_1"),
        dict(no_reply(), method="GET", path="/datasets/v3/progress/s_1"),
    ]
    last = f"Could not read {URL} within 120 seconds (Bright Data replied: HTTP 200: {still})."
    first = f"Could not read {URL} within 120 seconds (Bright Data replied: HTTP 202: {{...}})."

    assert status(a_run(last, http, secs=120.4)) == NO_PAGE
    assert status(a_run(first, http, secs=120.4)) == OURS


def test_a_page_that_arrives_after_waiting_passes():
    http = [
        reply(202, '{"snapshot_id":"s_1"}'),
        reply(200, '{"status":"ready"}', "GET", "/datasets/v3/progress/s_1"),
        reply(200, [RECORD], "GET", "/datasets/v3/snapshot/s_1"),
    ]

    assert status(a_run(RECORD["markdown"], http, secs=80.0)) == PASS


def test_no_reply_at_all():
    said = f"Could not read {URL}: Bright Data sent no reply in 70 seconds."

    assert status(a_run(said, [no_reply()], secs=70.2)) == NO_PAGE
    assert status(a_run("Something went wrong.", [no_reply()], secs=70.2)) == OURS
    assert (
        status(a_run("HTTPSConnectionPool: connection refused", [no_reply(timeout=False)]))
        == NO_PAGE
    )


# ---- what the tool may never do ----


def test_an_exception_that_reaches_the_caller_is_the_tools_fault():
    run = a_run(None, [reply(body=[RECORD])], raised="KeyError: 'markdown'")

    assert status(run) == OURS


@pytest.mark.parametrize("output", [None, "", "   "])
def test_returning_nothing_is_the_tools_fault(output):
    assert status(a_run(output, [reply(body=[RECORD])])) == OURS


def test_a_run_far_over_its_limit_is_the_tools_fault():
    http = [reply(body=[RECORD])]

    assert status(a_run(RECORD["markdown"], http, secs=120 + grading.GRACE)) == PASS
    assert status(a_run(RECORD["markdown"], http, secs=120 + grading.GRACE + 0.1)) == OURS
    assert status(a_run(RECORD["markdown"], http, secs=31, limit=10)) == OURS


def test_an_answer_with_no_request_is_the_tools_fault():
    assert status(a_run("Could not read it.", [], expect="error")) == OURS


def test_asking_again_is_allowed_once_and_only_after_a_502():
    page = reply(body=[RECORD])

    assert status(a_run(RECORD["markdown"], [reply(502, "Bad Gateway"), page])) == PASS
    assert status(a_run(RECORD["markdown"], [reply(500, "oops"), page])) == OURS
    assert status(a_run(RECORD["markdown"], [reply(502), reply(502), page])) == OURS


def test_a_502_twice_carries_the_second_reply():
    http = [reply(502, "first"), reply(502, "second")]

    assert status(a_run("x (Bright Data replied: HTTP 502: second).", http)) == NO_PAGE
    assert status(a_run("x (Bright Data replied: HTTP 502: first).", http)) == OURS


def test_an_input_the_tool_must_refuse():
    refusal = "ValidationError: Did not find bright_data_api_key, set BRIGHT_DATA_API_KEY"
    run = a_run(None, [], expect="error", raises="BRIGHT_DATA_API_KEY", raised=refusal)

    assert status(run) == PASS
    assert status(dict(run, raised="ValidationError: something else")) == OURS
    assert status(dict(run, raised=None, output="a page")) == OURS
    assert status(dict(run, http=[reply(401, "Invalid credentials")])) == OURS


# ---- the content judge ----


def a_graded_run(status=PASS, expect="page"):
    return {"status": status, "why": "the rules' reason", "expect": expect, "case": "a.markdown"}


def test_a_page_passes_only_when_the_judge_passes_it():
    answer = {"verdict": "pass", "reason": "It is the real article."}

    assert judged(a_graded_run(), answer) == {"status": PASS, "why": "the rules' reason"}


def test_a_page_the_judge_fails_is_content_with_the_judges_reason():
    after = judged(a_graded_run(), {"verdict": "fail", "reason": "It is a login wall."})

    assert after["status"] == CONTENT
    assert "It is a login wall." in after["why"]


@pytest.mark.parametrize(
    "answer",
    [
        None,
        {},
        {"verdict": "cant_decide", "reason": "The reference is a block page."},
        {"verdict": "judge_error", "reason": None},
        {"verdict": "PASS"},
    ],
    ids=["not asked", "empty", "cant decide", "judge error", "unknown word"],
)
def test_a_page_with_no_verdict_is_undecided_never_passed(answer):
    assert judged(a_graded_run(), answer)["status"] == UNDECIDED


@pytest.mark.parametrize("status", [OURS, NO_PAGE, CONTENT])
def test_the_judge_cannot_change_what_the_rules_found(status):
    run = a_graded_run(status)

    assert not grading.needs_judge(run)
    assert judged(run, {"verdict": "pass", "reason": "Fine."})["status"] == status


def test_a_run_that_expects_an_error_is_not_judged():
    run = a_graded_run(expect="error")

    assert not grading.needs_judge(run)
    assert judged(run, None)["status"] == PASS


# ---- the verdict ----


def case(name, *statuses, expect="page"):
    return [
        {"case": name, "status": status, "expect": expect, "why": f"{name} {status}"}
        for status in statuses
    ]


def passing(count, runs=5):
    return [run for n in range(count) for run in case(f"good{n}.markdown", *[PASS] * runs)]


def test_all_passed_is_a_pass():
    summary = decide(passing(4))

    assert (summary["verdict"], summary["cases_passed"], summary["runs"]) == ("pass", 4, 20)


def test_one_run_at_fault_fails_whatever_else_happened():
    in_a_case_that_passes = passing(9) + case("a.html", PASS, PASS, PASS, PASS, OURS)
    in_a_known_fail = passing(9) + case("js.text", CONTENT, CONTENT, CONTENT, CONTENT, OURS)

    assert decide(in_a_case_that_passes)["verdict"] == "fail"
    assert decide(in_a_known_fail, ["js.text"])["verdict"] == "fail"
    assert decide(case("no_key", OURS, expect="error"))["verdict"] == "fail"


def test_a_case_passes_when_most_of_its_runs_pass():
    three_of_five = passing(9) + case("a.html", PASS, PASS, PASS, NO_PAGE, CONTENT)
    two_of_five = passing(9) + case("a.html", PASS, PASS, NO_PAGE, CONTENT, CONTENT)

    assert decide(three_of_five)["verdict"] == "pass"
    assert decide(two_of_five)["verdict"] == "fail"
    assert decide(two_of_five)["below_the_bar"] == ["a.html"]
    assert "a.html" in decide(two_of_five)["why"]


def test_half_of_the_runs_is_not_most():
    assert decide(passing(9) + case("a.html", PASS, CONTENT))["verdict"] == "fail"
    assert decide(passing(9) + case("pdf", CONTENT, expect="either"))["verdict"] == "fail"


def test_a_known_fail_does_not_block_and_no_other_case_is_excused():
    results = passing(9) + case("js.text", *[CONTENT] * 5)

    assert decide(results, ["js.text"])["verdict"] == "pass"
    assert decide(results, {"js.text": "no JavaScript"})["verdict"] == "pass"
    assert decide(results, ["js.markdown"])["verdict"] == "fail"
    assert decide(results)["verdict"] == "fail"


def test_a_known_fail_that_passes_now_is_reported():
    summary = decide(passing(9) + case("js.text", *[PASS] * 5), ["js.text"])

    assert (summary["verdict"], summary["known_fails_that_pass"]) == ("pass", ["js.text"])


def test_the_score_is_the_share_of_cases_that_passed_and_has_a_threshold():
    results = passing(9) + case("js.text", *[CONTENT] * 5)

    at = decide(results, ["js.text"], threshold=0.9)
    under = decide(results, ["js.text"], threshold=0.91)

    assert (at["score"], at["verdict"]) == (0.9, "pass")
    assert under["verdict"] == "fail"
    assert "90.0%" in under["why"] and "91%" in under["why"]


def test_todays_cases_sit_exactly_at_the_threshold():
    cases = json.loads(Path(runner.CASES).read_text("utf-8"))
    names = {run["case"] for run in runner.load_runs()}
    passed = len(names) - len(cases["known_fails"])

    assert passed / len(names) >= cases["threshold"]  # all but the known fails: a pass
    assert (passed - 1) / len(names) < cases["threshold"]  # one more known fail: not


def test_a_case_the_judge_left_open_is_not_checked():
    open_case = passing(9) + case("a.html", PASS, PASS, UNDECIDED, UNDECIDED, UNDECIDED)
    settled_anyway = passing(9) + case("a.html", PASS, PASS, PASS, UNDECIDED, UNDECIDED)
    lost_anyway = passing(9) + case("a.html", CONTENT, CONTENT, CONTENT, UNDECIDED, UNDECIDED)

    assert decide(open_case)["verdict"] == "not checked"
    assert decide(open_case)["left_open"] == ["a.html"]
    assert decide(settled_anyway)["verdict"] == "pass"
    assert decide(lost_anyway)["verdict"] == "fail"


def test_an_eval_with_no_judge_at_all_is_not_checked():
    results = [run for n in range(5) for run in case(f"c{n}.text", *[UNDECIDED] * 5)]

    assert decide(results)["verdict"] == "not checked"


def test_too_many_runs_with_no_page_is_not_checked():
    one_bad_case = passing(9) + case("a.html", PASS, PASS, NO_PAGE, NO_PAGE, NO_PAGE)
    at_the_bar = passing(8) + case("a.html", *[PASS] * 3, NO_PAGE, NO_PAGE)
    at_the_bar += case("b.html", *[PASS] * 3, NO_PAGE, NO_PAGE)
    an_outage = passing(7) + case("a.html", *[NO_PAGE] * 5) + case("b.html", *[NO_PAGE] * 5)
    an_outage += case("c.html", PASS, PASS, PASS, PASS, NO_PAGE)

    assert decide(one_bad_case)["verdict"] == "fail"  # 3 of 50 runs: Bright Data is up
    assert decide(at_the_bar)["verdict"] == "pass"  # 4 of 50
    assert decide(an_outage)["verdict"] == "not checked"  # 11 of 50, over 20%


def test_runs_that_expect_an_error_do_not_hide_missing_pages():
    results = case("a.html", PASS, PASS, PASS, NO_PAGE, NO_PAGE)
    for n in range(50):
        results += case(f"bad{n}", PASS, expect="error")

    assert decide(results)["verdict"] == "not checked"


@pytest.mark.parametrize(
    "results",
    [[], case("bad", PASS, expect="error") * 10, case("a.html", *[NO_PAGE] * 3)],
    ids=["no runs", "no page runs", "no page read"],
)
def test_nothing_to_judge_is_never_a_pass(results):
    assert decide(results)["verdict"] == "not checked"


def test_only_a_pass_exits_zero():
    assert runner.EXIT == {"pass": 0, "fail": 1, "not checked": 2}


# ---- the runner, with the API mocked ----


@pytest.fixture
def recording(monkeypatch):
    monkeypatch.setattr("requests.sessions.Session.request", runner._recording_request)


def page_run(**changes):
    run = {
        "case": "plain.markdown",
        "mode": "invoke",
        "expect": "page",
        "url": URL,
        "format": "markdown",
        "must_contain": "Hello page",
    }
    run.update(changes)
    return run


@responses.activate
def test_a_run_records_the_replies_and_grades_them(recording):
    responses.add(responses.POST, SCRAPE, json=[RECORD])

    made = runner.make_run(page_run(), "the-key")

    assert made["status"] == PASS
    assert made["output"] == RECORD["markdown"]
    assert [(h["method"], h["path"], h["status"]) for h in made["http"]] == [
        ("POST", "/datasets/v3/scrape", 200)
    ]
    assert responses.calls[0].request.headers["Authorization"] == "Bearer the-key"
    assert "the-key" not in json.dumps(made)


@responses.activate
def test_the_format_can_be_set_when_the_tool_is_created(recording):
    responses.add(responses.POST, SCRAPE, json=[RECORD])

    made = runner.make_run(page_run(mode="created", format="html"), "the-key")

    assert (made["status"], made["output"]) == (PASS, RECORD["page_html"])


@responses.activate
@pytest.mark.parametrize("mode", ["invoke", "created"])
def test_the_page_source_is_read_by_a_tool_created_for_it(recording, mode):
    # A model cannot ask for "html", so the runner sets it when it creates the tool.
    responses.add(responses.POST, SCRAPE, json=[RECORD])

    made = runner.make_run(page_run(case="plain.html", mode=mode, format="html"), "the-key")

    assert (made["status"], made["output"]) == (PASS, RECORD["page_html"])


@responses.activate
@pytest.mark.parametrize(
    "mode, format, format_set",
    [
        ("invoke", "markdown", "input"),
        ("invoke", "text", "input"),
        ("created", "text", "created"),
        # The mode still says how the tool was called. An "invoke" run of the page
        # source is called through invoke, but its format was set at creation.
        ("invoke", "html", "created"),
        ("created", "html", "created"),
    ],
)
def test_each_run_says_where_its_format_was_set(recording, mode, format, format_set):
    responses.add(responses.POST, SCRAPE, json=[RECORD])

    made = runner.make_run(page_run(mode=mode, format=format), "the-key")

    assert (made["mode"], made["format_set"]) == (mode, format_set)
    assert runner._shown(made, "the-key")["format_set"] == format_set


@responses.activate
def test_a_run_that_names_no_format_says_so(recording):
    responses.add(responses.POST, SCRAPE, json=[RECORD])
    run = page_run(case="no_format", expect="error")

    assert runner.make_run(run, "the-key")["format_set"] is None


@responses.activate
@pytest.mark.parametrize("mode", ["invoke", "created"])
@pytest.mark.parametrize("format", ["markdown", "text", "html"])
def test_a_long_page_is_read_whole(recording, mode, format):
    # The grader wants the page as Bright Data sent it, so the runner turns parts off.
    long_page = "one line of a long page\n" * 5000
    record = dict(RECORD, markdown=long_page, html2text=long_page, page_html=long_page)
    responses.add(responses.POST, SCRAPE, json=[record])

    made = runner.make_run(page_run(mode=mode, format=format, must_contain="long page"), "k")

    assert (made["status"], made["output"]) == (PASS, long_page)
    assert len(responses.calls) == 1


@responses.activate
def test_a_format_the_tool_does_not_have_is_refused_before_any_request(recording):
    run = page_run(case="bad_format", expect="error", format="json", raises="markdown")
    run["asked_format"] = "json"

    made = runner.make_run(run, "the-key")

    assert (made["status"], made["http"]) == (PASS, [])


@responses.activate
def test_a_page_run_with_no_page_is_made_once_more(recording):
    responses.add(responses.POST, SCRAPE, body="Service Unavailable", status=503)
    responses.add(responses.POST, SCRAPE, json=[RECORD])

    made = runner.make_run_with_retry(page_run(), "the-key")

    assert (made["status"], made["attempts"]) == (PASS, 2)
    assert "HTTP 503" in made["first_attempt"]


@responses.activate
def test_a_run_at_fault_is_not_made_again(recording, monkeypatch):
    from langchain_brightdata import _utilities

    responses.add(responses.POST, SCRAPE, json=[RECORD])
    monkeypatch.setattr(
        _utilities, "FETCH_FIELDS", dict(_utilities.FETCH_FIELDS, markdown="html2text")
    )

    made = runner.make_run_with_retry(page_run(), "the-key")

    assert (made["status"], made["attempts"]) == (OURS, 1)
    assert len(responses.calls) == 1


@responses.activate
def test_a_missing_key_is_refused_before_any_request(recording, monkeypatch):
    monkeypatch.delenv("BRIGHT_DATA_API_KEY", raising=False)
    run = page_run(case="no_key", expect="error", key=None, raises="BRIGHT_DATA_API_KEY")

    made = runner.make_run(run, "the-key")

    assert (made["status"], made["http"]) == (PASS, [])


def test_no_key_is_not_checked_and_makes_no_run(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv(runner.KEY_ENV, raising=False)
    monkeypatch.setattr(runner, "make_run", lambda *args: pytest.fail("a run was made"))

    assert runner.main(["--out", str(tmp_path)]) == 2
    assert "not checked" in capsys.readouterr().out
    assert "not checked" in (tmp_path / "summary.md").read_text("utf-8")


@pytest.fixture
def an_eval(monkeypatch, tmp_path):
    """main() with the live calls, the browser and the judge replaced: `start(statuses,
    verdict)` gives every run its rules status and every judged page that verdict."""

    def start(statuses, verdict="pass", arguments=()):
        runs = [page_run(case=f"case{n}.markdown", page=f"case{n}") for n in range(len(statuses))]
        made = iter(statuses)
        asked = []

        def judge(made_runs, work, reference, at_once):
            asked.extend(n for n, run in enumerate(made_runs) if grading.needs_judge(run))
            if verdict is None:
                return {}
            return {str(n): {"verdict": verdict, "reason": "Because the-key."} for n in asked}

        monkeypatch.setenv(runner.KEY_ENV, "the-key")
        monkeypatch.setattr(runner, "load_runs", lambda only: runs)
        monkeypatch.setattr(
            runner,
            "make_run_with_retry",
            lambda run, key: dict(
                run,
                status=next(made),
                why="it held the-key",
                attempts=1,
                secs=1.0,
                http=[],
                output="the page",
            ),
        )
        monkeypatch.setattr(runner, "capture_references", lambda work: None)
        monkeypatch.setattr(runner, "ask_judge", judge)
        code = runner.main(["--out", str(tmp_path), "--workers", "1", *arguments])
        saved = (tmp_path / "results.json").read_text("utf-8")
        return code, json.loads(saved), saved + (tmp_path / "summary.md").read_text("utf-8"), asked

    return start


@pytest.mark.parametrize(
    "statuses, code",
    [([PASS], 0), ([PASS, OURS], 1), ([PASS, CONTENT], 1), ([NO_PAGE], 2)],
    ids=["pass", "the tool at fault", "a case below the bar", "not checked"],
)
def test_the_exit_code_follows_the_verdict(an_eval, statuses, code):
    got, results, _, _ = an_eval(statuses)

    assert got == code
    assert results["summary"]["runs"] == len(statuses)


def test_only_pages_that_passed_the_rules_go_to_the_judge(an_eval):
    _, _, _, asked = an_eval([PASS, CONTENT, NO_PAGE, PASS])

    assert asked == [0, 3]


def test_a_page_the_judge_fails_stops_the_release(an_eval):
    code, results, _, _ = an_eval([PASS, PASS], verdict="fail")

    assert code == 1
    assert [run["status"] for run in results["runs"]] == [CONTENT, CONTENT]
    assert [run["rule_status"] for run in results["runs"]] == [PASS, PASS]
    assert results["runs"][0]["judge"]["verdict"] == "fail"


@pytest.mark.parametrize("verdict", [None, "cant_decide", "judge_error"])
def test_a_judge_that_gives_no_verdict_is_not_checked(an_eval, verdict):
    code, results, _, _ = an_eval([PASS, PASS], verdict=verdict)

    assert code == 2
    assert results["summary"]["left_open"] == ["case0.markdown", "case1.markdown"]


def test_without_the_judge_the_eval_never_passes(an_eval, monkeypatch):
    monkeypatch.setattr(runner, "save_replies", lambda *args: pytest.fail("a reply was saved"))

    code, _, text, asked = an_eval([PASS, PASS], arguments=["--no-judge"])

    assert (code, asked) == (2, [])
    assert "The content judge was skipped" in text


def test_what_main_saves_holds_no_key(an_eval):
    _, _, text, _ = an_eval([PASS, OURS, CONTENT], verdict="fail")

    assert "the-key" not in text
    assert "<key>" in text


def test_the_judge_gets_the_pages_and_never_the_key(monkeypatch, tmp_path):
    made = [
        dict(page_run(page="plain"), status=PASS, output="page with the-key"),
        dict(page_run(page="plain"), status=CONTENT, output="another page"),
        dict(page_run(case="bad_key", expect="error"), status=PASS, output="an error"),
    ]
    seen = {}

    def node(script, arguments, limit):
        seen["script"] = script
        seen["items"] = json.loads(Path(arguments[0]).read_text("utf-8"))
        Path(arguments[1]).write_text(json.dumps({"0": {"verdict": "pass"}}), "utf-8")
        return True

    monkeypatch.setattr(runner, "_node", node)
    monkeypatch.setenv("BRIGHT_DATA_API_KEY", "the-key")
    monkeypatch.setenv(runner.KEY_ENV, "the-key")
    runner.save_replies(made, tmp_path, "the-key")

    verdicts = runner.ask_judge(made, tmp_path, tmp_path / "reference", 2)

    assert verdicts == {"0": {"verdict": "pass"}}
    assert seen["script"] == runner.JUDGE and runner.JUDGE.is_file()
    assert [item["id"] for item in seen["items"]] == ["0"]
    assert Path(seen["items"][0]["reply_path"]).read_text("utf-8") == "page with <key>"
    assert seen["items"][0]["reference_path"].endswith("plain.txt")
    assert "reply_file" not in made[1] and "reply_file" not in made[2]
    assert not [name for name in runner._without_keys() if name.startswith("BRIGHT")]


def test_a_judge_that_cannot_run_gives_no_verdicts(monkeypatch, tmp_path):
    made = [dict(page_run(page="plain"), status=PASS, output="a page")]
    runner.save_replies(made, tmp_path, "the-key")

    monkeypatch.setattr(runner, "_node", lambda *args: False)
    assert runner.ask_judge(made, tmp_path, None, 1) == {}

    monkeypatch.setattr(runner, "_node", lambda *args: True)  # ran, and wrote nothing
    assert runner.ask_judge(made, tmp_path, None, 1) == {}


def test_a_missing_program_is_not_a_crash(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("node")

    monkeypatch.setattr(runner.subprocess, "run", missing)

    assert runner._node(runner.JUDGE, [], 5) is False


def test_what_is_saved_holds_no_key_and_no_customer_id():
    made = dict(
        page_run(),
        status=OURS,
        why="the error holds the-key and hl_0123abcd",
        attempts=1,
        secs=1.0,
        raised="Boom: the-key",
        output="page for hl_0123abcd, key the-key",
        http=[dict(reply(401, "no the-key for hl_0123abcd"), secs=0.1)],
    )

    saved = json.dumps(runner._shown(made, "the-key"))

    assert "the-key" not in saved
    assert "hl_0123abcd" not in saved


def test_the_cases_are_safe_to_publish_and_well_formed():
    text = Path(runner.CASES).read_text("utf-8")
    cases = json.loads(text)
    runs = runner.load_runs()

    assert "linkedin.com" not in text and "Users" not in text
    assert sorted(cases["formats"]) == sorted(grading.FIELDS)
    assert sum(run["expect"] == "page" for run in runs) >= 30
    assert {run["expect"] for run in runs} == {"page", "error", "either"}
    assert all(run["mode"] in ("invoke", "ainvoke", "created") for run in runs)
    assert all(run["must_contain"] for run in runs if run["expect"] == "page")


def test_every_page_case_is_made_an_odd_number_of_times_in_every_way():
    cases = json.loads(Path(runner.CASES).read_text("utf-8"))
    runs = runner.load_runs()
    per_case = {}
    for run in runs:
        if run["expect"] == "page":
            per_case.setdefault(run["case"], []).append(run["mode"])

    assert len(cases["page_modes"]) % 2 == 1  # most of the runs is then never a tie
    assert {"invoke", "ainvoke", "created"} <= set(cases["page_modes"])
    assert all(modes == cases["page_modes"] for modes in per_case.values())
    assert len(per_case) == len(cases["pages"]) * len(cases["formats"])


def test_every_known_fail_is_a_real_case_with_a_reason():
    cases = json.loads(Path(runner.CASES).read_text("utf-8"))
    names = {run["case"] for run in runner.load_runs()}

    assert cases["known_fails"]
    assert set(cases["known_fails"]) <= names
    assert all(reason.strip() for reason in cases["known_fails"].values())


def test_the_report_names_what_blocks_and_what_does_not():
    results = passing(2) + case("a.html", *[CONTENT] * 5) + case("js.text", *[CONTENT] * 5)
    known = {"js.text": "The Fetch API does not run JavaScript."}
    summary = decide(results, known)
    shown = [dict(run, mode="invoke", secs=1.0) for run in results]

    text = runner.report(shown, summary, known)

    assert text.startswith("## BrightDataWebFetch eval: fail")
    below, listed = text.index("### Cases below the bar"), text.index("### Known fails")
    assert below < text.index("| a.html | 0 of 5 |") < listed
    assert listed < text.index("| js.text | 0 of 5 | The Fetch API does not run JavaScript. |")
