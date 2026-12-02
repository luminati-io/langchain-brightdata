"""The BrightDataSERP eval's own rules, checked offline.

The eval runs against the live API (`evals/search/run.py`). These tests pin how it
decides: what counts as the tool's fault, what counts as Bright Data's, when a case
passes, and that a run that was not made is never a pass. Every run here is made by hand.
"""

import json

import pytest
import responses

from evals.search import grade as grading
from evals.search import run as runner
from evals.search.grade import (
    FAIL,
    NOT_CHECKED,
    OURS,
    PASS,
    SERVICE,
    UNDECIDED,
    case_decided,
    case_status,
    decide,
    grade,
    judged,
    request_fault,
)

QUERY = "python programming language"
REQUEST = "https://api.brightdata.com/request"
GOOGLE = "https://www.google.com/search?q=python%20programming%20language"
BING = "https://www.bing.com/search?q=python%20programming%20language"
EXPECT = dict(runner.EXPECT)
CAPTCHA = {
    "x-brd-error": "redirect location was rejected",
    "x-brd-error-code": "captcha",
    "x-brd-status-code": "502",
}
CAPTCHA_ERROR = (
    f'Google search for "{QUERY}" failed after 2 tries (Bright Data replied: HTTP 502: '
    "redirect location was rejected [captcha]). You can search again after 15 seconds."
)


def results(count=3, **general):
    """A parsed reply as Bright Data sends it, cut to what the grader reads."""
    top = {
        "search_engine": "google",
        "country_code": "US",
        "language": "en",
        "search_type": "text",
        "mobile": False,
    }
    top.update(general)
    organic = [
        {
            "title": f"Python page {number}",
            "link": f"https://www.python.org/{number}",
            "description": "The home of the Python language.",
        }
        for number in range(count)
    ]
    return {"general": top, "input": {"request_id": "hl_0a1b2c3d_xyz"}, "organic": organic}


def sent(url=GOOGLE + "&gl=us&hl=en&brd_json=1", **more):
    return dict({"zone": "serp", "url": url, "format": "raw"}, **more)


def search(body="", status=200, headers=None, request=None):
    if not isinstance(body, str):
        body = json.dumps(body)
    return {
        "method": "POST",
        "path": "/request",
        "sent": request or sent(),
        "status": status,
        "headers": headers or {},
        "body": body,
    }


def no_reply(timeout=True):
    return {
        "method": "POST",
        "path": "/request",
        "sent": sent(),
        "status": None,
        "exception": "ReadTimeout" if timeout else "ConnectionError",
        "timeout": timeout,
    }


def a_run(output, http, **changes):
    run = {
        "case": "google_web",
        "trial": 1,
        "trials": 3,
        "need": 2,
        "mode": "invoke",
        "outcome": "results",
        "query": QUERY,
        "input": {},
        "settings": {},
        "expect": dict(EXPECT),
        "min_results": 3,
        "output": output,
        "raised": None,
        "secs": 4.0,
        "http": http,
    }
    expect = {name: changes.pop(name) for name in list(changes) if name in EXPECT}
    run["expect"].update(expect)
    run.update(changes)
    return run


def good(reply=None, **changes):
    """A run where the tool returned Bright Data's reply to the character."""
    body = json.dumps(results() if reply is None else reply)
    return a_run(body, [search(body, request=changes.pop("request", None))], **changes)


def status(run):
    return grade(run)["status"]


def refusal(output, http=(), raised=None, names=("device_type", "tablet")):
    return a_run(output, list(http), raised=raised, outcome="refused", names=list(names))


# ---- results arrived ----


def test_the_reply_as_bright_data_sent_it_passes():
    graded = grade(good())

    assert graded["status"] == PASS
    assert graded["seen"]["results"] == 3 and graded["seen"]["share"] == 1.0


def test_a_reply_that_differs_from_bright_datas_is_the_tools_fault():
    body = json.dumps(results())

    assert status(a_run(body + " ", [search(body)])) == OURS
    assert status(a_run(json.dumps(results(count=4)), [search(body)])) == OURS


def test_an_error_when_results_arrived_is_the_tools_fault():
    assert status(a_run(CAPTCHA_ERROR, [search(results())])) == OURS


def test_an_exception_that_reaches_the_caller_is_the_tools_fault():
    assert status(a_run(None, [search(results())], raised="KeyError: 'general'")) == OURS


def test_nothing_returned_or_an_answer_without_a_request_is_the_tools_fault():
    assert status(a_run("", [search(results())])) == OURS
    assert status(a_run(json.dumps(results()), [])) == OURS


# ---- the request the tool sent ----


def test_a_query_parameter_that_is_not_documented_is_the_tools_fault():
    run = good(request=sent(GOOGLE + "&gl=us&hl=en&brd_json=1&num=20"))

    assert status(run) == OURS
    assert "num" in grade(run)["why"]


@pytest.mark.parametrize(
    "request_body",
    [
        sent(data_format="markdown"),
        sent(format="json"),
        sent(country="us"),
        sent(url=GOOGLE.replace("https", "http") + "&gl=us&hl=en&brd_json=1"),
        sent(url=GOOGLE.replace("python", "pyton") + "&gl=us&hl=en&brd_json=1"),
        sent(url=GOOGLE + "&gl=de&hl=en&brd_json=1"),
        sent(url=GOOGLE + "&gl=us&hl=en"),
        sent(url=GOOGLE + "&gl=us&gl=us&hl=en&brd_json=1"),
        sent(url=BING + "&cc=us&setLang=en&brd_json=1"),
    ],
)
def test_a_request_that_is_not_the_documented_one_is_the_tools_fault(request_body):
    assert status(good(request=request_body)) == OURS


@pytest.mark.parametrize(
    "kind, right, wrong",
    [
        ("isch", "udm=2", "tbm=isch"),
        ("shop", "udm=28", "tbm=shop"),
        ("nws", "tbm=nws", "udm=12"),
        ("jobs", "ibp=htl;jobs", "udm=8"),
    ],
)
def test_each_search_type_has_one_documented_parameter(kind, right, wrong):
    run = a_run("", [], type=kind)
    base = GOOGLE + "&gl=us&hl=en&brd_json=1&"

    assert request_fault(sent(base + right), run) is None
    assert request_fault(sent(base + wrong), run)
    assert request_fault(sent(base[:-1]), run)


@pytest.mark.parametrize("device, value", [("mobile", "1"), ("ios", "ios"), ("android", "android")])
def test_each_device_has_one_documented_value(device, value):
    run = a_run("", [], device=device)
    base = GOOGLE + "&gl=us&hl=en&brd_json=1"

    assert request_fault(sent(f"{base}&brd_mobile={value}"), run) is None
    assert request_fault(sent(f"{base}&brd_mobile=tablet"), run)
    assert request_fault(sent(base), run)
    assert request_fault(sent(f"{base}&brd_mobile={value}"), a_run("", []))


def test_bing_has_its_own_names_and_a_country_in_the_body():
    run = a_run("", [], engine="bing", country="de")
    url = BING + "&cc=de&setLang=en&brd_json=1"

    assert request_fault(sent(url, country="de"), run) is None
    assert request_fault(sent(url), run)
    assert request_fault(sent(url, country="us"), run)
    assert request_fault(sent(BING + "&gl=de&hl=en&brd_json=1", country="de"), run)


def test_the_search_is_sent_at_most_twice_and_only_after_a_failure():
    body = json.dumps(results())
    failed = search(headers=CAPTCHA)

    assert status(a_run(body, [failed, search(body)])) == PASS
    assert status(a_run(body, [search(body), search(body)])) == OURS
    assert status(a_run(body, [failed, failed, search(body)])) == OURS


def test_a_request_to_another_address_is_the_tools_fault():
    body = json.dumps(results())
    other = dict(search(body), path="/zone")

    assert status(a_run(body, [search(body), other])) == OURS


# ---- inputs the tool must refuse ----


def test_a_clear_refusal_before_any_request_passes():
    said = 'device_type must be "mobile", "ios" or "android". Got "tablet".'

    assert status(refusal(said)) == PASS
    assert status(refusal(None, raised=f"ValueError: {said}")) == PASS


def test_a_request_for_an_input_that_must_be_refused_is_the_tools_fault():
    assert status(refusal(json.dumps(results()), [search(results())])) == OURS


def test_a_refusal_that_does_not_name_the_problem_is_the_tools_fault():
    assert status(refusal("Something went wrong.")) == OURS
    assert status(refusal("device_type is wrong.")) == OURS
    assert status(refusal("")) == OURS


# ---- Bright Data failed, and the tool said so ----


def test_a_clear_error_for_a_captcha_is_a_service_fail_not_a_tool_fault():
    graded = grade(a_run(CAPTCHA_ERROR, [search(headers=CAPTCHA), search(headers=CAPTCHA)]))

    assert graded["status"] == SERVICE
    assert "captcha" in graded["why"]


@pytest.mark.parametrize(
    "output",
    [
        "Error performing search.",
        f'Google search for "{QUERY}" failed (Bright Data replied: HTTP 200).',
        CAPTCHA_ERROR.replace(" [captcha]", ""),
        CAPTCHA_ERROR.replace("redirect location was rejected", "blocked"),
    ],
)
def test_an_error_that_leaves_out_what_bright_data_said_is_the_tools_fault(output):
    assert status(a_run(output, [search(headers=CAPTCHA)])) == OURS


def test_a_failed_reply_returned_as_a_success_is_the_tools_fault():
    body = "This target URL isn't supported with SERP API"
    headers = {"x-brd-error-code": "wrong_api", "x-brd-error": body, "x-brd-status-code": "400"}

    assert status(a_run(body, [search(body, headers=headers)])) == OURS


def test_a_page_with_no_results_in_it_must_come_back_as_a_clear_error():
    frame = {"general": {"search_engine": "google"}, "input": {}, "navigation": []}
    http = [search(frame, request=sent(GOOGLE + "&gl=us&hl=en&brd_json=1&ibp=htl;jobs"))]
    said = f'Google returned a page with no results in it for "{QUERY}". Try other words.'

    assert status(a_run(said, http, type="jobs")) == SERVICE
    assert status(a_run(json.dumps(frame), http, type="jobs")) == OURS
    assert status(a_run("Search failed.", http, type="jobs")) == OURS


def test_an_empty_reply_must_come_back_as_a_clear_error():
    said = f'Google search for "{QUERY}" failed and was not retried (Bright Data replied: '
    said += "HTTP 200 with an empty reply)."

    assert status(a_run(said, [search("")])) == SERVICE
    assert status(a_run("No luck.", [search("")])) == OURS


def test_no_reply_is_a_service_fail_when_the_error_says_so():
    said = "The search got no reply from Bright Data in 120 seconds. Try the search again."

    assert status(a_run(said, [no_reply()])) == SERVICE
    assert status(a_run("The search failed.", [no_reply()])) == OURS


def test_a_wrong_key_passes_with_one_request_and_bright_datas_words():
    said = f'Google search for "{QUERY}" failed and was not retried (Bright Data replied: '
    said += "HTTP 401: Invalid token)."
    reply = search("Invalid token", status=401)
    run = a_run(said, [reply], outcome="error", posts=1)

    assert status(run) == PASS
    assert status(dict(run, output="The search failed with HTTP 401.")) == OURS
    assert status(dict(run, http=[reply, reply])) == OURS
    assert status(dict(good(), outcome="error")) == SERVICE


# ---- the results are not what the case expects ----


def test_a_reply_that_is_not_json_is_a_service_fail():
    page = "<html><body>python</body></html>"

    assert status(a_run(page, [search(page)])) == SERVICE


@pytest.mark.parametrize(
    "general, expect, wanted",
    [
        ({"search_engine": "bing"}, {}, SERVICE),
        ({"country_code": "DE"}, {}, SERVICE),
        ({"country_code": "DE"}, {"country": "de"}, PASS),
        ({"country_code": None}, {"country": "de"}, PASS),
        ({"language": "de"}, {}, SERVICE),
        ({"language": "iw"}, {"language": "he"}, PASS),
        ({"language": "pt"}, {"language": "pt-BR"}, PASS),
        ({"language": "pt-BR"}, {"language": "pt-BR"}, PASS),
        ({"search_type": "news"}, {}, SERVICE),
        ({"search_type": "sport"}, {}, PASS),
        ({"mobile": True}, {}, SERVICE),
        ({"mobile": True}, {"device": "ios"}, PASS),
        ({"mobile": False}, {"device": "android"}, SERVICE),
    ],
)
def test_the_reply_has_to_name_what_was_asked(general, expect, wanted):
    params = "&gl={}&hl={}&brd_json=1".format(
        expect.get("country", "us"), expect.get("language", "en")
    )
    if expect.get("device"):
        params += "&brd_mobile=" + grading.DEVICE_PARAMS[expect["device"]]

    assert status(good(results(**general), request=sent(GOOGLE + params), **expect)) == wanted


def test_on_bing_the_language_is_not_checked_and_the_country_is():
    request = sent(BING + "&cc=de&setLang=de&brd_json=1", country="de")
    asked = {"engine": "bing", "country": "de", "language": "de", "request": request}
    reply = {"search_engine": "bing", "language": "en", "country_code": "DE"}

    assert status(good(results(**reply), **asked)) == PASS
    assert status(good(results(**dict(reply, country_code="US")), **asked)) == SERVICE


@pytest.mark.parametrize(
    "kind, label, name, wanted",
    [
        ("nws", "news", "news", PASS),
        ("nws", "text", "news", SERVICE),
        ("isch", "images", "images", PASS),
        ("shop", "shopping", "shopping", PASS),
        ("shop", "shopping", "organic", SERVICE),
        ("jobs", "jobs", "jobs", PASS),
    ],
)
def test_each_search_type_has_its_label_and_its_list(kind, label, name, wanted):
    reply = results(search_type=label)
    reply[name] = reply.pop("organic")
    request = sent(GOOGLE + "&gl=us&hl=en&brd_json=1&" + "=".join(grading.TYPE_PARAMS[kind]))

    assert status(good(reply, type=kind, request=request)) == wanted


def test_jobs_keep_their_list_one_level_down():
    reply = results(search_type="jobs")
    reply["jobs"] = {"items": reply.pop("organic")}
    request = sent(GOOGLE + "&gl=us&hl=en&brd_json=1&ibp=htl;jobs")

    assert grade(good(reply, type="jobs", request=request))["seen"]["results"] == 3
    reply["jobs"] = {"items": []}
    assert status(good(reply, type="jobs", request=request)) == SERVICE


def test_too_few_results_is_a_service_fail():
    assert status(good(results(count=2))) == SERVICE
    assert status(good(results(count=2), min_results=2)) == PASS


@pytest.mark.parametrize("change", [{"title": ""}, {"link": None}, {"link": "/search?q=x"}])
def test_every_result_needs_a_title_and_a_web_link(change):
    reply = results(count=4)
    reply["organic"][1].update(change)

    assert status(good(reply)) == SERVICE


def test_the_share_of_results_with_the_querys_words_is_recorded():
    reply = results(count=4)
    for item in reply["organic"][:3]:
        item.update(title="Cooking pasta", description="A recipe.")
    graded = grade(good(reply))

    assert graded["status"] == PASS
    assert graded["seen"]["share"] == 0.25


def test_results_with_no_word_of_the_query_are_a_service_fail():
    reply = results()
    for item in reply["organic"]:
        item.update(title="Cooking pasta", description="A recipe.")

    assert status(good(reply)) == SERVICE


def test_small_words_do_not_count_as_words_of_the_query():
    assert grading.words("How to tie a bowline knot") == ["tie", "bowline", "knot"]
    assert grading.words("東京 天気") == ["東京", "天気"]


def test_the_expected_text_has_to_be_in_the_results():
    assert status(good(expect_text="python.org")) == PASS
    assert status(good(expect_text="Python.org")) == PASS
    assert status(good(expect_text="ruby-lang.org")) == SERVICE


def test_raw_html_passes_when_it_is_a_whole_page():
    page = "<!doctype html><html><body>Python programming</body></html>\n"
    request = sent(GOOGLE + "&gl=us&hl=en")

    assert status(a_run(page, [search(page, request=request)], parse=False)) == PASS
    cut = page[:-9]
    assert status(a_run(cut, [search(cut, request=request)], parse=False)) == SERVICE
    other = "<html><body>Cooking pasta</body></html>"
    assert status(a_run(other, [search(other, request=request)], parse=False)) == SERVICE
    assert status(a_run(page, [search(page)], parse=False)) == OURS


# ---- the judge ----


def test_only_parsed_results_that_passed_the_rules_go_to_a_judge():
    passed = dict(good(), status=PASS, why="")

    assert grading.needs_judge(passed)
    assert not grading.needs_judge(dict(passed, status=SERVICE))
    assert not grading.needs_judge(dict(passed, outcome="refused"))
    assert not grading.needs_judge(dict(passed, expect=dict(EXPECT, parse=False)))


@pytest.mark.parametrize(
    "answer, wanted",
    [
        ({"verdict": "pass", "reason": "on topic"}, PASS),
        ({"verdict": "fail", "reason": "about snakes"}, SERVICE),
        ({"verdict": "cant_decide", "reason": "mixed"}, UNDECIDED),
        ({"verdict": "maybe"}, UNDECIDED),
        (None, UNDECIDED),
    ],
)
def test_a_judges_answer_sets_the_final_status(answer, wanted):
    run = dict(good(), status=PASS, why="as sent")

    assert judged(run, answer)["status"] == wanted
    assert judged(dict(run, status=SERVICE), answer)["status"] == SERVICE


# ---- cases and the whole eval ----


def done(case, *statuses, **more):
    """The runs of one case, each with its final status."""
    base = {"case": case, "outcome": "results", "trials": 3, "need": 2, "why": "", "seen": {}}
    base.update(more)
    return [dict(base, status=name, why=f"{case} {name}") for name in statuses]


@pytest.mark.parametrize(
    "statuses, wanted",
    [
        ((PASS, PASS), PASS),
        ((PASS, SERVICE, PASS), PASS),
        ((SERVICE, PASS, SERVICE), FAIL),
        ((SERVICE, SERVICE), FAIL),
        ((PASS, SERVICE), NOT_CHECKED),
        ((PASS, SERVICE, UNDECIDED), NOT_CHECKED),
        ((PASS, SERVICE, NOT_CHECKED), NOT_CHECKED),
    ],
)
def test_a_case_passes_when_two_of_its_three_runs_pass(statuses, wanted):
    assert case_status(done("a", *statuses)) == wanted


def test_a_case_stops_as_soon_as_its_result_is_decided():
    assert case_decided(done("a", PASS, PASS), need=2, trials=3)
    assert case_decided(done("a", SERVICE, SERVICE), need=2, trials=3)
    assert not case_decided(done("a", PASS, SERVICE), need=2, trials=3)
    assert not case_decided([], need=1, trials=1)


def test_one_tool_fault_fails_the_eval():
    summary = decide(done("a", PASS, PASS) + done("b", PASS, OURS, PASS))

    assert summary["verdict"] == "fail"
    assert summary["tool_faults"] == 1


def test_a_search_case_the_service_failed_lowers_the_score_and_the_score_decides():
    # The service fails at a rate, so one missed search case does not fail the eval by
    # itself. The threshold does.
    runs = done("a", PASS, PASS) + done("shop", SERVICE, SERVICE)

    over = decide(runs, threshold=0.5)
    assert over["verdict"] == "pass"
    assert over["failed"] == ["shop"] and "shop" in over["why"]
    assert over["score"] == 0.5
    under = decide(runs, threshold=0.6)
    assert under["verdict"] == "fail" and "under the 60%" in under["why"]
    known = decide(runs, {"shop": "captcha half the time"}, threshold=0.5)
    assert known["verdict"] == "pass" and known["failed"] == []


def test_a_tool_check_that_fails_fails_the_eval_whatever_the_score():
    check = done("tablet", SERVICE, outcome="refused", trials=1, need=1)
    summary = decide(done("a", PASS, PASS) + check, threshold=0.5)

    assert summary["score"] == 1.0
    assert summary["verdict"] == "fail" and "tablet" in summary["why"]


def test_a_known_fail_that_passes_is_reported():
    summary = decide(done("shop", PASS, PASS), {"shop": "captcha half the time"})

    assert summary["verdict"] == "pass"
    assert summary["known_fails_that_pass"] == ["shop"]


def test_a_score_under_the_threshold_fails_the_eval():
    runs = done("a", PASS, PASS) + done("shop", SERVICE, SERVICE)

    assert decide(runs, {"shop": ""}, threshold=0.5)["verdict"] == "pass"
    assert decide(runs, {"shop": ""}, threshold=0.6)["verdict"] == "fail"


def test_a_run_that_was_not_made_is_never_a_pass():
    assert decide([])["verdict"] == "not checked"
    assert decide(done("a", NOT_CHECKED))["verdict"] == "not checked"
    summary = decide(done("a", PASS, PASS) + done("b", PASS, NOT_CHECKED))
    assert summary["verdict"] == "not checked"
    assert summary["left_open"] == ["b"]
    assert summary["cases_passed"] == 1 and summary["runs"] == 3


def test_tool_checks_are_not_in_the_service_score():
    refused = done("no_key", PASS, outcome="refused", trials=1, need=1)
    summary = decide(done("a", PASS, PASS) + done("b", SERVICE, SERVICE) + refused, {"b": ""})

    assert summary["search_cases"] == 2
    assert summary["score"] == 0.5


# ---- the runner ----


def test_every_case_is_whole_and_no_query_is_sent_twice():
    cases = runner.load_cases()
    ids = [case["id"] for case in cases]
    queries = [query for case in cases if case["outcome"] == "results" for query in case["queries"]]

    assert len(ids) == len(set(ids))
    # Bright Data blocks a query for 60 seconds after it fails.
    assert len(queries) == len(set(query.lower() for query in queries))
    for case in cases:
        assert case["need"] <= case["trials"]
        if case["outcome"] == "results":
            assert set(case["expect"]) == set(EXPECT) and case["min_results"] >= 1
            assert len(case["queries"]) >= case["trials"]
        if case["outcome"] == "refused":
            assert case["names"] and case["trials"] == 1
    file = runner.load_file()
    assert set(file["known_fails"]) <= set(ids)
    assert 0.0 <= file["threshold"] <= 1.0


def test_only_picks_cases_by_id_and_each_trial_has_its_own_words():
    cases = runner.load_cases("google_web_fact, bad_key")
    first, second = (runner.trial_run(cases[0], number, 3, 2) for number in (0, 1))

    assert [case["id"] for case in cases] == ["google_web_fact", "bad_key"]
    assert first["query"] != second["query"]
    assert (first["expect_text"], second["expect_text"]) == ("darwin", "canberra")
    assert runner.trial_run(cases[1], 0, 1, 1)["key"] == "wrong-key"


def fake_runs(monkeypatch, statuses, posts=1):
    """Make runs end with these statuses, in order, without calling the tool."""
    left = list(statuses)

    def make_run(run, key):
        http = [search(results())] * posts
        return dict(run, output="", raised=None, secs=1, http=http, status=left.pop(0), why="")

    monkeypatch.setattr(runner, "make_run", make_run)
    monkeypatch.setattr(runner, "wait_for_query", lambda query: None)


@pytest.mark.parametrize(
    "statuses, made",
    [([PASS, PASS], 2), ([SERVICE, SERVICE], 2), ([PASS, SERVICE, PASS], 3)],
)
def test_the_runner_stops_a_case_when_it_is_decided(monkeypatch, statuses, made):
    fake_runs(monkeypatch, statuses)
    case = runner.load_cases("google_web_fact")[0]

    assert len(runner.run_case(case, "key", None, 100)) == made


def test_a_run_the_request_limit_cuts_off_is_not_checked(monkeypatch):
    fake_runs(monkeypatch, [PASS], posts=2)
    case = runner.load_cases("google_web_fact")[0]
    runs = runner.run_case(case, "key", None, 3)

    assert [run["status"] for run in runs] == [PASS, NOT_CHECKED, NOT_CHECKED]
    assert decide(runs)["verdict"] == "not checked"


def test_words_that_failed_wait_before_they_are_sent_again(monkeypatch):
    slept = []
    monkeypatch.setattr(runner.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(runner.time, "sleep", slept.append)
    monkeypatch.setitem(runner._FAILED_AT, "running shoes", 990.0)

    runner.wait_for_query("Running Shoes")
    runner.wait_for_query("office chair")

    assert slept == [60.0]


def test_scrub_removes_the_key_and_customer_ids():
    text = "Bearer secret-key-1 for hl_0a1b2c3d in zone serp"

    assert runner.scrub(text, "secret-key-1") == "Bearer <key> for hl_<id> in zone serp"


@pytest.fixture
def recording(monkeypatch):
    monkeypatch.setattr("requests.post", runner._recording_post)


@responses.activate
def test_a_made_run_is_graded_saved_without_secrets_and_graded_again(recording, tmp_path):
    body = json.dumps(results(count=5))
    responses.add(responses.POST, REQUEST, body=body, headers={"x-brd-test": "the-key"})
    case = runner.load_cases("google_web_product")[0]
    case["queries"] = [QUERY]

    made = runner.make_run(runner.trial_run(case, 0, 3, 2), "the-key")
    kept = runner.saved(made, "the-key", tmp_path)

    assert made["status"] == PASS, made["why"]
    assert made["http"][0]["sent"]["url"] == GOOGLE + "&gl=us&hl=en&brd_json=1"
    assert responses.calls[0].request.headers["Authorization"] == "Bearer the-key"
    written = json.dumps(kept) + (tmp_path / "replies" / kept["output_file"]).read_text("utf-8")
    assert "the-key" not in written and "hl_0a1b2c3d" not in written
    assert kept["http"][0]["body_sha256"] == grading.sha256(body) == kept["output_sha256"]
    (tmp_path / "runs.jsonl").write_text(json.dumps(kept) + "\n", encoding="utf-8")
    again = runner.load_saved(tmp_path)
    assert again[0]["status"] == PASS and again[0]["seen"]["results"] == 5


@responses.activate
def test_a_wrong_key_is_one_request_and_a_clear_error(recording):
    responses.add(responses.POST, REQUEST, body="Invalid token", status=401)

    made = runner.make_run(runner.trial_run(runner.load_cases("bad_key")[0], 0, 1, 1), "the-key")

    assert made["status"] == PASS, made["why"]
    assert responses.calls[0].request.headers["Authorization"] == "Bearer wrong-key"
    assert runner.saved(made, "the-key")["key"] == "a wrong key"


@responses.activate
def test_every_refusal_case_is_refused_before_any_request(recording, monkeypatch):
    monkeypatch.delenv("BRIGHT_DATA_API_KEY", raising=False)
    refusals = [case for case in runner.load_cases() if case["outcome"] == "refused"]

    for case in refusals:
        made = runner.make_run(runner.trial_run(case, 0, 1, 1), "the-key")
        assert made["status"] == PASS, f"{case['id']}: {made['why']}"
    assert len(refusals) == 8 and len(responses.calls) == 0


def test_no_key_is_not_checked_and_makes_no_run(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("BRIGHT_DATA_API_KEY", raising=False)

    assert runner.main(["--out", str(tmp_path)]) == 2
    assert "not checked" in (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert not (tmp_path / "results.json").exists()


def test_the_report_leads_with_the_score_and_the_tool_faults():
    runs = done("a", PASS, PASS) + done("shop", SERVICE, SERVICE) + done("b", OURS, PASS, PASS)
    runs = [dict(run, query=QUERY, secs=3, http=[search()]) for run in runs]
    text = runner.report(runs, decide(runs, {"shop": "captcha"}), {"shop": "captcha"})

    assert text.startswith("## BrightDataSERP eval: fail\n\n**Score 67%** (needs 0%): 2 of 3")
    assert "No threshold applies to this run" in text
    assert "**Tool faults: 1** (must be 0)." in text
    assert "No judge: every run was graded by code only." in text
    assert "| shop | 0 of 2 | captcha |" in text
    assert "| Requests sent | 7 |" in text
    assert "No judge" not in runner.report(runs, decide(runs), judge_used=True)
