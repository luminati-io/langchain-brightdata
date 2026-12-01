"""Grades recorded BrightDataSERP runs. No network and no clock: only the records.

A run is one call of the tool, with every request it sent and every reply Bright Data
gave. The grader works out from those what the tool had to send and to return, and
compares. It measures two things.

1. Tool faults. There must be none. A run is the tool's fault ("ours") when:
   - it sent a query parameter or a body key that is not the documented one for the engine;
   - it sent a request for an input it had to refuse first;
   - its error text is not clear (it leaves out what was wrong, or what Bright Data said);
   - it returned a success that is not what Bright Data sent, or another reply's text;
   - it returned a reply with no results in it (empty, or the page's frame only) as a success.

2. The service score: search cases passed / search cases. A run passes when the reply is
   JSON (for parse_results=False: HTML that ends with </html>), names the engine, the
   country, the language, the search type and the device that were asked, holds at least
   `min_results` results that each have a title and an http(s) link, holds the query's
   words in at least one result, and holds the case's `expect_text` when it has one.
   A clear error that Bright Data caused (captcha, 429, timeout, empty page) is a
   service fail for that run, never a tool fault.

Each run gets one status:

- "pass": the tool did its job and the reply is what the case expects.
- "ours": a tool fault. One such run fails the eval.
- "service": the tool did its job, and Bright Data's reply is not what the case expects.
- "undecided": the judge was asked about the run and gave no verdict.
- "not_checked": the run was not made. It is never counted as a pass.

The rule for the flaky service, measured 2026-12-01: Google shopping is blocked by a
captcha about half the time, Google jobs is sometimes empty, and Bing follows the country
about 4 times in 5 and ignores the language. So one run says little. A case is run up to
`trials` times (3), each time with other query words, because Bright Data blocks a query
for 60 seconds after it fails. The case passes when at least `need` (2) of its runs pass.
The runner stops a case as soon as that is decided either way, to save paid calls.
On Bing the language is not checked at all, and the country only when the reply names one.

Rules set from the real replies of 2026-12-01: a web search does not have to be labelled
"text" (Google called a league table search "sport"), it only must not carry another
type's label; jobs results are in `jobs.items`; and a Bing page can hold as few as 3
results next to its ads, so the Bing cases need 3, the Google web cases 5.

The eval as a whole is "fail" when a run is the tool's fault, when a case that is not on
the known fails list in `cases.json` fails, or when the score is under the threshold. It
is "not checked" when nothing ran or a case is still open. It is "pass" otherwise.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlsplit

PASS, OURS, SERVICE, UNDECIDED, NOT_CHECKED = "pass", "ours", "service", "undecided", "not_checked"
STATUSES = (PASS, OURS, SERVICE, UNDECIDED, NOT_CHECKED)
FAIL = "fail"  # a case that cannot reach the passes it needs
VERDICT_PASS, VERDICT_FAIL, VERDICT_NOT_CHECKED = "pass", "fail", "not checked"

# What a case can expect from a call.
RESULTS, REFUSED, ERROR = "results", "refused", "error"

# The documented request: https://docs.brightdata.com/scraping-automation/serp-api
BODY_KEYS = {"zone", "url", "format", "country"}
# Engine -> its names for the country and the language.
LOCALE = {"google": ("gl", "hl"), "bing": ("cc", "setLang")}
# Google's parameter for each search type. Bing has none.
TYPE_PARAMS = {
    "isch": ("udm", "2"),
    "shop": ("udm", "28"),
    "nws": ("tbm", "nws"),
    "jobs": ("ibp", "htl;jobs"),
}
DEVICE_PARAMS = {"mobile": "1", "ios": "ios", "android": "android"}

# Search type -> how `general.search_type` starts in the reply, and the lists that hold
# the results, first one found. Taken from real replies of 2026-12-01: "image_output",
# "shopping", "news", "jobs". A web search is "text" most of the time, and Google also
# names it after a box on the page ("sport" for a league table), so a web search only
# must not carry another type's label. A jobs reply keeps its list in jobs.items.
TYPE_LABELS = {None: "text", "isch": "image", "shop": "shopping", "nws": "news", "jobs": "jobs"}
RESULT_LISTS = {
    None: ("organic",),
    "isch": ("images",),
    "shop": ("shopping",),
    "nws": ("news", "organic"),
    "jobs": ("jobs",),
}
# Where a result keeps its title, its link and its other text.
TITLE_KEYS = ("title",)
LINK_KEYS = ("link", "url")
TEXT_KEYS = ("title", "description", "snippet", "source", "company")
# The parts of a parsed reply that are the page's frame, not results.
PAGE_FRAME = {"general", "input", "navigation", "pagination"}
# Engines whose reply follows the language asked.
LANGUAGE_FOLLOWED = ("google",)
# Bright Data's reply is quoted up to this many characters in an error.
SAID_LIMIT = 600
# The tool may send the search once more after a reply that failed.
MAX_SEARCHES = 2
# Small words that say nothing about a query.
STOP_WORDS = frozenset(
    "a an and are at best by de do for from how i in is la le of on or que the to what "
    "who with".split()
)


def grade(run: Dict[str, Any]) -> Dict[str, Any]:
    """Return {"status", "why", "seen"} for one recorded run. "seen" holds what the reply
    showed: the number of results, the share of them with the query's words, and so on."""
    seen: Dict[str, Any] = {}
    status, why = _grade(run, seen)
    return {"status": status, "why": why, "seen": seen}


def _grade(run: Dict[str, Any], seen: Dict[str, Any]) -> Tuple[str, str]:
    http: List[Dict[str, Any]] = run.get("http") or []
    output, raised = run.get("output"), run.get("raised")
    outcome = run.get("outcome", RESULTS)

    # Inputs the tool must refuse before it sends anything.
    if outcome == REFUSED:
        if http:
            return OURS, "the tool sent a request for an input it had to refuse first"
        said = raised or (output if isinstance(output, str) else "")
        if not said.strip():
            return OURS, "the tool did not refuse this input"
        missing = [name for name in run.get("names") or [] if name.lower() not in said.lower()]
        if missing:
            return OURS, f"the refusal is not clear, it does not name {', '.join(missing)}: {said}"
        return PASS, "refused before any request"

    if raised:
        return OURS, f"an exception reached the caller: {raised}"
    if not isinstance(output, str) or not output.strip():
        return OURS, "the tool returned nothing"
    if not http:
        return OURS, "the tool answered without asking Bright Data"

    searches = [h for h in http if h.get("method") == "POST" and h.get("path") == "/request"]
    for search in searches:
        fault = request_fault(search.get("sent"), run)
        if fault:
            return OURS, fault
    made_zone = any(h.get("path") == "/zone" for h in http)
    if len(searches) != len(http) and not (made_zone and _zone_missing(searches[:1])):
        return OURS, "the tool sent a request that a search does not need"
    if not made_zone:
        if len(searches) > MAX_SEARCHES:
            return OURS, f"the tool sent the search {len(searches)} times"
        if len(searches) == 2 and not search_failed(searches[0]):
            return OURS, "the tool sent the search twice, and the first reply had not failed"
        if run.get("posts") and len(searches) != run["posts"]:
            return OURS, f"the tool sent {len(searches)} requests, the case allows {run['posts']}"

    replies = [h for h in searches if h.get("status") is not None]
    if not replies:
        low = output.lower()
        if "no reply" not in low and "could not reach" not in low:
            return OURS, "no reply arrived, and the error does not say so"
        return _not_results(outcome, "Bright Data sent no reply")

    last = replies[-1]
    if search_failed(last):
        if _same(run, last):
            return OURS, "the tool returned a failed reply as a success"
        missing = _left_out(output, last)
        if missing:
            return OURS, f"the error is not clear, it leaves out {missing}: {output[:300]}"
        return _not_results(outcome, f"Bright Data replied {_said(last)}")

    body = last.get("body") or ""
    if run["expect"]["parse"] and frame_only(body):
        if _same(run, last):
            return OURS, "the tool returned a page with no results in it as a success"
        if "no results" not in output.lower():
            return OURS, f"the page held no results, and the error does not say so: {output[:300]}"
        return _not_results(outcome, "Bright Data sent a page with no results in it")

    if not _same(run, last):
        return OURS, "Bright Data sent results, and the tool returned something else"
    if outcome == ERROR:
        return SERVICE, "Bright Data sent results where the case expects an error"
    misses = _misses(run, body, seen)
    if misses:
        return SERVICE, "; ".join(misses)
    return PASS, "the tool returned the results as Bright Data sent them"


def _not_results(outcome: str, why: str) -> Tuple[str, str]:
    """The tool reported a failure clearly. That is what an error case expects."""
    if outcome == ERROR:
        return PASS, why
    return SERVICE, why


# ---- the request the tool sent ----


def request_fault(sent: Any, run: Dict[str, Any]) -> Optional[str]:
    """What is wrong with one search request, or None when it is the documented one."""
    expect = run["expect"]
    engine = expect["engine"]
    if not isinstance(sent, dict):
        return "the request body is not a JSON object"
    extra = sorted(set(sent) - BODY_KEYS)
    if extra:
        return f"the request body holds a key that is not documented: {', '.join(extra)}"
    if sent.get("format") != "raw":
        return f'the request asks for format "{sent.get("format")}", not "raw"'
    if not sent.get("zone") or not isinstance(sent.get("url"), str):
        return "the request has no zone or no url"
    if engine == "bing" and sent.get("country") != expect["country"]:
        return f'the request body has country "{sent.get("country")}", not "{expect["country"]}"'
    if engine != "bing" and "country" in sent:
        return "the request body has a country, which is for Bing only"

    url = urlsplit(sent["url"])
    if (url.scheme, url.netloc, url.path) != ("https", f"www.{engine}.com", "/search"):
        return f"the search went to {url.scheme}://{url.netloc}{url.path}, not to {engine}"
    # Split by hand: "ibp=htl;jobs" holds a ";" that some parsers cut at.
    params: Dict[str, str] = {}
    for part in url.query.split("&"):
        name, _, value = part.partition("=")
        name = unquote(name)
        if name in params:
            return f'the query parameter "{name}" was sent twice'
        params[name] = unquote(value)

    country_name, language_name = LOCALE[engine]
    wanted = {"q": run["query"], country_name: expect["country"], language_name: expect["language"]}
    if expect["parse"]:
        wanted["brd_json"] = "1"
    if expect.get("type"):
        name, value = TYPE_PARAMS[expect["type"]]
        wanted[name] = value
    if expect.get("device"):
        wanted["brd_mobile"] = DEVICE_PARAMS[expect["device"]]
    extra = sorted(set(params) - set(wanted))
    if extra:
        return f"a query parameter was sent that the case does not ask for: {', '.join(extra)}"
    for name, value in wanted.items():
        if params.get(name) != value:
            return f'the query parameter "{name}" is "{params.get(name)}", not "{value}"'
    return None


# ---- the reply Bright Data gave ----


def _headers(reply: Dict[str, Any]) -> Dict[str, str]:
    return {str(k).lower(): str(v) for k, v in (reply.get("headers") or {}).items()}


def _code(reply: Dict[str, Any]) -> str:
    headers = _headers(reply)
    return headers.get("x-brd-error-code") or headers.get("x-brd-err-code") or ""


def real_status(reply: Dict[str, Any]) -> int:
    """The status of the search itself. Bright Data often answers HTTP 200 and puts the
    real status in the x-brd-status-code header."""
    inner = _headers(reply).get("x-brd-status-code", "").strip()
    if reply["status"] < 400 and re.fullmatch(r"[1-5][0-9]{2}", inner):
        return int(inner)
    return reply["status"]


def _reasons(reply: Dict[str, Any]) -> List[str]:
    """Each text Bright Data sent about a failure, cut as an error may cut it."""
    headers = _headers(reply)
    said = [headers.get("x-brd-error", "").strip(), headers.get("x-brd-err-msg", "").strip()]
    said = [text for text in said if text]
    body = (reply.get("body") or "").strip()
    if not said and body and real_status(reply) >= 400:
        said = [body]
    return [text[:SAID_LIMIT] for text in said]


def search_failed(reply: Dict[str, Any]) -> bool:
    """A search failed when no reply came, the status is an error, the reply is empty, or
    Bright Data sent an error header."""
    if reply.get("status") is None:
        return True
    headers = _headers(reply)
    return bool(
        real_status(reply) >= 400
        or not (reply.get("body") or "").strip()
        or _code(reply)
        or headers.get("x-brd-error")
        or headers.get("x-brd-err-msg")
    )


def _zone_missing(replies: List[Dict[str, Any]]) -> bool:
    if not replies or replies[0].get("status") is None:
        return False
    body = replies[0].get("body") or ""
    return _code(replies[0]) == "client_10002" or bool(re.search(r'zone ".*" not found', body))


def _said(reply: Dict[str, Any]) -> str:
    parts = [f"HTTP {real_status(reply)}"] + _reasons(reply)[:1]
    code = _code(reply)
    return ": ".join(parts)[:300] + (f" [{code}]" if code else "")


def _left_out(output: str, reply: Dict[str, Any]) -> str:
    """What a clear error has to carry and this one does not: the real status, Bright
    Data's error code, and one of the texts it sent. "" when nothing is missing."""
    status = f"HTTP {real_status(reply)}"
    if status not in output:
        return f"the status ({status})"
    code = _code(reply)
    if code and code not in output:
        return f"Bright Data's error code ({code})"
    reasons = _reasons(reply)
    if reasons and not any(reason in output for reason in reasons):
        return "what Bright Data said"
    return ""


def _same(run: Dict[str, Any], reply: Dict[str, Any]) -> bool:
    """Whether the tool returned this reply's body, to the character."""
    output = run.get("output")
    if not isinstance(output, str) or not output:
        return False
    if isinstance(reply.get("body"), str):
        return output == reply["body"]
    return sha256(output) == reply.get("body_sha256")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def frame_only(body: str) -> bool:
    """True for a parsed reply that holds the page's frame and no results."""
    try:
        data = json.loads(body)
    except ValueError:
        return False
    return isinstance(data, dict) and bool(data) and set(data) <= PAGE_FRAME


# ---- what the results have to be ----


def _language(code: Any) -> str:
    """ "pt-BR" -> "pt". Google still calls Hebrew "iw"."""
    short = re.split(r"[-_]", str(code).strip().lower())[0]
    return {"iw": "he"}.get(short, short)


def words(query: str) -> List[str]:
    """The words of a query that say something: no small words, no single letters."""
    found = [word for word in re.findall(r"\w+", query.lower()) if word not in STOP_WORDS]
    return [word for word in found if len(word) > 1]


def _text_of(item: Dict[str, Any], keys: Tuple[str, ...]) -> str:
    return " ".join(str(item[key]) for key in keys if isinstance(item.get(key), (str, int)))


def _first(item: Dict[str, Any], keys: Tuple[str, ...]) -> str:
    for key in keys:
        if isinstance(item.get(key), str) and item[key].strip():
            return item[key].strip()
    return ""


def _list(data: Dict[str, Any], name: str) -> List[Any]:
    """A list of results in a reply. Jobs keep theirs one level down, in "items"."""
    found = data.get(name)
    if isinstance(found, dict):
        found = found.get("items")
    return found if isinstance(found, list) else []


def _expected_text(run: Dict[str, Any]) -> Optional[str]:
    wanted = run.get("expect_text")
    return wanted.lower() if isinstance(wanted, str) and wanted else None


def _misses(run: Dict[str, Any], body: str, seen: Dict[str, Any]) -> List[str]:
    """Every way the reply is not what the case expects. Empty when it is."""
    expect = run["expect"]
    wanted_words = words(run["query"])
    wanted_text = _expected_text(run)
    if not expect["parse"]:
        return _html_misses(body, wanted_words, wanted_text, seen)
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        return ["the reply is not JSON"]
    general = data.get("general") if isinstance(data.get("general"), dict) else {}
    misses = []

    engine = general.get("search_engine")
    seen["engine"] = engine
    if engine != expect["engine"]:
        misses.append(f'the reply is from "{engine}", not {expect["engine"]}')

    country = general.get("country_code")
    seen["country"] = country
    if isinstance(country, str) and country.strip().lower() != expect["country"].lower():
        misses.append(f'the results are for country "{country}", not "{expect["country"]}"')

    language = general.get("language")
    seen["language"] = language
    if (
        expect["engine"] in LANGUAGE_FOLLOWED
        and isinstance(language, str)
        and _language(language) != _language(expect["language"])
    ):
        misses.append(f'the results are in language "{language}", not "{expect["language"]}"')

    kind = expect.get("type")
    label = general.get("search_type")
    seen["search_type"] = label
    names = RESULT_LISTS[kind]
    if isinstance(label, str):
        low = label.lower()
        others = [TYPE_LABELS[other] for other in TYPE_PARAMS if other != kind]
        if kind and not low.startswith(TYPE_LABELS[kind]):
            misses.append(f'the reply is a "{label}" search, not a "{TYPE_LABELS[kind]}" one')
        elif not kind and any(low.startswith(other) for other in others):
            misses.append(f'the reply is a "{label}" search, not a web search')
    elif kind and not _list(data, names[0]):
        misses.append(f'the reply does not say it is a "{TYPE_LABELS[kind]}" search')

    mobile = general.get("mobile")
    seen["mobile"] = mobile
    if isinstance(mobile, bool) and mobile != bool(expect.get("device")):
        device = "a mobile device" if mobile else "a desktop"
        misses.append(f"the results are for {device}, and the case asked otherwise")

    items: List[Any] = []
    for name in names:
        if _list(data, name):
            items, seen["list"] = _list(data, name), name
            break
    items = [item for item in items if isinstance(item, dict)]
    whole = [
        item
        for item in items
        if _first(item, TITLE_KEYS) and re.match(r"https?://", _first(item, LINK_KEYS))
    ]
    seen["results"], seen["with_title_and_link"] = len(items), len(whole)
    least = run.get("min_results", 1)
    if len(items) < least:
        misses.append(f'the "{names[0]}" list holds {len(items)} results, the case needs {least}')
    elif len(whole) < len(items):
        misses.append(f"{len(items) - len(whole)} of {len(items)} results lack a title or a link")

    if items:
        texts = [_text_of(item, TEXT_KEYS).lower() for item in items]
        share = sum(1 for text in texts if any(word in text for word in wanted_words)) / len(items)
        seen["share"] = round(share, 2)
        if wanted_words and share == 0:
            misses.append("no result holds a word of the query")
        if wanted_text:
            everything = " ".join(_text_of(item, TEXT_KEYS + LINK_KEYS).lower() for item in items)
            seen["expect_text"] = wanted_text in everything
            if wanted_text not in everything:
                misses.append(f'no result holds "{wanted_text}"')
    return misses


def _html_misses(
    body: str, wanted_words: List[str], wanted_text: Optional[str], seen: Dict[str, Any]
) -> List[str]:
    low = body.lower()
    misses = []
    if not low.rstrip().endswith("</html>"):
        misses.append("the reply is not a whole HTML page: it does not end with </html>")
    seen["share"] = 1.0 if any(word in low for word in wanted_words) else 0.0
    if wanted_words and not seen["share"]:
        misses.append("the page holds no word of the query")
    if wanted_text and wanted_text not in low:
        misses.append(f'the page does not hold "{wanted_text}"')
    return misses


# ---- the judge ----


def needs_judge(run: Dict[str, Any]) -> bool:
    """Parsed results that passed the rules are the only thing a judge is asked about."""
    return (
        run.get("outcome", RESULTS) == RESULTS
        and bool(run["expect"]["parse"])
        and run["status"] == PASS
    )


def judged(run: Dict[str, Any], answer: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """The run's status once a judge was asked. `answer` is the judge's {"verdict",
    "reason"}, or None when it did not answer."""
    if not needs_judge(run):
        return {"status": run["status"], "why": run["why"]}
    verdict = (answer or {}).get("verdict")
    reason = (answer or {}).get("reason") or "no reason given"
    if verdict == "pass":
        return {"status": PASS, "why": run["why"]}
    if verdict == "fail":
        return {"status": SERVICE, "why": f"the judge failed the results: {reason}"}
    if verdict == "cant_decide":
        return {"status": UNDECIDED, "why": f"the judge could not decide: {reason}"}
    return {"status": UNDECIDED, "why": "the judge gave no usable answer"}


# ---- cases and the whole eval ----


def case_status(runs: List[Dict[str, Any]]) -> str:
    """A case passes when `need` of its runs pass. It stays open ("not_checked") while
    the runs that were not made or not decided could still make that so."""
    need, trials = runs[0].get("need", 1), runs[0].get("trials", len(runs))
    passed = sum(1 for run in runs if run["status"] == PASS)
    still_open = sum(1 for run in runs if run["status"] in (UNDECIDED, NOT_CHECKED))
    still_open += max(0, trials - len(runs))
    if passed >= need:
        return PASS
    if passed + still_open >= need:
        return NOT_CHECKED
    return FAIL


def case_decided(runs: List[Dict[str, Any]], need: int, trials: int) -> bool:
    """Whether more runs of a case can still change its result. The runner stops then."""
    passed = sum(1 for run in runs if run["status"] == PASS)
    return passed >= need or passed + (trials - len(runs)) < need


def decide(
    results: List[Dict[str, Any]], known_fails: Any = (), threshold: float = 0.0
) -> Dict[str, Any]:
    """The verdict for a whole eval. `results` are runs with their final "status".

    The score is the share of search cases that passed, known fails counted as not
    passed. Cases that expect a refusal or an error check the tool only, so they are not
    in the score: one of them failing fails the eval. A search case that fails on the
    service's side (a captcha, a slow Bing, a wrong country) lowers the score and does
    not fail the eval by itself, because the service fails at a rate: three runs on one
    day lost 4 to 6 of 26 cases, not always the same ones. A score under `threshold`
    fails the eval, so neither those misses nor the known fails list can grow quietly."""
    known = set(known_fails)
    count = {name: 0 for name in STATUSES}
    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for result in results:
        count[result["status"]] += 1
        by_case.setdefault(result["case"], []).append(result)

    cases = []
    for name, runs in by_case.items():
        misses = [run for run in runs if run["status"] != PASS]
        made = [run for run in runs if run["status"] != NOT_CHECKED]
        shares = [run["seen"]["share"] for run in runs if "share" in (run.get("seen") or {})]
        cases.append(
            {
                "case": name,
                "status": case_status(runs),
                "passed": len(runs) - len(misses),
                "runs": len(made),
                "search": runs[0].get("outcome", RESULTS) == RESULTS,
                "known_fail": name in known,
                "share": round(sum(shares) / len(shares), 2) if shares else None,
                "why": misses[0].get("why", "") if misses else "",
            }
        )
    below = [case["case"] for case in cases if case["status"] == FAIL and not case["known_fail"]]
    still_open = [
        case["case"] for case in cases if case["status"] == NOT_CHECKED and not case["known_fail"]
    ]
    search_cases = [case for case in cases if case["search"]]
    below_checks = [
        case["case"]
        for case in cases
        if case["status"] == FAIL and not case["known_fail"] and not case["search"]
    ]
    cases_passed = sum(1 for case in search_cases if case["status"] == PASS)
    score = cases_passed / len(search_cases) if search_cases else 0.0
    made_runs = len(results) - count[NOT_CHECKED]

    if count[OURS]:
        verdict, why = VERDICT_FAIL, f"{count[OURS]} run(s) where the tool is at fault"
    elif not made_runs:
        verdict, why = VERDICT_NOT_CHECKED, "no run was made"
    elif below_checks:
        verdict, why = (
            VERDICT_FAIL,
            f"{len(below_checks)} tool check(s) failed: " + ", ".join(below_checks),
        )
    elif still_open:
        verdict, why = (
            VERDICT_NOT_CHECKED,
            f"{len(still_open)} case(s) are still open: " + ", ".join(still_open),
        )
    elif score < threshold:
        verdict, why = (
            VERDICT_FAIL,
            f"the score is {score:.1%}, under the {threshold:.0%} it needs",
        )
    elif below:
        verdict, why = (
            VERDICT_PASS,
            f"no run where the tool is at fault, and the score is {score:.1%}. "
            f"{len(below)} case(s) failed on the service's side: " + ", ".join(below),
        )
    else:
        verdict, why = (
            VERDICT_PASS,
            "no run where the tool is at fault, and every case passed or is a known fail",
        )
    return {
        "verdict": verdict,
        "why": why,
        "runs": made_runs,
        "count": count,
        "tool_faults": count[OURS],
        "cases": cases,
        "search_cases": len(search_cases),
        "cases_passed": cases_passed,
        "score": round(score, 4),
        "threshold": threshold,
        "failed": below,
        "left_open": still_open,
        "known_fails_that_pass": [
            case["case"] for case in cases if case["known_fail"] and case["status"] == PASS
        ],
    }
