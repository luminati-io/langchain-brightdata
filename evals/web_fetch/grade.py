"""Grades recorded BrightDataWebFetch runs. No network and no clock: only the records.

A run is one call of the tool, with every reply Bright Data sent during it. The grader
works out from those replies what the tool had to return, and compares. A page that
passes these rules then goes to the content judge (`judge/judge.mjs`), which says
whether it really is the page a person sees.

Each run gets one status:

- "pass": the tool did its job and the case got what it expects.
- "ours": the tool did something the replies do not allow. One such run fails the eval.
- "no_page": the case expects a page and Bright Data delivered none. Not the tool's fault.
- "content": the tool returned what Bright Data sent, and that content is not what the
  case expects (for example a page built by JavaScript). Not the tool's fault.
- "undecided": the content judge gave no verdict for the page.

A case is made several times. It passes when most of its runs pass.

The bar is the run of 2026-11-30: no run where the tool is at fault, and every case
passes except the ones `cases.json` lists as known fails. The eval as a whole is "fail"
when a run is the tool's fault or a case is below that bar, "not checked" when too many
page runs got no page or the judge left a case open, and "pass" otherwise.
"""

from __future__ import annotations

import html
import json
import re
from typing import Any, Dict, List, Optional

# The Fetch API's name for each format the tool offers.
FIELDS = {"markdown": "markdown", "text": "html2text", "html": "page_html"}
# Bright Data's reply is quoted up to this many characters in an error.
SAID_LIMIT = 600
# Seconds a run may take over its limit: one request can be on its way when the limit passes.
GRACE = 15
# Above this share of page runs with no page, the eval says "not checked".
NO_PAGE_BAR = 0.20

PASS, OURS, NO_PAGE, CONTENT, UNDECIDED = "pass", "ours", "no_page", "content", "undecided"
STATUSES = (PASS, OURS, NO_PAGE, CONTENT, UNDECIDED)
FAIL = "fail"  # a case that is not passed by most of its runs
VERDICT_PASS, VERDICT_FAIL, VERDICT_NOT_CHECKED = "pass", "fail", "not checked"


def grade(run: Dict[str, Any]) -> Dict[str, str]:
    """Return {"status", "why"} for one recorded run."""
    status, why = _grade(run)
    return {"status": status, "why": why}


def _grade(run: Dict[str, Any]):
    http: List[Dict[str, Any]] = run.get("http") or []
    output, raised = run.get("output"), run.get("raised")
    expect = run["expect"]

    # Cases the tool must refuse before it sends anything.
    if run.get("raises"):
        if http:
            return OURS, "the tool sent a request for an input it had to refuse first"
        if not raised:
            return OURS, "the tool did not refuse this input"
        if run["raises"].lower() not in raised.lower():
            return OURS, f"the refusal does not name {run['raises']}: {raised}"
        return PASS, "refused before any request"

    if raised:
        return OURS, f"an exception reached the caller: {raised}"
    if not isinstance(output, str) or not output.strip():
        return OURS, "the tool returned nothing"
    if run["secs"] > run["limit"] + GRACE:
        return OURS, f"the call took {run['secs']:.0f} s, over its {run['limit']:g} s limit"
    if not http:
        return OURS, "the tool answered without asking Bright Data"

    scrapes = [h for h in http if h["method"] == "POST" and h["path"].endswith("/scrape")]
    if len(scrapes) > 2:
        return OURS, f"the tool sent the page request {len(scrapes)} times"
    if len(scrapes) == 2 and scrapes[0].get("status") != 502:
        return OURS, "the tool sent the page request twice without a 502 reply"

    replies = [h for h in http if h.get("status") is not None]
    if not replies:
        # Bright Data never replied. The only wording the tool owns here is for a timeout
        # of its first request.
        if http[0].get("timeout") and "Bright Data sent no reply in" not in output:
            return OURS, "no reply arrived, and the error does not say so"
        return _no_page(expect, "Bright Data sent no reply")

    last = replies[-1]
    record = _record(last)
    if record is not None and not (record.get("error") or record.get("error_code")):
        page = _page(record, run["format"])
        if page is not None:
            if output != page:
                return OURS, "Bright Data sent the page, and the tool returned something else"
            return _content(run, output)

    if record is not None and (record.get("error") or record.get("error_code")):
        missing = [
            part
            for part in (record.get("error"), record.get("error_code"))
            if part and _as_sent(part) not in output
        ]
        if missing:
            return OURS, "the error leaves out what Bright Data said about the page"
        return _no_page(expect, "Bright Data reported the page as failed")

    if _said(last) not in output:
        return OURS, "the error does not carry Bright Data's last reply"
    return _no_page(expect, f"Bright Data replied HTTP {last['status']} with no page")


def _record(reply: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The page record in a reply, or None when it holds none."""
    if reply["status"] != 200:
        return None
    try:
        records = json.loads(reply.get("body") or "")
    except ValueError:
        return None
    record = records[0] if isinstance(records, list) and records else None
    return record if isinstance(record, dict) else None


def _page(record: Dict[str, Any], format: str) -> Optional[str]:
    """The content the tool has to return: the asked format, else markdown, else text."""
    for name in [format] + [other for other in ("markdown", "text") if other != format]:
        content = record.get(FIELDS[name])
        if isinstance(content, str) and content.strip():
            return content
    return None


def _as_sent(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _said(reply: Dict[str, Any]) -> str:
    body = (reply.get("body") or "").strip()
    if not body:
        return f"HTTP {reply['status']} with an empty reply"
    return f"HTTP {reply['status']}: {body[:SAID_LIMIT]}"


def _no_page(expect: str, why: str):
    if expect == "page":
        return NO_PAGE, why
    return PASS, why


def _content(run: Dict[str, Any], output: str):
    if run["expect"] == "error":
        return CONTENT, "Bright Data sent a page where the case expects an error"
    head = output[:5000]
    if head.startswith("%PDF") or len(re.findall(r"[\x00-\x08\x0e-\x1f�]", head)) > 20:
        return CONTENT, "Bright Data sent content that is not readable text"
    wanted = run.get("must_contain")
    if wanted and not _holds(output, wanted, run["format"]):
        return CONTENT, f'the page Bright Data sent does not hold "{wanted}"'
    return PASS, "the tool returned the page as Bright Data sent it"


def _holds(output: str, wanted: str, format: str) -> bool:
    """Whether the page holds the sentence. HTML is the page source, so there the sentence
    may also sit inside a tag or a script, as a book title does in an attribute."""
    if norm(wanted) in norm(output):
        return True
    return format == "html" and _letters(wanted) in _letters(output)


def _letters(text: str) -> str:
    return "".join(ch for ch in html.unescape(text).lower() if ch.isalnum())


def norm(text: str) -> str:
    """Letters and digits only, so markup and spacing do not hide a sentence."""
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", text, flags=re.I | re.S)
    text = re.sub(r"</?[a-zA-Z!][^<>]*>", " ", text)
    text = re.sub(r"\]\([^)]*\)", " ", text)
    return _letters(text)


def needs_judge(run: Dict[str, Any]) -> bool:
    """A page that passed the rules is the only thing the content judge is asked about."""
    return run["expect"] == "page" and run["status"] == PASS


def judged(run: Dict[str, Any], answer: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """The run's status once the content judge has answered. `answer` is the judge's
    {"verdict", "reason", ...}, or None when it was not asked or did not answer."""
    if not needs_judge(run):
        return {"status": run["status"], "why": run["why"]}
    verdict = (answer or {}).get("verdict")
    reason = (answer or {}).get("reason") or "no reason given"
    if verdict == "pass":
        return {"status": PASS, "why": run["why"]}
    if verdict == "fail":
        return {"status": CONTENT, "why": f"the content judge failed the page: {reason}"}
    if verdict == "cant_decide":
        return {"status": UNDECIDED, "why": f"the content judge could not decide: {reason}"}
    return {"status": UNDECIDED, "why": "the content judge gave no usable answer"}


def case_status(runs: List[Dict[str, Any]]) -> str:
    """A case passes when most of its runs pass. It stays undecided while the runs the
    judge left open could still make that so."""
    passed = sum(1 for run in runs if run["status"] == PASS)
    open_runs = sum(1 for run in runs if run["status"] == UNDECIDED)
    if passed * 2 > len(runs):
        return PASS
    if (passed + open_runs) * 2 > len(runs):
        return UNDECIDED
    return FAIL


def decide(
    results: List[Dict[str, Any]], known_fails: Any = (), threshold: float = 0.0
) -> Dict[str, Any]:
    """The verdict for a whole eval. `results` are runs with their final "status".

    The score is the share of cases that passed, known fails counted as not passed. A
    score under `threshold` fails the eval, so the known fails list cannot grow quietly."""
    known = set(known_fails)
    count = {name: 0 for name in STATUSES}
    by_case: Dict[str, List[Dict[str, Any]]] = {}
    for result in results:
        count[result["status"]] += 1
        by_case.setdefault(result["case"], []).append(result)

    cases = []
    for name, runs in by_case.items():
        status = case_status(runs)
        misses = [run for run in runs if run["status"] != PASS]
        cases.append(
            {
                "case": name,
                "status": status,
                "passed": len(runs) - len(misses),
                "runs": len(runs),
                "known_fail": name in known,
                "why": misses[0].get("why", "") if misses else "",
            }
        )
    below = [case["case"] for case in cases if case["status"] == FAIL and not case["known_fail"]]
    still_open = [
        case["case"] for case in cases if case["status"] == UNDECIDED and not case["known_fail"]
    ]
    page_runs = [r for r in results if r["expect"] == "page"]
    no_page = sum(1 for r in page_runs if r["status"] == NO_PAGE)
    pages_read = sum(1 for r in page_runs if r["status"] in (PASS, CONTENT, UNDECIDED))
    share = no_page / len(page_runs) if page_runs else 1.0
    cases_passed = sum(1 for case in cases if case["status"] == PASS)
    score = cases_passed / len(cases) if cases else 0.0

    if count[OURS]:
        verdict, why = VERDICT_FAIL, f"{count[OURS]} run(s) where the tool is at fault"
    elif not results:
        verdict, why = VERDICT_NOT_CHECKED, "no run was made"
    elif not pages_read:
        verdict, why = VERDICT_NOT_CHECKED, "no page was read"
    elif share > NO_PAGE_BAR:
        verdict, why = (
            VERDICT_NOT_CHECKED,
            f"Bright Data delivered no page in {no_page} of {len(page_runs)} page runs "
            f"(over {NO_PAGE_BAR:.0%})",
        )
    elif below:
        verdict, why = (
            VERDICT_FAIL,
            f"{len(below)} case(s) below the bar, none of them the tool's fault: "
            + ", ".join(below),
        )
    elif still_open:
        verdict, why = (
            VERDICT_NOT_CHECKED,
            f"the content judge left {len(still_open)} case(s) open: " + ", ".join(still_open),
        )
    elif score < threshold:
        verdict, why = (
            VERDICT_FAIL,
            f"the score is {score:.1%}, under the {threshold:.0%} it needs",
        )
    else:
        verdict, why = (
            VERDICT_PASS,
            "no run where the tool is at fault, and every case is at or above the bar",
        )
    return {
        "verdict": verdict,
        "why": why,
        "runs": len(results),
        "count": count,
        "cases": cases,
        "cases_passed": cases_passed,
        "score": round(score, 4),
        "threshold": threshold,
        "below_the_bar": below,
        "left_open": still_open,
        "known_fails_that_pass": [
            case["case"] for case in cases if case["known_fail"] and case["status"] == PASS
        ],
        "page_runs": len(page_runs),
        "page_runs_with_no_page": no_page,
    }
