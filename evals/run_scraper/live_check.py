"""Paid live check of BrightDataRunScraper: python -m evals.run_scraper.live_check

It calls the real Web Scraper API with BRIGHT_DATA_API_KEY and is billed per record.
Every check is a plain comparison: no model judges anything. It prints one row per case
and exits 1 when any case fails, and 2 when it ran nothing (no key, a case file that is
not complete, or no case name that holds the --only text).

    python -m evals.run_scraper.live_check --dry-run   lists the cases, calls nothing
    python -m evals.run_scraper.live_check             runs them (paid)
    python -m evals.run_scraper.live_check --only dead runs the cases whose name holds "dead"

No test and no pull request runs it. evals.yml runs it weekly and on demand, in observe
mode: its result stops nothing. A maintainer can also run it by hand.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

CASES = Path(__file__).parent / "cases.json"


def load_cases(path: Path = CASES) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def max_records(cases: List[Dict[str, Any]]) -> int:
    """The records the cases are expected to be billed for, all together. Each case is
    failed when Bright Data serves it more than its own number."""
    return sum(int(case["bills_at_most"]) for case in cases)


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _bound(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def problems(key: Dict[str, Any]) -> List[str]:
    """What the case file lacks. Checked before any call, so a case that cannot be judged
    never runs, and is never paid for."""
    found = [
        f"{name} must be a number of seconds above 0"
        for name in ("pickup_wait_seconds", "pickup_max_seconds")
        if not _bound(key.get(name))
    ]
    cases = key.get("cases")
    if not isinstance(cases, list) or not cases:
        return found + ["cases must be a list of cases"]
    for number, case in enumerate(cases, 1):
        name = case.get("name") if isinstance(case, dict) else None
        if not isinstance(name, str) or not name.strip():
            found.append(f"case {number}: it needs a name")
            continue
        args, expect = case.get("args"), case.get("expect")
        if not isinstance(args, dict) or not isinstance(args.get("params"), dict):
            found.append(f"{name}: args needs params")
        if not _count(case.get("bills_at_most")):
            found.append(f"{name}: bills_at_most must be a whole number, 0 or more")
        if not isinstance(expect, dict):
            found.append(f"{name}: it needs expect")
            continue
        for bound in ("seconds_under", "chars_under"):
            if not _bound(expect.get(bound)):
                found.append(f"{name}: expect needs {bound}, a number above 0")
        if "error_says" in expect:
            if not isinstance(expect["error_says"], str) or not expect["error_says"]:
                found.append(f"{name}: error_says must be text")
            continue
        if not isinstance(expect.get("status"), str):
            found.append(f"{name}: expect needs status, or error_says")
        for count in ("count_min", "count_max"):
            if not _count(expect.get(count)):
                found.append(f"{name}: expect needs {count}, a whole number")
    return found


def _empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def check(
    case: Dict[str, Any],
    text: str,
    seconds: float,
    picked_up: bool,
    served: Optional[int] = None,
) -> List[str]:
    """What is wrong with the tool's answer to one case. [] when nothing is.

    `served` is how many records Bright Data sent, before the tool applied its limit.
    """
    expect = case["expect"]
    wrong: List[str] = []
    if seconds >= expect["seconds_under"]:
        wrong.append(f"took {seconds:.0f} s, the bound is {expect['seconds_under']}")
    if len(text) >= expect["chars_under"]:
        wrong.append(f"{len(text)} characters, the bound is {expect['chars_under']}")
    if served is not None and served > case["bills_at_most"]:
        wrong.append(
            f"Bright Data served {served} records, the case expects {case['bills_at_most']} "
            "at most"
        )

    if "error_says" in expect:
        if text.lstrip().startswith("{"):
            wrong.append("expected a refusal, got a JSON reply")
        elif expect["error_says"] not in text:
            wrong.append(f"the refusal does not say \"{expect['error_says']}\"")
        return wrong

    try:
        reply = json.loads(text)
    except ValueError:
        return wrong + [f"not JSON: {text[:160]}"]
    if not isinstance(reply, dict):
        return wrong + ["the reply is not a JSON object"]
    if reply.get("status") != expect["status"]:
        wrong.append(f"status {reply.get('status')!r}, expected {expect['status']!r}")
    records = reply.get("records")
    if not isinstance(records, list):
        return wrong + ["no list of records"]
    if reply.get("count") != len(records):
        wrong.append(f"count {reply.get('count')!r} but {len(records)} records")
    if not expect["count_min"] <= len(records) <= expect["count_max"]:
        wrong.append(
            f"{len(records)} records, expected {expect['count_min']} to {expect['count_max']}"
        )
    for name in expect.get("fields", []):
        missing = sum(1 for record in records if _empty(record.get(name)))
        if missing:
            wrong.append(f"field {name!r} is missing or empty in {missing} records")
    for record in records:
        if record.get("error") or record.get("error_code"):
            wrong.append("a failed row is among the records")
            break
    if "error_code" in expect:
        errors = reply.get("errors") or []
        code = errors[0].get("code") if errors and isinstance(errors[0], dict) else None
        if code != expect["error_code"]:
            wrong.append(f"error code {code!r}, expected {expect['error_code']!r}")
    return wrong


def _parsed(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def run_case(
    case: Dict[str, Any],
    invoke: Callable[[Dict[str, Any]], str],
    wait: float,
    longest: float,
    sleep: Callable[[float], None] = time.sleep,
) -> Tuple[str, float, bool]:
    """Call the tool, and pick the job up while it is running. (answer, seconds, picked up).

    A pickup starts only while `longest` seconds have not passed since the first call. A
    pickup that gets no JSON answer (no reply in time, a server error) is made again: the
    job is not lost, and asking for it is free.
    """
    started = time.monotonic()
    text = invoke(dict(case["args"]))
    picked_up = False
    job_id = None
    while True:
        reply = _parsed(text)
        if isinstance(reply, dict) and reply.get("status") == "running" and reply.get("job_id"):
            job_id = reply["job_id"]
        elif not (picked_up and reply is None):
            break
        if time.monotonic() - started + wait >= longest:
            break
        picked_up = True
        sleep(wait)
        again = {"job_id": job_id}
        for name in ("limit", "fields"):
            if name in case["args"]:
                again[name] = case["args"][name]
        text = invoke(again)
    return text, time.monotonic() - started, picked_up


def _records_in(response: requests.Response) -> int:
    """The records in one reply of Bright Data: the rows of a 200 JSON list that are not
    failed rows. 0 for anything else."""
    if response.status_code != 200 or "/datasets/v3/" not in (response.url or ""):
        return 0
    try:
        rows = response.json()
    except ValueError:
        return 0
    if not isinstance(rows, list):
        return 0
    good = [row for row in rows if isinstance(row, dict)]
    return sum(1 for row in good if not (row.get("error") or row.get("error_code")))


class Served:
    """Counts the records Bright Data serves the tool while it is open: the most in one
    reply. The tool's own answer can hold fewer, since it applies the limit."""

    def __init__(self) -> None:
        self.records = 0

    def __enter__(self) -> "Served":
        self._sent = (requests.post, requests.get)
        requests.post, requests.get = (self._counted(send) for send in self._sent)
        return self

    def __exit__(self, *failure: Any) -> None:
        requests.post, requests.get = self._sent

    def _counted(self, send: Callable[..., requests.Response]) -> Callable[..., requests.Response]:
        def counted(*args: Any, **kwargs: Any) -> requests.Response:
            response = send(*args, **kwargs)
            self.records = max(self.records, _records_in(response))
            return response

        return counted


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the cases, call nothing")
    parser.add_argument("--only", default="", help="run the cases whose name holds this text")
    args = parser.parse_args(argv)

    key = load_cases()
    missing = problems(key)
    if missing:
        print("cases.json is not complete, so nothing was called:")
        for line in missing:
            print(f"  - {line}")
        return 2
    cases = [case for case in key["cases"] if args.only.lower() in case["name"].lower()]
    if not cases:
        print(f'No case name holds "{args.only}". Nothing was called.')
        return 2
    print(f"{len(cases)} cases, {max_records(cases)} billable records expected")
    if args.dry_run:
        for case in cases:
            print(f"  {case['bills_at_most']:>3} records expected  {case['name']}")
        print("Dry run: nothing was called.")
        return 0
    if not os.environ.get("BRIGHT_DATA_API_KEY"):
        print("Set BRIGHT_DATA_API_KEY to run the live check. It makes paid calls.")
        return 2

    from langchain_brightdata import BrightDataRunScraper

    # wait_seconds=0, so a slow job answers "running" and this check does the pickup itself.
    tool = BrightDataRunScraper(wait_seconds=0)
    failed = 0
    print(f"{'result':<6} {'seconds':>7} {'chars':>6} {'path':<7} case")
    for case in cases:
        with Served() as served:
            text, seconds, picked_up = run_case(
                case, tool.invoke, key["pickup_wait_seconds"], key["pickup_max_seconds"]
            )
        wrong = check(case, text, seconds, picked_up, served.records)
        failed += bool(wrong)
        path = "pickup" if picked_up else "direct"
        result = "FAIL" if wrong else "ok"
        print(f"{result:<6} {seconds:>7.0f} {len(text):>6} {path:<7} {case['name']}")
        for line in wrong:
            print(f"       - {line}")
        if case.get("slow") and not picked_up:
            print("       note: answered in the first request, so the pickup was not exercised")
    print(f"{len(cases) - failed} of {len(cases)} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
