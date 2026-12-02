"""Paid live check of BrightDataRunScraper: python -m evals.run_scraper.live_check

It calls the real Web Scraper API with BRIGHT_DATA_API_KEY and is billed per record.
Every check is a plain comparison: no model judges anything. It prints one row per case
and exits 1 when any case fails.

    python -m evals.run_scraper.live_check --dry-run   lists the cases, calls nothing
    python -m evals.run_scraper.live_check             runs them (paid)
    python -m evals.run_scraper.live_check --only dead runs the cases whose name holds "dead"

No workflow and no test runs it. A maintainer runs it by hand.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

CASES = Path(__file__).parent / "cases.json"


def load_cases(path: Path = CASES) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def max_records(cases: List[Dict[str, Any]]) -> int:
    """The most records the cases can be billed for, all together."""
    return sum(int(case["bills_at_most"]) for case in cases)


def _empty(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def check(case: Dict[str, Any], text: str, seconds: float, picked_up: bool) -> List[str]:
    """What is wrong with the tool's answer to one case. [] when nothing is."""
    expect = case["expect"]
    wrong: List[str] = []
    if seconds >= expect["seconds_under"]:
        wrong.append(f"took {seconds:.0f} s, the bound is {expect['seconds_under']}")
    if len(text) >= expect["chars_under"]:
        wrong.append(f"{len(text)} characters, the bound is {expect['chars_under']}")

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


def run_case(
    case: Dict[str, Any],
    invoke: Callable[[Dict[str, Any]], str],
    wait: float,
    longest: float,
    sleep: Callable[[float], None] = time.sleep,
) -> Tuple[str, float, bool]:
    """Call the tool, and pick the job up while it is running. (answer, seconds, picked up)."""
    started = time.monotonic()
    text = invoke(dict(case["args"]))
    picked_up = False
    while time.monotonic() - started < longest:
        try:
            reply = json.loads(text)
        except ValueError:
            break
        if not isinstance(reply, dict) or reply.get("status") != "running":
            break
        picked_up = True
        sleep(wait)
        again = {"job_id": reply.get("job_id")}
        for name in ("limit", "fields"):
            if name in case["args"]:
                again[name] = case["args"][name]
        text = invoke(again)
    return text, time.monotonic() - started, picked_up


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list the cases, call nothing")
    parser.add_argument("--only", default="", help="run the cases whose name holds this text")
    args = parser.parse_args(argv)

    key = load_cases()
    cases = [case for case in key["cases"] if args.only.lower() in case["name"].lower()]
    print(f"{len(cases)} cases, {max_records(cases)} billable records at most")
    if args.dry_run:
        for case in cases:
            print(f"  {case['bills_at_most']:>3} records at most  {case['name']}")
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
        text, seconds, picked_up = run_case(
            case, tool.invoke, key["pickup_wait_seconds"], key["pickup_max_seconds"]
        )
        wrong = check(case, text, seconds, picked_up)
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
