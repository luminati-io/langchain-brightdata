"""Runs the BrightDataWebFetch eval against the live Fetch API and grades it.

    BRIGHTDATA_TEST_API_KEY=... python -m evals.web_fetch.run --out eval-results

Three steps: call the tool on every case (real, paid calls: about 175 page reads), open
each page once in a real browser as the reference, and let the content judge read every
page the tool returned. The judge and the browser need Node, the `claude` CLI and
Playwright (`npm ci` in this folder, or your own installs); `--no-judge` skips both, and
then the eval can say "fail" or "not checked" but never "pass".

Exit code 0 is "pass", 1 is "fail" (a run where the tool is at fault, or a case below
the bar), 2 is "not checked" (no key, too few pages from Bright Data, or the judge left
a case open). Anything but 0 must stop a release.
"""

from __future__ import annotations

import argparse
import asyncio
import contextvars
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import requests

from evals.web_fetch import grade as grading

KEY_ENV = "BRIGHTDATA_TEST_API_KEY"
HERE = Path(__file__).parent
CASES = HERE / "cases.json"
JUDGE = HERE / "judge" / "judge_runs.mjs"
REFERENCE = HERE / "capture_reference.mjs"
EXIT = {grading.VERDICT_PASS: 0, grading.VERDICT_FAIL: 1, grading.VERDICT_NOT_CHECKED: 2}
# Seconds the browser and the judge may take, in all, before the eval stops waiting.
REFERENCE_LIMIT = 20 * 60
JUDGE_LIMIT = 40 * 60

# The HTTP replies of the run that is being made in this context. Request headers are
# never recorded: they hold the API key.
_LOG: contextvars.ContextVar = contextvars.ContextVar("web_fetch_eval_log", default=None)
_send = requests.sessions.Session.request


def _recording_request(self: requests.Session, method: str, url: str, **kwargs: Any):
    log = _LOG.get()
    entry: Dict[str, Any] = {"method": method.upper(), "path": urlsplit(url).path}
    start = time.monotonic()
    try:
        response = _send(self, method, url, **kwargs)
    except Exception as error:
        entry.update(
            status=None,
            exception=type(error).__name__,
            timeout=isinstance(error, requests.exceptions.Timeout),
            secs=round(time.monotonic() - start, 1),
        )
        if log is not None:
            log.append(entry)
        raise
    entry.update(
        status=response.status_code, body=response.text, secs=round(time.monotonic() - start, 1)
    )
    if log is not None:
        log.append(entry)
    return response


def load_cases() -> Dict[str, Any]:
    return json.loads(CASES.read_text(encoding="utf-8"))


def load_runs(only: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every run the eval makes, before it is made."""
    cases = load_cases()
    runs = []
    for page in cases["pages"]:
        for format in cases["formats"]:
            for mode in cases["page_modes"]:
                runs.append(
                    {
                        "case": f"{page['id']}.{format}",
                        "page": page["id"],
                        "mode": mode,
                        "expect": "page",
                        "url": page["url"],
                        "format": format,
                        "must_contain": page["must_contain"],
                        "note": page.get("note"),
                    }
                )
    for other in cases["others"]:
        run = {
            "case": other["id"],
            "mode": "invoke",
            "expect": other["expect"],
            "url": other["input"]["url"],
            "format": other["input"].get("format", "markdown"),
            "asked_format": other["input"].get("format"),
            "raises": other.get("raises"),
            "note": other.get("note"),
        }
        if "key" in other:
            run["key"] = other["key"]
        runs.append(run)
    if only:
        runs = [run for run in runs if run["case"].split(".")[0] == only]
    return runs


def make_run(run: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Call the tool once for `run` and return the run with what happened."""
    from langchain_brightdata import BrightDataWebFetch

    made = dict(run)
    log: List[Dict[str, Any]] = []
    token = _LOG.set(log)
    start = time.monotonic()
    output: Any = None
    raised = None
    limit = None
    try:
        run_key = run["key"] if "key" in run else key
        created: Dict[str, Any] = {} if run_key is None else {"bright_data_api_key": run_key}
        # Every page is read whole (max_chars=None): the grader compares the reply with
        # the page Bright Data sent, and the judge reads all of it. Reading a long page
        # in parts is covered offline, in tests/unit_tests/test_web_fetch_parts.py.
        created["max_chars"] = None
        # The page source is a developer's choice, made when the tool is created: a
        # model can only ask for markdown or text. So `mode` says only how the tool is
        # called (invoke or ainvoke; "created" is an invoke), and `format_set` says where
        # the format came from. An html run in the "invoke" or "ainvoke" mode is called
        # that way, but its format is set at creation, like a "created" run: for html
        # the modes differ only in invoke against ainvoke.
        if run["mode"] == "created" or (run["expect"] == "page" and run["format"] == "html"):
            tool = BrightDataWebFetch(format=run["format"], **created)
            asked = {"url": run["url"]}
            made["format_set"] = "created"
        else:
            tool = BrightDataWebFetch(**created)
            asked = {"url": run["url"]}
            made["format_set"] = None
            if run["expect"] == "page" or run.get("asked_format"):
                asked["format"] = run["format"]
                made["format_set"] = "input"
        limit = tool.timeout
        if run["mode"] == "ainvoke":
            output = asyncio.run(tool.ainvoke(asked))
        else:
            output = tool.invoke(asked)
    except Exception as error:
        raised = f"{type(error).__name__}: {error}"
    finally:
        _LOG.reset(token)
    made.update(
        output=output if isinstance(output, str) or output is None else str(output),
        raised=raised,
        secs=round(time.monotonic() - start, 1),
        limit=limit if limit is not None else 120,
        http=log,
    )
    made.update(grading.grade(made))
    return made


def make_run_with_retry(run: Dict[str, Any], key: str) -> Dict[str, Any]:
    """A page run that got no page from Bright Data is made once more."""
    made = make_run(run, key)
    made["attempts"] = 1
    if made["status"] == grading.NO_PAGE:
        first = made["why"]
        made = make_run(run, key)
        made["attempts"] = 2
        made["first_attempt"] = first
    return made


def scrub(text: str, key: str) -> str:
    """Take the API key and customer ids out of text that will be shown."""
    if key:
        text = text.replace(key, "<key>")
    return re.sub(r"hl_[0-9a-f]{8}", "hl_<id>", text)


# ---- the content judge ----


def _without_keys() -> Dict[str, str]:
    """The environment for the browser and the judge: they never get the Bright Data key."""
    return {name: value for name, value in os.environ.items() if not name.startswith("BRIGHT")}


def _node(script: Path, arguments: List[str], limit: int) -> bool:
    """Run one of the eval's Node scripts. False when it could not run or did not finish."""
    try:
        done = subprocess.run(
            ["node", str(script)] + arguments, env=_without_keys(), timeout=limit, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"{script.name} did not finish: {type(error).__name__}", flush=True)
        return False
    if done.returncode != 0:
        print(f"{script.name} ended with exit code {done.returncode}", flush=True)
    return done.returncode == 0


def save_replies(made: List[Dict[str, Any]], work: Path, key: str) -> None:
    """Write each page the judge will read to a file, and note the file on the run."""
    folder = work / "replies"
    folder.mkdir(parents=True, exist_ok=True)
    for run in made:
        if grading.needs_judge(run):
            reply = scrub(run["output"], key).encode("utf-8")
            run["reply_file"] = hashlib.sha256(reply).hexdigest()[:16] + ".txt"
            (folder / run["reply_file"]).write_bytes(reply)


def capture_references(work: Path) -> Optional[Path]:
    """Open every page once in a real browser. None when the browser could not run; the
    judge then decides from the replies alone."""
    folder = work / "reference"
    return folder if _node(REFERENCE, [str(folder)], REFERENCE_LIMIT) else None


def ask_judge(
    made: List[Dict[str, Any]], work: Path, reference: Optional[Path], at_once: int
) -> Dict[str, Dict[str, Any]]:
    """The content judge's answer for each run that needs one, by the run's number."""
    items = [
        {
            "id": str(number),
            "url": run["url"],
            "format": run["format"],
            "reply_path": str(work / "replies" / run["reply_file"]),
            "reference_path": str(reference / f"{run['page']}.txt") if reference else None,
        }
        for number, run in enumerate(made)
        if grading.needs_judge(run)
    ]
    if not items:
        return {}
    asked, answered = work / "judge_items.json", work / "judge_verdicts.json"
    asked.write_text(json.dumps(items, indent=1), encoding="utf-8")
    if not _node(JUDGE, [str(asked), str(answered), str(max(1, at_once))], JUDGE_LIMIT):
        return {}
    try:
        verdicts = json.loads(answered.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return verdicts if isinstance(verdicts, dict) else {}


def apply_judge(made: List[Dict[str, Any]], verdicts: Dict[str, Dict[str, Any]]) -> None:
    """Give every run its final status."""
    for number, run in enumerate(made):
        answer = verdicts.get(str(number))
        answer = answer if isinstance(answer, dict) else None
        run["rule_status"] = run["status"]
        if grading.needs_judge(run):
            run["judge"] = answer
        run.update(grading.judged(run, answer))


# ---- what is saved and shown ----


def _shown(made: Dict[str, Any], key: str) -> Dict[str, Any]:
    """A run as it is saved: no full page, nothing secret."""
    output = made.get("output") or ""
    shown = {
        name: made.get(name)
        for name in (
            "case",
            "mode",
            "format_set",
            "expect",
            "url",
            "format",
            "status",
            "attempts",
            "secs",
        )
    }
    shown["why"] = scrub(made["why"], key)
    if made.get("rule_status") and made["rule_status"] != made["status"]:
        shown["rule_status"] = made["rule_status"]
    if made.get("judge"):
        shown["judge"] = {
            name: scrub(str(made["judge"].get(name) or ""), key)[:600]
            for name in ("verdict", "reason", "quote", "quote_from")
        }
    if made.get("reply_file"):
        shown["reply_file"] = made["reply_file"]
    if made.get("first_attempt"):
        shown["first_attempt"] = scrub(made["first_attempt"], key)
    if made.get("note"):
        shown["note"] = made["note"]
    if made.get("raised"):
        shown["raised"] = scrub(made["raised"], key)[:600]
    shown["output_chars"] = len(output)
    shown["output_sha256"] = hashlib.sha256(output.encode("utf-8")).hexdigest()[:16]
    shown["output_head"] = scrub(output[:300], key)
    shown["http"] = [
        {
            "method": reply["method"],
            "path": re.sub(r"/(progress|snapshot)/[^/]+$", r"/\1/<id>", reply["path"]),
            "status": reply.get("status"),
            "exception": reply.get("exception"),
            "secs": reply.get("secs"),
            "body_chars": len(reply.get("body") or ""),
            "body_head": scrub((reply.get("body") or "")[:300], key),
        }
        for reply in made["http"]
    ]
    return shown


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")[:300]


def report(
    shown: List[Dict[str, Any]],
    summary: Dict[str, Any],
    known_fails: Optional[Dict[str, str]] = None,
    judge_skipped: bool = False,
) -> str:
    """The eval's result as markdown."""
    known_fails = known_fails or {}
    count, cases = summary["count"], summary["cases"]
    known = [case for case in cases if case["known_fail"]]
    lines = [
        f"## BrightDataWebFetch eval: {summary['verdict']}",
        "",
        f"**Score {summary['score']:.0%}** (needs {summary['threshold']:.0%}): "
        f"{summary['cases_passed']} of {len(cases)} cases passed.",
        "",
        f"{summary['why'][:1].upper()}{summary['why'][1:]}.",
        "",
    ]
    if judge_skipped:
        lines += ["The content judge was skipped, so no page run could pass.", ""]
    lines += [
        "| Result | Count |",
        "| - | - |",
        f"| Cases passed | {summary['cases_passed']} of {len(cases)} |",
        f"| Cases on the known fails list | {len(known)} |",
        f"| Runs, all | {summary['runs']} |",
        f"| Runs passed | {count[grading.PASS]} |",
        f"| Runs where the tool is at fault | {count[grading.OURS]} |",
        f"| Runs where Bright Data delivered no page | {count[grading.NO_PAGE]} |",
        f"| Runs where the content is not what the case expects | {count[grading.CONTENT]} |",
        f"| Runs the content judge left open | {count[grading.UNDECIDED]} |",
    ]

    def case_table(title: str, names: List[str], last: str, text) -> None:
        rows = [case for case in cases if case["case"] in names]
        if not rows:
            return
        lines.extend(["", f"### {title}", "", f"| Case | Runs passed | {last} |", "| - | - | - |"])
        for case in rows:
            passed = f"{case['passed']} of {case['runs']}"
            lines.append(f"| {case['case']} | {passed} | {_cell(text(case))} |")

    case_table("Cases below the bar", summary["below_the_bar"], "What happened", lambda c: c["why"])
    case_table("Cases the content judge left open", summary["left_open"], "Why", lambda c: c["why"])
    rows = [run for run in shown if run["status"] == grading.OURS]
    if rows:
        lines += [
            "",
            "### Runs where the tool is at fault",
            "",
            "| Case | Mode | Seconds | What happened |",
            "| - | - | - | - |",
        ]
        for run in rows:
            lines.append(f"| {run['case']} | {run['mode']} | {run['secs']} | {_cell(run['why'])} |")
    case_table(
        "Known fails, which do not block",
        [case["case"] for case in known if case["status"] != grading.PASS],
        "Why it is on the list",
        lambda c: known_fails.get(c["case"], ""),
    )
    case_table(
        "Known fails that pass now: take them off the list in cases.json",
        summary["known_fails_that_pass"],
        "Why it was on the list",
        lambda c: known_fails.get(c["case"], ""),
    )
    return "\n".join(lines) + "\n"


def _write(text: str, out: Optional[Path], name: str) -> None:
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(text, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, help="folder for results.json and summary.md")
    parser.add_argument("--workers", type=int, default=4, help="runs made at the same time")
    parser.add_argument("--only", help="run one case, by its id in cases.json")
    parser.add_argument("--no-judge", action="store_true", help="skip the browser and the judge")
    parser.add_argument("--judge-workers", type=int, default=3, help="judge calls at the same time")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a page title can hold any character
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        text = f"## BrightDataWebFetch eval: not checked\n\n{KEY_ENV} is not set.\n"
        print(text)
        _write(text, args.out, "summary.md")
        return EXIT[grading.VERDICT_NOT_CHECKED]
    # The tool reads this variable by itself; the eval gives the key to each tool it creates.
    os.environ.pop("BRIGHT_DATA_API_KEY", None)

    runs = load_runs(args.only)
    requests.sessions.Session.request = _recording_request
    try:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            made = []
            for done in pool.map(lambda run: make_run_with_retry(run, key), runs):
                made.append(done)
                print(
                    scrub(
                        f"{done['status']:8} {done['case']:22} {done['mode']:8} "
                        f"{done['secs']:6}s  {done['why'][:120]}",
                        key,
                    ),
                    flush=True,
                )
    finally:
        requests.sessions.Session.request = _send

    verdicts: Dict[str, Dict[str, Any]] = {}
    if not args.no_judge:
        work = (
            args.out if args.out is not None else Path(tempfile.mkdtemp(prefix="web-fetch-eval-"))
        )
        save_replies(made, work, key)
        verdicts = ask_judge(made, work, capture_references(work), args.judge_workers)
    apply_judge(made, verdicts)

    known_fails = load_cases().get("known_fails", {})
    # One case alone says nothing about the whole set, so --only has no threshold.
    threshold = 0.0 if args.only else load_cases()["threshold"]
    summary = grading.decide(made, known_fails, threshold)
    for case in summary["cases"]:
        case["why"] = scrub(case["why"], key)
    shown = [_shown(run, key) for run in made]
    text = report(shown, summary, known_fails, judge_skipped=args.no_judge)
    print("\n" + text)
    _write(text, args.out, "summary.md")
    _write(
        json.dumps({"summary": summary, "runs": shown}, indent=1, ensure_ascii=False),
        args.out,
        "results.json",
    )
    return EXIT[summary["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
