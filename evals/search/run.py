"""Runs the BrightDataSERP eval against the live SERP API and grades it.

    BRIGHT_DATA_API_KEY=... python -m evals.search.run --out eval-results

It calls the tool on every case in `cases.json`, one call at a time. These are real, paid
calls: 60 to 90 search requests for a full run, and about 25 minutes, because one Bing
search takes close to a minute. A search case is run up to 3 times, each time with other
query words, and stops as soon as its result is decided. `--max-posts` caps the requests
of one run; a case the cap cuts off is "not checked", never a pass.

`--out` gets `results.json`, `summary.md`, `runs.jsonl` (written run by run) and every
reply in `replies/`. `--regrade` grades again what `--out` already holds and sends nothing.

Results that pass the rules are then read by the judge in `judge/` (code checks first,
then one Claude call per question: are the results about the query, do they fit the
country and language, is a direct answer true). It needs Node and the `claude` CLI;
`--no-judge` skips it, and the report says so.

Exit code 0 is "pass", 1 is "fail" (a run where the tool is at fault, a case that failed
and is not a known fail, or a score under the threshold), 2 is "not checked" (no key, or
a case still open). Anything but 0 must stop a release.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlsplit

import requests

from evals.search import grade as grading

KEY_ENV = "BRIGHT_DATA_API_KEY"
HERE = Path(__file__).parent
CASES = HERE / "cases.json"
EXIT = {grading.VERDICT_PASS: 0, grading.VERDICT_FAIL: 1, grading.VERDICT_NOT_CHECKED: 2}
# What a case expects when it does not say: the tool's own defaults.
EXPECT = {
    "engine": "google",
    "country": "us",
    "language": "en",
    "type": None,
    "device": None,
    "parse": True,
}
# Seconds. Bright Data blocks a query for 60 seconds after it fails, so the same words are
# never sent again sooner than this.
QUERY_BLOCK = 70
# The most requests one call of the tool sends: the search, and one more try.
POSTS_PER_RUN = 2
MAX_POSTS = 100
# Times the eval goes back for the runs a case is owed after the judge failed one.
MORE_ROUNDS = 2

JUDGE_SCRIPT = HERE / "judge" / "judge_runs.mjs"
# Seconds the judge may take, in all, before the eval stops waiting.
JUDGE_LIMIT = 3600


def ask_judge(items: List[Dict[str, Any]], folder: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    """The judge's answer for each item, by the item's id. One reply at a time. The judge
    never gets the Bright Data key. A judge that could not run answers nothing, and a
    run it did not answer for stays undecided: never a pass."""
    if not items or folder is None:
        return {}
    asked, answered = folder / "judge_items.json", folder / "judge_verdicts.json"
    asked.write_text(json.dumps(items, indent=1, ensure_ascii=False), encoding="utf-8")
    env = {name: value for name, value in os.environ.items() if not name.startswith("BRIGHT")}
    try:
        done = subprocess.run(
            ["node", str(JUDGE_SCRIPT), str(asked), str(answered), "1"],
            env=env,
            timeout=JUDGE_LIMIT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"the judge did not finish: {type(error).__name__}", flush=True)
        done = None
    if done is not None and done.returncode != 0:
        print(f"the judge ended with exit code {done.returncode}", flush=True)
    try:  # what it answered before it stopped still counts
        verdicts = json.loads(answered.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return verdicts if isinstance(verdicts, dict) else {}


# The judge step. Set to None (or pass --no-judge) to grade by code only.
JUDGE: Optional[Callable[[List[Dict[str, Any]], Optional[Path]], Dict[str, Dict[str, Any]]]] = (
    ask_judge
)

# The requests of the run that is being made. One call at a time, so one list is enough.
# Request headers are never recorded: they hold the API key.
_LOG: Optional[List[Dict[str, Any]]] = None
_post = requests.post
# Query words -> when a search for them last failed.
_FAILED_AT: Dict[str, float] = {}


def _recording_post(url: str, *args: Any, **kwargs: Any):
    entry: Dict[str, Any] = {
        "method": "POST",
        "path": urlsplit(url).path,
        "sent": kwargs.get("json"),
    }
    start = time.monotonic()
    try:
        response = _post(url, *args, **kwargs)
    except Exception as error:
        entry.update(
            status=None,
            exception=type(error).__name__,
            timeout=isinstance(error, requests.exceptions.Timeout),
            secs=round(time.monotonic() - start, 1),
        )
        if _LOG is not None:
            _LOG.append(entry)
        raise
    body = response.text
    entry.update(
        status=response.status_code,
        headers={
            name.lower(): value
            for name, value in response.headers.items()
            if name.lower().startswith("x-brd-")
        },
        body=body,
        body_sha256=grading.sha256(body),
        secs=round(time.monotonic() - start, 1),
    )
    if _LOG is not None:
        _LOG.append(entry)
    return response


def load_file() -> Dict[str, Any]:
    return json.loads(CASES.read_text(encoding="utf-8"))


def load_cases(only: Optional[str] = None) -> List[Dict[str, Any]]:
    """Every case of the eval, each with all its fields. `only` is one id, or several
    with commas between them."""
    file = load_file()
    cases = []
    for case in file["cases"] + file["tool_checks"]:
        case = dict(case)
        case.setdefault("outcome", grading.RESULTS)
        case["expect"] = dict(EXPECT, **case.get("expect", {}))
        cases.append(case)
    if only:
        wanted = [name.strip() for name in only.split(",")]
        cases = [case for case in cases if case["id"] in wanted]
    return cases


def trial_run(case: Dict[str, Any], number: int, trials: int, need: int) -> Dict[str, Any]:
    """Run `number` of a case, before it is made. Each run has its own query words."""
    queries = case["queries"]
    run = {
        "case": case["id"],
        "trial": number + 1,
        "trials": trials,
        "need": need,
        "mode": case.get("mode", "invoke"),
        "outcome": case["outcome"],
        "query": queries[number % len(queries)],
        "input": case.get("input", {}),
        "settings": case.get("settings", {}),
        "expect": case["expect"],
    }
    for name in ("min_results", "names", "posts", "key"):
        if name in case:
            run[name] = case[name]
    text = case.get("expect_text")
    if text:
        run["expect_text"] = text if isinstance(text, str) else text[number % len(text)]
    return run


def make_run(run: Dict[str, Any], key: str) -> Dict[str, Any]:
    """Call the tool once for `run` and return the run with what happened."""
    global _LOG
    from langchain_brightdata import BrightDataSERP

    made = dict(run)
    _LOG = []
    start = time.monotonic()
    output: Any = None
    raised = None
    try:
        settings = dict(run["settings"])
        # The grader checks that the tool returns Bright Data's reply to the character,
        # and the judge reads that reply. So the eval asks for the whole page, not for
        # the tool's default concise reply.
        settings.setdefault("response_format", "full")
        run_key = run["key"] if "key" in run else key
        if run_key is not None:
            settings["bright_data_api_key"] = run_key
        tool = BrightDataSERP(**settings)
        asked = dict(run["input"], query=run["query"])
        if run["mode"] == "ainvoke":
            output = asyncio.run(tool.ainvoke(asked))
        else:
            output = tool.invoke(asked)
    except Exception as error:
        raised = f"{type(error).__name__}: {error}"
    finally:
        log, _LOG = _LOG, None
    made.update(
        output=output if isinstance(output, str) or output is None else str(output),
        raised=raised,
        secs=round(time.monotonic() - start, 1),
        http=log,
    )
    made.update(grading.grade(made))
    return made


def not_made(run: Dict[str, Any], why: str) -> Dict[str, Any]:
    """A run that was not made. It is "not checked", never a pass."""
    return dict(
        run, output=None, raised=None, secs=0, http=[], status=grading.NOT_CHECKED, why=why, seen={}
    )


def posts_of(made: Dict[str, Any]) -> int:
    return sum(1 for entry in made["http"] if entry["method"] == "POST")


def wait_for_query(query: str) -> None:
    """Wait until words that just failed may be sent again."""
    failed_at = _FAILED_AT.get(query.lower())
    if failed_at is not None:
        left = QUERY_BLOCK - (time.monotonic() - failed_at)
        if left > 0:
            time.sleep(left)


def run_case(
    case: Dict[str, Any],
    key: str,
    trials: Optional[int],
    posts_left: int,
    done: Optional[Callable[[Dict[str, Any]], None]] = None,
    before: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Make the runs of one case, one at a time, until its result is decided. A run that
    `posts_left` has no room for is not made. `before` holds the runs the case already
    has (the judge may have failed one of them): only the runs still owed are made, and
    only those are returned."""
    case_trials = case.get("trials", 1)
    trials = case_trials if trials is None or case["outcome"] != grading.RESULTS else trials
    need = min(case.get("need", 1), trials)
    runs: List[Dict[str, Any]] = list(before or [])
    made_now: List[Dict[str, Any]] = []
    for number in range(len(runs), trials):
        if grading.case_decided(runs, need, trials):
            break
        run = trial_run(case, number, trials, need)
        if posts_left < POSTS_PER_RUN and case["outcome"] != grading.REFUSED:
            made = not_made(run, "not made: the run reached its limit of requests")
        else:
            wait_for_query(run["query"])
            made = make_run(run, key)
            posts_left -= posts_of(made)
            if any(grading.search_failed(entry) for entry in made["http"]):
                _FAILED_AT[run["query"].lower()] = time.monotonic()
        runs.append(made)
        made_now.append(made)
        if done is not None:
            done(made)
    return made_now


def scrub(text: str, key: str) -> str:
    """Take the API key and customer ids out of text that will be shown."""
    if key:
        text = text.replace(key, "<key>")
    return re.sub(r"hl_[0-9a-f]{8}", "hl_<id>", text)


# ---- what is saved ----


def _to_file(text: Optional[str], folder: Optional[Path]) -> Optional[str]:
    """Write a reply to `replies/` and return the file's name. `text` is scrubbed already."""
    if not text or folder is None:
        return None
    name = grading.sha256(text)[:16] + ".txt"
    (folder / "replies").mkdir(parents=True, exist_ok=True)
    (folder / "replies" / name).write_bytes(text.encode("utf-8"))
    return name


def saved(made: Dict[str, Any], key: str, folder: Optional[Path] = None) -> Dict[str, Any]:
    """A run as it is saved: nothing secret, and every reply in a file of its own. The
    hashes are of the texts as they arrived, the files hold them scrubbed."""
    output = made.get("output") or ""
    kept = {name: value for name, value in made.items() if name not in ("output", "http", "key")}
    if "key" in made:
        kept["key"] = None if made["key"] is None else "a wrong key"
    kept["output_chars"] = len(output)
    kept["output_sha256"] = grading.sha256(output)
    kept["output_head"] = output[:300]
    kept["http"] = []
    for entry in made["http"]:
        body = entry.get("body") or ""
        shown = {name: value for name, value in entry.items() if name != "body"}
        shown["body_chars"] = len(body)
        shown["body_head"] = body[:300]
        kept["http"].append(shown)
    # One pass over everything that is written, so no field can be forgotten.
    kept = json.loads(scrub(json.dumps(kept, ensure_ascii=False), key))
    kept["output_file"] = _to_file(scrub(output, key), folder)
    for shown, entry in zip(kept["http"], made["http"]):
        shown["body_file"] = _to_file(scrub(entry.get("body") or "", key), folder)
    return kept


def load_saved(folder: Path) -> List[Dict[str, Any]]:
    """The runs a folder holds, with their replies read back in, ready to grade again."""

    def read(name: Optional[str]) -> str:
        return (folder / "replies" / name).read_bytes().decode("utf-8") if name else ""

    runs = []
    for line in (folder / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        run = json.loads(line)
        if run["status"] != grading.NOT_CHECKED:
            run["output"] = read(run.get("output_file")) or None
            for entry in run["http"]:
                if entry.get("status") is not None:
                    entry["body"] = read(entry.get("body_file"))
            run.update(grading.grade(run))
        runs.append(run)
    return runs


# ---- the judge ----


def judge_items(made: List[Dict[str, Any]], folder: Optional[Path]) -> List[Dict[str, Any]]:
    """The runs a judge is asked about, by the run's number."""
    items = []
    for number, run in enumerate(made):
        if "judge" not in run and grading.needs_judge(run):  # a run is judged once
            file = run.get("output_file")
            items.append(
                {
                    "id": str(number),
                    "case": run["case"],
                    "query": run["query"],
                    "expect": run["expect"],
                    "seen": run.get("seen"),
                    "reply_path": str(folder / "replies" / file) if folder and file else None,
                }
            )
    return items


def apply_judge(made: List[Dict[str, Any]], verdicts: Dict[str, Dict[str, Any]]) -> None:
    """Give every run the judge was asked about its final status."""
    for number, run in enumerate(made):
        if "judge" not in run and grading.needs_judge(run):
            answer = verdicts.get(str(number))
            answer = answer if isinstance(answer, dict) else None
            run["rule_status"], run["judge"] = run["status"], answer
            run.update(grading.judged(run, answer))


# ---- what is shown ----


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")[:300]


def report(
    runs: List[Dict[str, Any]],
    summary: Dict[str, Any],
    known_fails: Optional[Dict[str, str]] = None,
    judge_used: bool = False,
) -> str:
    """The eval's result as markdown."""
    known_fails = known_fails or {}
    count, cases = summary["count"], summary["cases"]
    known = [case for case in cases if case["known_fail"]]
    score = (
        f"**Score {summary['score']:.0%}** (needs {summary['threshold']:.0%}): "
        f"{summary['cases_passed']} of {summary['search_cases']} search cases passed."
    )
    if not summary["threshold"]:
        score += " No threshold applies to this run."
    lines = [
        f"## BrightDataSERP eval: {summary['verdict']}",
        "",
        score,
        "",
        f"**Tool faults: {summary['tool_faults']}** (must be 0).",
        "",
        f"{summary['why'][:1].upper()}{summary['why'][1:]}.",
        "",
    ]
    if not judge_used:
        lines += ["No judge: every run was graded by code only.", ""]
    posts = sum(len(run["http"]) for run in runs)
    lines += [
        "| Result | Count |",
        "| - | - |",
        f"| Search cases passed | {summary['cases_passed']} of {summary['search_cases']} |",
        f"| Tool checks passed | "
        f"{sum(1 for c in cases if not c['search'] and c['status'] == grading.PASS)} of "
        f"{len(cases) - summary['search_cases']} |",
        f"| Cases on the known fails list | {len(known)} |",
        f"| Runs made | {summary['runs']} |",
        f"| Runs passed | {count[grading.PASS]} |",
        f"| Runs where the tool is at fault | {count[grading.OURS]} |",
        f"| Runs where the service failed | {count[grading.SERVICE]} |",
        f"| Runs a judge left open | {count[grading.UNDECIDED]} |",
        f"| Runs not made | {count[grading.NOT_CHECKED]} |",
        f"| Requests sent | {posts} |",
    ]

    def case_table(title: str, names: List[str], last: str, text) -> None:
        rows = [case for case in cases if case["case"] in names]
        if not rows:
            return
        lines.extend(["", f"### {title}", "", f"| Case | Runs passed | {last} |", "| - | - | - |"])
        for case in rows:
            passed = f"{case['passed']} of {case['runs']}"
            lines.append(f"| {case['case']} | {passed} | {_cell(text(case))} |")

    rows = [run for run in runs if run["status"] == grading.OURS]
    if rows:
        lines += [
            "",
            "### Runs where the tool is at fault",
            "",
            "| Case | Query | Seconds | What happened |",
            "| - | - | - | - |",
        ]
        for run in rows:
            lines.append(
                f"| {run['case']} | {_cell(run['query'])} | {run['secs']} | {_cell(run['why'])} |"
            )
    case_table("Cases that failed", summary["failed"], "What happened", lambda c: c["why"])
    case_table("Cases still open", summary["left_open"], "Why", lambda c: c["why"])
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
    lines += [
        "",
        "### Every case",
        "",
        "| Case | Result | Runs passed | Results with the query's words | First miss |",
        "| - | - | - | - | - |",
    ]
    for case in cases:
        share = "" if case["share"] is None else f"{case['share']:.0%}"
        lines.append(
            f"| {case['case']} | {case['status'].replace('_', ' ')} | "
            f"{case['passed']} of {case['runs']} | {share} | {_cell(case['why'])} |"
        )
    return "\n".join(lines) + "\n"


def _write(text: str, out: Optional[Path], name: str) -> None:
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / name).write_text(text, encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, help="folder for results.json, summary.md, replies")
    parser.add_argument("--only", help="run only these cases: ids from cases.json, with commas")
    parser.add_argument("--trials", type=int, help="runs of each search case, at most")
    parser.add_argument("--max-posts", type=int, default=MAX_POSTS, help="requests, at most")
    parser.add_argument("--regrade", action="store_true", help="grade again what --out holds")
    parser.add_argument("--no-judge", action="store_true", help="grade by code only")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # a query can hold any character
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    key = os.environ.get(KEY_ENV, "").strip()
    if args.regrade:
        if args.out is None:
            parser.error("--regrade needs --out")
        key = ""
        kept = load_saved(args.out)
    elif not key:
        text = f"## BrightDataSERP eval: not checked\n\n{KEY_ENV} is not set.\n"
        print(text)
        _write(text, args.out, "summary.md")
        return EXIT[grading.VERDICT_NOT_CHECKED]
    else:
        # The tool reads this variable by itself; the eval gives the key to each tool it
        # creates, so that the case with no key really has none.
        os.environ.pop(KEY_ENV, None)
        _write("", args.out, "runs.jsonl")
        kept = []

        def done(made: Dict[str, Any]) -> None:
            run = saved(made, key, args.out)
            kept.append(run)
            if args.out is not None:
                with (args.out / "runs.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(run, ensure_ascii=False) + "\n")
            print(
                f"{run['status']:11} {run['case']:20} {run['trial']}/{run['trials']} "
                f"{run['secs']:6}s  {run['why'][:140]}",
                flush=True,
            )

        requests.post = _recording_post
        try:
            for case in load_cases(args.only):
                posts_left = args.max_posts - sum(len(run["http"]) for run in kept)
                run_case(case, key, args.trials, posts_left, done)
        finally:
            requests.post = _post

    judge_used = JUDGE is not None and not args.no_judge and args.out is not None
    if judge_used:
        for run in kept:  # --regrade: what an earlier judge said is asked again
            run.pop("judge", None)
        apply_judge(kept, JUDGE(judge_items(kept, args.out), args.out) or {})
        # A case stops as soon as the rules have the passes it needs. When the judge then
        # fails one of those runs, the case is owed the runs it did not make.
        for _ in range(MORE_ROUNDS if key else 0):
            added = 0
            requests.post = _recording_post
            try:
                for case in load_cases(args.only):
                    mine = [run for run in kept if run["case"] == case["id"]]
                    if not mine or grading.case_status(mine) != grading.NOT_CHECKED:
                        continue
                    posts_left = args.max_posts - sum(len(run["http"]) for run in kept)
                    added += len(run_case(case, key, args.trials, posts_left, done, mine))
            finally:
                requests.post = _post
            if not added:
                break
            apply_judge(kept, JUDGE(judge_items(kept, args.out), args.out) or {})
    for run in kept:  # the replies are in files; results.json does not carry them
        run.pop("output", None)
        for entry in run["http"]:
            entry.pop("body", None)

    file = load_file()
    known_fails = file.get("known_fails", {})
    # A few cases alone say nothing about the whole set, so --only has no threshold.
    threshold = 0.0 if args.only else file["threshold"]
    summary = grading.decide(kept, known_fails, threshold)
    for case in summary["cases"]:
        case["why"] = scrub(case["why"], key)
    text = report(kept, summary, known_fails, judge_used)
    print("\n" + text)
    _write(text, args.out, "summary.md")
    _write(
        json.dumps({"summary": summary, "runs": kept}, indent=1, ensure_ascii=False),
        args.out,
        "results.json",
    )
    return EXIT[summary["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
