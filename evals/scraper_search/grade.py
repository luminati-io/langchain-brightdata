"""Grades the scraper search of BrightDataSearchScrapers. Offline, no model, no clock.

    python -m evals.scraper_search.grade
    python -m evals.scraper_search.grade --ranker baseline --split hidden

It runs every query in cases.json through the ranking, on the pinned catalogue in
catalogue_snapshot.json, and gives three scores:

- in_top_5: an acceptable scraper is among the 5 returned.
- first_place: an acceptable scraper is the first one returned.
- absent_site_flagged: for a site the catalogue does not have, every word that names
  the site is in "unmatched_words".

The first two are counted over the cases whose site is in the catalogue, the third over
the cases whose site is not. The exit code is 1 when a score is under its threshold.

Rankers: "current" is langchain_brightdata._scraper_search.search_catalogue. The other
three are there to check the grader itself: "baseline" counts matched words, "oracle"
answers from the key and must score 100%, "shuffle" returns random scrapers and must
score near 0.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from langchain_brightdata._scraper_search import search_catalogue

HERE = Path(__file__).parent
CASES = HERE / "cases.json"
SNAPSHOT = HERE / "catalogue_snapshot.json"
LIMIT = 5
RANKERS = ("current", "baseline", "oracle", "shuffle")
# Score name -> the row field it counts and the kind of case it is counted over.
SCORES = {
    "in_top_5": ("top5", "find"),
    "first_place": ("top1", "find"),
    "absent_site_flagged": ("flagged", "absent"),
}

Ranker = Callable[..., Dict[str, Any]]


def load_cases() -> Dict[str, Any]:
    """cases.json: the thresholds, the snapshot's sha256 and the cases."""
    return json.loads(CASES.read_text(encoding="utf-8"))


def snapshot_sha256() -> str:
    return hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()


def load_scrapers(expected_sha256: str) -> List[Dict[str, Any]]:
    """The pinned catalogue. Raises ValueError when the file is not the one the key was made on."""
    found = snapshot_sha256()
    if found != expected_sha256:
        raise ValueError(
            f"{SNAPSHOT.name} has sha256 {found}, and cases.json records {expected_sha256}. "
            "The key was labelled on the recorded file, so the scores would mean nothing."
        )
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))["scrapers"]


def baseline(scrapers: list, query: str, limit: int = LIMIT) -> Dict[str, Any]:
    """The first ranking: the number of query words found anywhere in the name or domain."""
    words = query.lower().split()
    scored = []
    for scraper in scrapers:
        text = f"{scraper['name']} {scraper['domain']}".lower()
        score = sum(
            1
            for word in words
            if (word in scraper["dataset_id"].lower() if word.startswith("gd_") else word in text)
        )
        if score:
            scored.append((-score, scraper["name"].lower(), scraper))
    scored.sort(key=lambda hit: (hit[0], hit[1]))
    everything = " ".join(f"{scraper['name']} {scraper['domain']}".lower() for scraper in scrapers)
    return {
        "results": [scraper for _, _, scraper in scored[:limit]],
        "unmatched_words": [word for word in words if word not in everything],
    }


def ranker(name: str, cases: List[Dict[str, Any]], scrapers: List[Dict[str, Any]]) -> Ranker:
    """The search function called `name`. See RANKERS."""
    if name == "current":
        return search_catalogue
    if name == "baseline":
        return baseline
    if name == "oracle":
        key = {case["query"]: case for case in cases}
        by_id = {scraper["dataset_id"]: scraper for scraper in scrapers}

        def oracle(scrapers: list, query: str, limit: int = LIMIT) -> Dict[str, Any]:
            case = key[query]
            return {
                "results": [by_id[i] for i in case["acceptable"][:1]],
                "unmatched_words": list(case["absent_site_words"]),
            }

        return oracle
    if name == "shuffle":
        # A fixed seed: the same "random" answers every run.
        rng = random.Random(7)

        def shuffle(scrapers: list, query: str, limit: int = LIMIT) -> Dict[str, Any]:
            return {"results": rng.sample(scrapers, limit), "unmatched_words": []}

        return shuffle
    raise ValueError(f'ranker must be one of {", ".join(RANKERS)}, not "{name}"')


def grade(
    search: Ranker, cases: List[Dict[str, Any]], scrapers: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """One row per case: what was returned and whether it is right."""
    rows = []
    for case in cases:
        out = search(scrapers, case["query"], LIMIT)
        ids = [scraper["dataset_id"] for scraper in out["results"]][:LIMIT]
        row = {
            "n": case["n"],
            "query": case["query"],
            "style": case["style"],
            "split": case.get("split"),
            "returned": ids,
        }
        if case["acceptable"]:
            row["kind"] = "find"
            row["top5"] = any(i in case["acceptable"] for i in ids)
            row["top1"] = bool(ids) and ids[0] in case["acceptable"]
        else:
            row["kind"] = "absent"
            unmatched = [word.lower() for word in out.get("unmatched_words", [])]
            row["unmatched_words"] = unmatched
            row["flagged"] = all(word.lower() in unmatched for word in case["absent_site_words"])
        rows.append(row)
    return rows


def _rate(rows: List[Dict[str, Any]], field: str) -> Dict[str, Any]:
    passed = sum(1 for row in rows if row[field])
    return {"passed": passed, "cases": len(rows), "rate": passed / len(rows) if rows else 0.0}


def summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The three scores, each as passed / cases / rate, the scores per style and the misses."""
    scores = {}
    by_style: Dict[str, Dict[str, Any]] = {}
    misses: Dict[str, List[Dict[str, Any]]] = {}
    for name, (field, kind) in SCORES.items():
        mine = [row for row in rows if row["kind"] == kind]
        scores[name] = _rate(mine, field)
        misses[name] = [row for row in mine if not row[field]]
        for style in sorted({row["style"] for row in mine}):
            of_style = [row for row in mine if row["style"] == style]
            by_style.setdefault(style, {})[name] = _rate(of_style, field)
    return {"scores": scores, "by_style": by_style, "misses": misses}


def failures(result: Dict[str, Any], thresholds: Dict[str, float]) -> List[str]:
    """One sentence per score that is under its threshold. Empty when the eval passes."""
    failed = []
    for name, bar in thresholds.items():
        score = result["scores"][name]
        if not score["cases"]:
            failed.append(f"{name}: no case was graded")
        elif score["rate"] < bar:
            failed.append(
                f"{name}: {score['passed']}/{score['cases']} ({score['rate']:.0%}) "
                f"is under the threshold {bar:.0%}"
            )
    return failed


def run(name: str = "current", split: Optional[str] = None) -> Dict[str, Any]:
    """Grade one ranker on the cases of one split, or on all of them."""
    key = load_cases()
    scrapers = load_scrapers(key["catalogue_sha256"])
    cases = [case for case in key["cases"] if split in (None, case["split"])]
    result = summary(grade(ranker(name, cases, scrapers), cases, scrapers))
    result["ranker"] = name
    result["failures"] = failures(result, key["thresholds"])
    return result


def _fraction(score: Dict[str, Any]) -> str:
    return f"{score['passed']}/{score['cases']} ({score['rate']:.0%})"


def report(result: Dict[str, Any]) -> str:
    """The result as the text main() prints."""
    lines = [f"ranker: {result['ranker']}"]
    for name, score in result["scores"].items():
        lines.append(f"  {name}: {_fraction(score)}")
    lines.append("by style:")
    for style, scores in result["by_style"].items():
        parts = ", ".join(f"{name} {_fraction(score)}" for name, score in scores.items())
        lines.append(f"  {style}: {parts}")
    lines.append("misses:")
    for name, rows in result["misses"].items():
        for row in rows:
            got = row["returned"][:3] if row["kind"] == "find" else row["unmatched_words"]
            lines.append(f"  {name}: n{row['n']} \"{row['query']}\" -> {got}")
    for failure in result["failures"]:
        lines.append(f"FAIL {failure}")
    if not result["failures"]:
        lines.append("PASS every score meets its threshold")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Grade the scraper search. Offline.")
    parser.add_argument("--ranker", choices=RANKERS, default="current")
    parser.add_argument("--split", choices=("tuning", "hidden"), default=None)
    args = parser.parse_args(argv)
    result = run(args.ranker, args.split)
    print(report(result))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
