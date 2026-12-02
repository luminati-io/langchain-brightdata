"""The scraper search eval (evals/scraper_search) runs offline, so it runs here on every PR.

The ranking must meet the thresholds in cases.json. The oracle and shuffle rankers prove
that the grader can tell a right answer from a wrong one.
"""

import functools
import re

import pytest

from evals.scraper_search import grade as grading
from langchain_brightdata import _scraper_search as ranking

SCORES = ("in_top_5", "first_place", "absent_site_flagged")

# One search takes about 25 ms and the whole key 3 seconds, so each run is made once.
run_once = functools.lru_cache(maxsize=None)(grading.run)


@pytest.fixture(scope="module")
def key():
    return grading.load_cases()


@pytest.fixture(scope="module")
def scrapers(key):
    return grading.load_scrapers(key["catalogue_sha256"])


@pytest.fixture(scope="module")
def searches(key, scrapers):
    """Query -> what the ranking returns for it, for every case."""
    return {
        case["query"]: ranking.search_catalogue(scrapers, case["query"], grading.LIMIT)
        for case in key["cases"]
    }


def test_the_ranking_meets_all_three_thresholds(key):
    result = run_once("current")

    assert result["failures"] == []
    for name in SCORES:
        assert result["scores"][name]["rate"] >= key["thresholds"][name], name


def test_the_oracle_scores_100_percent():
    result = grading.run("oracle")

    assert [result["scores"][name]["rate"] for name in SCORES] == [1.0, 1.0, 1.0]
    assert result["misses"] == {name: [] for name in SCORES}
    assert result["failures"] == []


def test_the_shuffle_ranker_scores_under_10_percent():
    result = grading.run("shuffle")

    for name in SCORES:
        assert result["scores"][name]["rate"] < 0.10, name
    assert len(result["failures"]) == 3


def test_the_baseline_is_worse_than_the_ranking():
    current, baseline = run_once("current")["scores"], grading.run("baseline")["scores"]

    assert current["in_top_5"]["passed"] > baseline["in_top_5"]["passed"]
    assert current["first_place"]["passed"] > baseline["first_place"]["passed"]


def test_main_exits_1_when_a_threshold_is_missed(capsys):
    assert grading.main([]) == 0
    assert "PASS" in capsys.readouterr().out

    assert grading.main(["--ranker", "shuffle"]) == 1
    assert "FAIL in_top_5" in capsys.readouterr().out


def test_the_snapshot_matches_its_recorded_sha256(key):
    assert grading.snapshot_sha256() == key["catalogue_sha256"]
    assert len(key["catalogue_sha256"]) == 64


def test_a_changed_snapshot_is_refused(key):
    with pytest.raises(ValueError, match="sha256"):
        grading.load_scrapers("0" * 64)


def test_the_cases_are_the_126_from_both_halves(key):
    cases = key["cases"]

    assert len(cases) == 126
    assert len({case["n"] for case in cases}) == 126
    assert len({case["query"] for case in cases}) == 126
    assert sorted({case["split"] for case in cases}) == ["hidden", "tuning"]
    assert sum(1 for case in cases if case["split"] == "tuning") == 64
    for case in cases:
        assert sorted(case) == sorted(
            ["n", "query", "style", "acceptable", "absent_site_words", "split"]
        )
        # A case asks for a scraper, or names a site the catalogue lacks. Never both.
        assert bool(case["acceptable"]) != bool(case["absent_site_words"]), case["query"]


def test_every_acceptable_id_is_in_the_snapshot(key, scrapers):
    ids = {scraper["dataset_id"] for scraper in scrapers}

    missing = [i for case in key["cases"] for i in case["acceptable"] if i not in ids]

    assert missing == []
    assert len(scrapers) == 1304


def test_the_thresholds_are_the_three_scores(key):
    assert sorted(key["thresholds"]) == sorted(SCORES)
    assert all(0 < bar <= 1 for bar in key["thresholds"].values())
    assert key["threshold_note"]


def test_each_split_can_be_graded_alone():
    hidden, tuning = grading.run("current", "hidden"), grading.run("current", "tuning")

    assert hidden["scores"]["in_top_5"]["cases"] + tuning["scores"]["in_top_5"]["cases"] == 86
    both = hidden["scores"]["absent_site_flagged"]["cases"]
    assert both + tuning["scores"]["absent_site_flagged"]["cases"] == 40


def test_the_report_is_plain_text_with_the_scores():
    text = grading.report(run_once("current"))

    assert "  in_top_5: " in text
    assert "by style:" in text and "misses:" in text
    assert text.endswith("PASS every score meets its threshold")


# The grader reads "unmatched_words" only on the cases whose site is absent. These two
# checks read it on all 126, so a ranking that reports real words as unmatched cannot pass.


def test_every_unmatched_word_is_in_no_scraper_at_all(key, scrapers, searches):
    counts = ranking._index(scrapers)["counts"]
    wrong = []

    for case in key["cases"]:
        found = searches[case["query"]]
        assert isinstance(found["corrections"], dict), case["query"]
        for word in found["unmatched_words"]:
            holders = [
                scraper["dataset_id"]
                for scraper, count in zip(scrapers, counts)
                if ranking._matches(scraper, word, count)
            ]
            if holders or word in found["corrections"]:
                wrong.append((case["query"], word, holders[:3]))

    assert wrong == []


def test_no_word_of_a_right_first_result_is_called_unmatched(key, searches):
    # Checked with plain whole words here, not with the ranking's own matching.
    wrong = []
    graded = 0

    for case in key["cases"]:
        found = searches[case["query"]]
        first = found["results"][0] if found["results"] else None
        if not case["acceptable"] or first is None:
            continue
        if first["dataset_id"] not in case["acceptable"]:
            continue
        graded += 1
        words = set(re.findall(r"[a-z0-9]+", f"{first['name']} {first['domain']}".lower()))
        for word in case["query"].lower().split():
            if word in words and word in found["unmatched_words"]:
                wrong.append((case["query"], word, first["name"]))

    assert wrong == []
    # The check must not pass by looking at nothing.
    assert graded >= 60


def test_the_unmatched_check_can_fail(scrapers):
    # A real word reported as unmatched is seen by the same test the invariant uses.
    counts = ranking._index(scrapers)["counts"]

    def holders(word):
        pairs = zip(scrapers, counts)
        return [scraper for scraper, count in pairs if ranking._matches(scraper, word, count)]

    assert holders("amazon")
    assert holders("myspace") == []
