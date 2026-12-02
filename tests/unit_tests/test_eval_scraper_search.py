"""The scraper search eval (evals/scraper_search) runs offline, so it runs here on every PR.

The ranking must meet the thresholds in cases.json. The oracle and shuffle rankers prove
that the grader can tell a right answer from a wrong one.
"""

import pytest

from evals.scraper_search import grade as grading

SCORES = ("in_top_5", "first_place", "absent_site_flagged")


@pytest.fixture(scope="module")
def key():
    return grading.load_cases()


@pytest.fixture(scope="module")
def scrapers(key):
    return grading.load_scrapers(key["catalogue_sha256"])


def test_the_ranking_meets_all_three_thresholds(key):
    result = grading.run("current")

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
    current, baseline = grading.run("current")["scores"], grading.run("baseline")["scores"]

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
    text = grading.report(grading.run("current"))

    assert "  in_top_5: " in text
    assert "by style:" in text and "misses:" in text
    assert text.endswith("PASS every score meets its threshold")
