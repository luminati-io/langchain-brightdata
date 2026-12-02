# Scraper search eval

This eval measures how well `BrightDataSearchScrapers` finds the right scraper for a short query. It grades the ranking only (`langchain_brightdata/_scraper_search.py`), on a pinned copy of the catalogue. It is offline, uses no model and no API key, and gives the same answer every run.

## What it measures

126 queries, each with the scrapers a person would accept as the answer.

- `in_top_5`: an acceptable scraper is among the 5 returned.
- `first_place`: an acceptable scraper is the first one returned.
- `absent_site_flagged`: the query names a site the catalogue does not have, and the tool says so by listing the site's word in `unmatched_words`.

The first two are counted over the 86 queries whose site is in the catalogue. The third is counted over the other 40.

The thresholds are in `cases.json`. The maintainer sets them.

## How the key was made

- The queries were written without seeing the catalogue. They come in five styles: site and data type, site only, category only, sloppy wording, and obscure or absent sites.
- One labeller marked the acceptable scrapers for every query. A second, independent labeller checked 32 of them and agreed on 32 of 32.
- The cases were split in two. The `tuning` half was used to improve the ranking. The `hidden` half was kept from everyone tuning the ranking, and was run once after the code was frozen.
- `catalogue_snapshot.json` is the catalogue of 2026-12-02 (1,304 scrapers). Its sha256 is recorded in `cases.json`, and the grader refuses a file that does not match it.

## Run it

```sh
python -m evals.scraper_search.grade
```

It prints the three scores, the scores per style and every miss. The exit code is 1 when a score is under its threshold.

```sh
python -m evals.scraper_search.grade --split hidden
python -m evals.scraper_search.grade --ranker baseline
```

`--ranker` also takes `oracle` and `shuffle`. They check the grader itself: the oracle answers from the key and must score 100%, and the shuffle returns random scrapers and must score near 0. `baseline` is the first ranking, a count of matched words.

The same checks run in the unit tests (`tests/unit_tests/test_eval_scraper_search.py`), so every pull request runs this eval.
