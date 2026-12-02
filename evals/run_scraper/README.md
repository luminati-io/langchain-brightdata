# Run scraper live check

**Paid.** One full run can be billed for 17 records at most (8 cases). `--dry-run` prints the current number and calls nothing.

This check calls `BrightDataRunScraper` against the real Web Scraper API. No workflow and no test runs it: a maintainer runs it by hand, with their own key.

```sh
python -m evals.run_scraper.live_check --dry-run
BRIGHT_DATA_API_KEY=... python -m evals.run_scraper.live_check
```

It prints one row per case and exits 1 when any case fails. `--only <text>` runs the cases whose name holds that text.

## What it checks

Every check is a plain comparison, written in `cases.json`. No model judges anything.

- `status` is the expected one, and `count` equals the number of records.
- The number of records is between 1 and the limit.
- The named fields are in every record and not empty.
- No failed row is among the records.
- The answer came within the time bound and is under the length bound.
- The dead page case is `failed` with the code `dead_page`.
- The two refused cases say what to change, and bill nothing.

## The slow case

"amazon keyword, limit 10 (slow)" is expected to answer `running` first. The check then calls the tool again with the `job_id` every 30 seconds, for 5 minutes at most. Bright Data decides whether a job answers inside the first request, so a run where it did is not a failure: the row then shows `direct` and a note that the pickup was not exercised. Any case that answers `running` is picked up the same way.

## Offline tests

`tests/unit_tests/test_eval_run_scraper.py` tests the checks themselves and the dry run, with no network.
