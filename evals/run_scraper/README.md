# Run scraper live check

**Paid.** One full run is expected to be billed for 17 records (8 cases). That is not a cap Bright Data keeps to: a case fails when Bright Data serves it more records than its `bills_at_most`. `--dry-run` prints the current number and calls nothing.

This check calls `BrightDataRunScraper` against the real Web Scraper API. No test and no pull request runs it. The `run scraper live check (observe)` job of `.github/workflows/evals.yml` runs it once a week and on demand (Run workflow), with the repository's test key. It is in observe mode: its result stops no merge and no release, and a release run does not start it. A maintainer can also run it by hand, with their own key.

```sh
python -m evals.run_scraper.live_check --dry-run
BRIGHT_DATA_API_KEY=... python -m evals.run_scraper.live_check
```

It prints one row per case and exits 1 when any case fails. `--only <text>` runs the cases whose name holds that text. Before any call it checks that every case in `cases.json` holds what its checks read; if one does not, or no case name holds the `--only` text, it calls nothing and exits 2.

## What it checks

Every check is a plain comparison, written in `cases.json`. No model judges anything.

- `status` is the expected one, and `count` equals the number of records.
- The number of records is between 1 and the limit.
- Bright Data served no more records than the case's `bills_at_most`. These are counted in Bright Data's own replies, before the tool applies its limit.
- The named fields are in every record and not empty.
- No failed row is among the records.
- The answer came within the time bound and is under the length bound.
- The dead page case is `failed` with the code `dead_page`.
- The two refused cases say what to change, and are expected to bill nothing.

## The slow case

"amazon keyword, limit 10 (slow)" is expected to answer `running` first. The check then calls the tool again with the `job_id` every 30 seconds, until 5 minutes have passed since the first call: the last pickup starts within those 5 minutes and can take up to a minute more. A pickup that gets no answer or a server error is made again the same way, since the job is not lost and asking is free. Bright Data decides whether a job answers inside the first request, so a run where it did is not a failure: the row then shows `direct` and a note that the pickup was not exercised. Any case that answers `running` is picked up the same way.

## Offline tests

`tests/unit_tests/test_eval_run_scraper.py` tests the checks themselves and the dry run, with no network.
