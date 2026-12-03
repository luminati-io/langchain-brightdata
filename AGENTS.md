# AGENTS.md

Rules for coding agents, and people, working on langchain-brightdata: LangChain tools for Bright Data's web data APIs, released to PyPI from this repository. Some files here are release machinery, so read the hard rules before touching them. Release steps are in `RELEASING.md`.

## Commands

Run from the repository root in a virtual environment (CI tests Python 3.9 and 3.13):

```sh
pip install -e ".[dev]"
python -m pytest -q
ruff check .
python scripts/release_guard.py --pr
```

All of them must pass before a PR is ready; CI runs the same commands. ruff is pinned in two places, the dev extra in `pyproject.toml` and `.github/workflows/ci.yml`: keep them in sync. The packaging pin is shared the same way by `ci.yml` and `publish.yml`.

Before a PR is ready, also run a security review of the whole diff against `main`. In Claude Code that is `/security-review`; other agents run their own equivalent. Fix each finding, or say in the PR description why it is not a problem. On GitHub, `security.yml` runs the scanners on every PR, with no API key.

## Hard rules

- Never rename the repository or `.github/workflows/publish.yml`. PyPI trusts uploads only from that file in this repository.
- Keep the PyPI upload step directly in `publish.yml`. Never move it into a reusable workflow or a composite action.
- Never add `skip-existing` to the upload step. The guard fails on any mention of it in `publish.yml`, comments included, so never write that name anywhere in that file.
- Never change `[project].name` in `pyproject.toml`. Change `[project].version` only when the maintainer asks.
- Never rewrite the version inside a workflow. The release version is the one committed in `pyproject.toml`.
- Tests stay offline. pytest-socket blocks the network and `tests/conftest.py` forces a fake API key. Never use a real key in tests.
- `tests/fixtures/` holds scrubbed recordings of real API replies. Never commit a real API key, zone name or customer data. Only a maintainer re-records them.
- `tests/unit_tests/snapshots/tool_contract.json` records what an LLM sees from each tool. Change it only on purpose (`UPDATE_TOOL_CONTRACT=1`, see `tests/unit_tests/test_tool_contract.py`) and get the diff reviewed.
- Never push `v*` tags and never approve the `pypi` environment. Releases belong to the maintainer.
- Never edit `publish.yml`, `ci.yml`, `security.yml`, `evals.yml`, `evals/web_fetch/grade.py`, `evals/web_fetch/judge/judge.mjs`, the `threshold` and the `known_fails` list in `evals/web_fetch/cases.json`, `evals/search/grade.py`, `evals/search/judge/judge.mjs`, `evals/search/judge/precheck.mjs`, the `threshold` and the `known_fails` list in `evals/search/cases.json`, the thresholds in `evals/scraper_search/cases.json`, `scripts/release_guard.py`, `RELEASING.md` or `AGENTS.md` without the maintainer's review.
- Pin every new GitHub Action by full commit SHA with a version comment, like the existing steps: `uses: owner/action@<full sha> # vX.Y.Z`.

## Where things are

- `langchain_brightdata/`: the package. `brightdata_search.py` (BrightDataSERP), `brightdata_web_fetch.py` (BrightDataWebFetch), `brightdata_scraper.py` (BrightDataWebScraperAPI and its dataset ids), `_utilities.py` (API wrappers).
- `langchain_brightdata/brightdata_search_scrapers.py`: BrightDataSearchScrapers. It reads the public scraper catalogue on docs.brightdata.com and sends no API key. `_scraper_search.py` holds its ranking, a pure function with no network.
- `langchain_brightdata/brightdata_run_scraper.py`: BrightDataRunScraper. It runs a scraper that BrightDataSearchScrapers found, through the Web Scraper API, which bills per record. The request that starts a run is sent once and never retried.
- `tests/conftest.py`: the fake key every test gets.
- `tests/unit_tests/`: offline, replay, LangChain standard, tool contract and release guard tests.
- `tests/fixtures/`: the recorded replies the replay tests serve.
- `scripts/release_guard.py`: release checks, `--pr` on every PR and `--tag` in `publish.yml`.
- `.github/workflows/ci.yml`: lint, tests, guard, and `ci-ok`, the required check.
- `.github/workflows/publish.yml`: the only workflow that uploads to PyPI.
- `evals/web_fetch/`: the live eval of BrightDataWebFetch. `cases.json` lists the pages, the bad inputs and the known fails. `run.py` calls the tool against the real API (`python -m evals.web_fetch.run`, needs `BRIGHTDATA_TEST_API_KEY`, makes paid calls). `grade.py` works out from Bright Data's replies whether the tool did its job, and holds the bar a release has to reach; it is tested offline in `tests/unit_tests/test_eval_web_fetch.py`. `capture_reference.mjs` opens each page in a real browser, and `judge/judge.mjs` is the content judge (Claude, through the `claude` CLI) that reads every page the tool returned; `node evals/web_fetch/judge/test_validate.mjs` tests its own checks offline.
- `evals/search/`: the live eval of BrightDataSERP. `cases.json` lists the searches, the inputs that must be refused and the known fails. `run.py` calls the tool against the real API (`python -m evals.search.run`, needs `BRIGHT_DATA_API_KEY`), `grade.py` holds the rules, and `judge/` holds code checks (`precheck.mjs`) and three Claude judges, one question each (`judge.mjs`). In observe mode: it reports and does not stop a release yet.
- `evals/scraper_search/`: the offline eval of the BrightDataSearchScrapers ranking. `cases.json` holds 126 labelled queries and the thresholds, `catalogue_snapshot.json` is the pinned catalogue, and `grade.py` scores the ranking (`python -m evals.scraper_search.grade`, no key, no network). `tests/unit_tests/test_eval_scraper_search.py` runs it on every PR.
- `evals/run_scraper/`: the paid live check of BrightDataRunScraper (`python -m evals.run_scraper.live_check`, needs `BRIGHT_DATA_API_KEY`; `--dry-run` calls nothing). `cases.json` holds its cases. No test and no pull request runs it; `evals.yml` runs it weekly and on demand, in observe mode: it reports and stops nothing, and a release run does not start it.
- `.github/workflows/evals.yml`: runs the evals weekly, on demand, and before every release (called by `publish.yml`). Not on pull requests.
- `.github/workflows/security.yml`: scans for secrets (gitleaks), vulnerable dependencies (pip-audit), risky code (bandit), workflow mistakes (zizmor) and CodeQL findings; `security-ok` is its one result.
- `.github/dependabot.yml`: weekly updates for the pinned actions.
