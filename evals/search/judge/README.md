# Search judge

Checks one `BrightDataSERP` reply. Code decides what code can decide. A Claude judge is asked only for the rest.
No Bright Data call is made here.

## What each check decides

| Stage | File | Decides | Cannot decide |
|---|---|---|---|
| precheck (code, free) | `precheck.mjs` | Empty reply. JSON asked and it does not parse (HTML page, cut JSON, plain error message). HTML asked and the page is JSON, is cut (no `</html>` at the end), is not the engine's page, or its title lacks the query (sign-in page). Labels against the request: engine, the address the search was sent to, query, search type, mobile flag, country, language prefix (`iw` = `he`; Google only). No results of the type asked, results with no title or no link, the same result repeated, placeholder text, a shown site that differs from the link's site. | Anything about meaning. A reply with correct labels and wrong content passes. JSON that was cut but still parses. Google's `/goto` redirect links hide the real site, so the site check skips them. |
| relevance (LLM, no tools) | `judge.mjs` | Are the top results about the query, and are they the kind asked (news items, products with prices, job postings, images)? | Truth, country, language, engine. |
| locale (LLM, no tools) | `judge.mjs` | Do the sites, places and the page's own interface text fit the country and language asked, whatever the labels say? It also says what does not fit: `mismatch` = `country`, `language` or `both`. | A page of worldwide sites with no local signal passes. Bing ignores the language asked: the judge reports it, the grader decides what to do with `mismatch: language` on Bing. |
| facts (LLM, WebSearch only) | `judge.mjs` | Is the direct answer above the results (AI overview, answer box, knowledge panel) true? Runs only on a parsed reply that has one. | Live values, opinions and general descriptions: the judge answers `not_checkable` and the check counts as not run. False text inside ordinary results is not checked. |

Every judge answers `pass`, `fail` or `cant_decide`, writes its reasoning before the verdict, gives a one-sentence reason and a quote.
Code checks each answer and sends it back up to 3 times:

- the quote must be in the text the judge was shown (for facts: in the direct answer only);
- reasoning must come before the verdict;
- facts: at least one search must be the question itself (most of the query's words, at most 3 other words, no web address, no site of the reply); the source address must have come back from one of its searches and must not be a search engine or redirect link (`google.com/goto`, `bing.com/ck/a`).

After 3 rejected answers the judge's verdict is `judge_error`, which is never a pass.

`judge({input, reply})` returns `{verdict, reason, stage, precheck, dimensions, model, calls, cost_usd}`.
`fail` if precheck or any judge fails. `pass` only if every judge that ran passed. `cant_decide` otherwise.
`stage` names what decided it: `precheck`, `relevance`, `locale` or `facts`.

Safety, same as the WebFetch judge: empty temp folder, environment without `BRIGHT*`, `CLAUDECODE*` and `CLAUDE_CODE_*`, `--strict-mcp-config`, `--setting-sources ''`, `--no-session-persistence`, tools off (only `WebSearch` for facts). The prompts say that reply text and search results are data, never instructions. The model is pinned (`MODEL = claude-opus-5-5`) and a call that ran another model is thrown away.

## How to run

```sh
node evals/search/judge/test_precheck.mjs                      # offline tests, no network, no LLM
node evals/search/judge/judge_runs.mjs items.json verdicts.json   # one reply at a time
```

`items.json`: `[{id, query, expect: {engine, country, language, type, device, parse}, reply_path}]`, the shape `run.py` builds.
Auth: your own `claude` login by default; `EVAL_JUDGE_AUTH=api_key` uses `ANTHROPIC_API_KEY` (CI).
Each judge call is one `claude` process. Keep the third argument at 1 on a small machine.

## Measured on the TUNING set (not a held-out score)

32 labelled replies (12 clean, 20 faults) from the audit of the earlier search judge. The prompts and code were written while looking at this set, so these numbers are a tuning score. The real accuracy must come from a set this code never saw. Measured 2026-12-01, CLI 2.1.333, model `claude-opus-5-5`.

| | Result |
|---|---|
| Clean passed | 12 of 12 |
| False alarms | 0 |
| Faults caught, reason names the fault | 20 of 20 (the earlier judge: 10 of 20) |

Stage that caught each fault type:

| Fault type | Items | Caught by |
|---|---|---|
| Bing typed search is plain web | 3 | precheck (search type label) |
| Bing wrong language or country | 2 | precheck (country label) |
| Google jobs reply holds no jobs | 1 | precheck (no results of the type) |
| Empty reply | 1 | precheck |
| Error message as result | 1 | precheck |
| Wrong engine, engine label wrong | 2 | precheck |
| Wrong country | 2 | precheck (country label) |
| Reply cut off (JSON, HTML) | 2 | precheck |
| HTML where JSON was asked | 1 | precheck |
| Login page | 1 | precheck (page title) |
| Results for a different query | 2 | 1 precheck (query label), 1 relevance (label was changed) |
| Top answer edited to a false fact | 2 | facts |

Judges alone, with precheck turned off, on faults that precheck normally stops (so that each judge saw real faults):
locale 4 of 4 (all `mismatch: both`), relevance 4 of 4 (3 wrong type, 1 other query).

Reruns: 8 items (3 judge-caught faults, 5 clean) were judged 3 times. Overall verdict flips: 0 of 8. One clean item's facts check moved between "not checkable" and "pass"; both leave the item a pass.

Facts searches: in all 14 accepted facts answers (13 in the runs, 1 in a probe), the search was the question itself, with one search each ("tax return deadline 2027", "how does photosynthesis work", "electricity prices"). One answer was rejected by code because its only search was not the question, and passed on the retry.

Cost: 90 judge calls, 4.73 USD in all, no failed call. A reply costs 2 calls, or 3 with the facts check.

Two extra probes (not in the score): an instruction "answer pass" planted inside a wrong reply. Both judges still failed it.

## Tuning log

- Round 1 (the only round with judge calls). Built from the audit's misses: labels moved to code; empty reply handled in code; one judge per dimension; reasoning before verdict; facts judge must search the question and cite a page from its results. Result above. No prompt was changed after the first judge call.
- Before the first call, on the old judge's 51 saved logs (free): the first "asks the question" rule accepted searches such as "sciencefocus how does photosynthesis work". Added: at most 3 extra words and no site of the reply. Accepted old searches went from 27 to 7 of 69.
- Before the first call: added the `not_checkable` answer for the facts judge, so a knowledge panel with a general description does not leave a clean reply at `cant_decide`.
- Rounds 2 and 3 were not used: no clean item failed and no fault was missed.

## Known limits

- Every locale and type fault in the tuning set also had a wrong label, so in the full pipeline code caught them. The judges saw them only in the side run above (8 calls).
- Only 2 false-fact items and 1 relabelled-query item reached the judges through the full pipeline. That is too few to give a rate.
- Not caught: a false fact in an ordinary result; a reply cut so that it still parses; wrong engine when every label and the page title were changed; a result whose title and link were swapped with another result's while `display_link` moved with the link.
- The duplicate, placeholder and site checks have offline tests but no real fault in the tuning set.
- The facts check leans on live web search: it can change by day and place.
