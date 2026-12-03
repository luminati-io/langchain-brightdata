<div align="center">

# langchain-brightdata

**LangChain integration for Bright Data's web data APIs**

[![PyPI version](https://img.shields.io/pypi/v/langchain-brightdata?color=blue)](https://pypi.org/project/langchain-brightdata/)
[![Python](https://img.shields.io/pypi/pyversions/langchain-brightdata)](https://pypi.org/project/langchain-brightdata/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Downloads](https://img.shields.io/pypi/dm/langchain-brightdata)](https://pypi.org/project/langchain-brightdata/)

[Installation](#installation) •
[Quick Start](#quick-start) •
[Tools](#tools) •
[Configuration](#configuration) •
[Resources](#resources)

</div>

---

## Overview

**langchain-brightdata** provides LangChain tools for [Bright Data](https://brightdata.com)'s web data APIs, enabling your AI agents to:

- **Search** - Query search engines with geo-targeting and language customization
- **Fetch** - Read any web page, including bot-protected ones
- **Scrape** - Extract structured data from Amazon, LinkedIn, and 100+ domains
- **Search scrapers** - Look up the ready-made scraper for a site and the inputs it needs

---

## Installation

```bash
pip install langchain-brightdata
```

**Requirements:** Python 3.9+

---

## Quick Start

### 1. Get your API key

Sign up at [Bright Data](https://brightdata.com) and get your API key from the dashboard.

### 2. Set up authentication

```python
import os
os.environ["BRIGHT_DATA_API_KEY"] = "your-api-key"
```

Or pass it directly:

```python
from langchain_brightdata import BrightDataSERP
tool = BrightDataSERP(bright_data_api_key="your-api-key")
```

### 3. Use with LangChain agents

```python
from langchain_brightdata import BrightDataSERP, BrightDataWebFetch, BrightDataWebScraperAPI
from langchain.agents import initialize_agent, AgentType
from langchain_openai import ChatOpenAI

# Initialize tools
tools = [
    BrightDataSERP(),
    BrightDataWebFetch(),
    BrightDataWebScraperAPI()
]

# Create agent
llm = ChatOpenAI(model="gpt-4")
agent = initialize_agent(tools, llm, agent=AgentType.OPENAI_FUNCTIONS)

# Run
agent.run("Search for the latest AI news and summarize the top result")
```

---

## Tools

### BrightDataSERP

Search engine results with geo-targeting and customization.

```python
from langchain_brightdata import BrightDataSERP

serp = BrightDataSERP()

# Simple search
results = serp.invoke("latest AI research")

# Advanced search
results = serp.invoke({
    "query": "electric vehicles",
    "country": "de",
    "language": "de",
    "search_type": "nws"
})

# The next page: pass the next_start value of the reply
page_2 = serp.invoke({"query": "latest AI research", "start": 10})
```

The reply is compact JSON text that holds the results only, each with its `title`, `link` and `description`. Spread out, it looks like this:

```json
{
  "organic": [
    {"link": "https://example.com/", "title": "Example", "description": "What the page says."}
  ],
  "next_start": 10,
  "omitted": ["general", "input", "navigation", "pagination", "related"]
}
```

- `organic` holds every result of the page that has a link or a title. A shopping, news or image search returns its results in the same list and the same shape. A product has no description of its own, so its description is its price and shop.
- A jobs search returns Google's regular web results today. The page's box of jobs, when it has one, comes first in `organic`.
- `next_start` is the search engine's own start of the next page. Pass it as `start` to get that page. It is left out when there is no next page.
- On Google shopping and image searches, `next_start` is Google's start of page 2 (10), not a count of items: page 1 holds about 40 products, or 50 to 100 images. Checked live on 2026-12-03: page 2 repeated 3 of its 40 products and none of its 100 images, and named no next page, so its reply has no `next_start`.
- `omitted` names the parts of Bright Data's page that were left out, such as `popular_products`, `knowledge` or `ai_overview`.
- `note` is there only when items were left out because they had no link and no title. It says how many.

A page with other parts but no results, such as a knowledge panel only, gives an empty `organic` list and names those parts in `omitted`. A page that holds only its frame (`general`, `input`, `navigation`, `pagination`) is an error that says the page has no results in it. A JSON reply that is not a page of results, such as one with an `error` part, is an error that names the reply's top-level keys.

To get Bright Data's whole parsed page instead, unchanged, create the tool with `reply_format="full"`. That page holds embedded images and can be very large: a Google shopping search has come back as more than a million characters.

```python
serp = BrightDataSERP(reply_format="full")
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `query` | str | required | Search query |
| `search_engine` | str | `"google"` | Search engine (`google` or `bing`) |
| `country` | str | `"us"` | Two-letter country code. On Bing it is followed most of the time, not always |
| `language` | str | `"en"` | Language code. Google only in practice: Bing answers in the language of the country |
| `search_type` | str | `None` | Google only. `None` (web), `"isch"` (images), `"shop"`, `"nws"` (news), `"jobs"` |
| `device_type` | str | `None` | `None` (desktop), `"mobile"`, `"ios"`, `"android"` |
| `start` | int | `None` | Where the page of results starts: the `next_start` value of the previous reply. A whole number from 0 to 1000 |

Every parameter above except `query` and `start` can also be set when the tool is created, as the default for every search. The settings below are set when the tool is created only. A search call, and so the model, cannot change them:

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `reply_format` | str | `"concise"` | `"concise"`: the results only, as compact JSON. `"full"`: Bright Data's whole parsed page, unchanged |
| `parse_results` | bool | `True` | Parsed results. `False` returns the raw HTML page |
| `zone` | str | `"serp"` | The SERP API zone to search through |

**Changed in the next release**

- The default reply has changed. In 0.2.0, the tool's own `parse_results` default was False, while its input schema said True. So a search call that did not set `parse_results` got the raw HTML page on langchain-core older than 1.2.5. That includes every install on Python 3.9. On langchain-core 1.2.5 or newer, it got Bright Data's parsed page. A call with plain text, such as `invoke("pizza")`, got the raw HTML page on every version. Now the tool's `parse_results` default is True, and the default reply is concise: the results only, each with its title, link and description. To get Bright Data's parsed page, unchanged, create the tool with `reply_format="full"`. To get the raw HTML page, create it with `parse_results=False`.
- `parse_results` is no longer an input of a search call, and the model is not offered it. Set it when the tool is created: `BrightDataSERP(parse_results=False)`. A call that still passes the value the tool follows anyway, such as `{"query": "...", "parse_results": True}` (the way to get JSON in 0.2.0), still works and gets a deprecation warning. A call that passes the other value is refused with a message that names the setting.
- `start` is a new input. It pages through the results.

Each search returns about 10 results. `results_count` no longer does anything, because Google and Bing stopped letting a request choose the number of results. It is still accepted so existing code keeps working, and will be removed in 0.4.0.

---

### BrightDataWebFetch

Read one web page, including pages that block ordinary requests. It needs only an API key: no zone is used or created.

```python
from langchain_brightdata import BrightDataWebFetch

fetch = BrightDataWebFetch()

# Markdown by default
content = fetch.invoke({"url": "https://example.com"})

# Plain text
content = fetch.invoke({"url": "https://example.com", "format": "text"})
```

A model can ask for markdown or plain text. The page source is far larger than the page a person reads, so only a developer can choose it, when creating the tool:

```python
fetch = BrightDataWebFetch(format="html")
```

A tool created with `format` always returns that format. The model is not offered a choice, and an input that asks for another format is refused: `This tool always returns "html": the format cannot be changed in the input. Got "text".` Set `format` when creating the tool: assigning it later does not change what the model is offered.

#### Long pages

A page is never changed, cleaned or summarised. A page of up to 40,000 characters comes back whole, exactly as Bright Data sent it. A longer page comes in parts: each part is a slice of the page, cut on a line break in the later half of the part (or at the limit when there is none, so a part is never just a few characters), followed by one line that says where it ends and how to read on:

```
[Page continues: this is characters 0 to 39812 of 173602. To read on, call again with the same url and start=39812.]
```

The model then calls the tool again with that `start`. The last part ends with `[End of page: this is characters 159404 to 173602 of 173602. The page is complete.]`. The parts, put together in order without those lines, are the page. Every number is written without separators, so it can be passed back as it is.

Reading the next part sends no new request: the tool keeps the last 5 long pages it read in memory, each for 10 minutes after it was last read, so a part is cut from the same text as the one before it and the page is not paid for twice. The bound is the number of pages, not their size: up to 5 pages of any size, for each tool. A copy of a tool starts with no pages. A page is held under its URL without the `#fragment`; nothing else is normalised, so `/page` and `/page/` are two pages.

When a part is asked for and the page is no longer held, the page is read again (one request). A page can change between two reads, so the reply says so in its last line:

```
[Page continues: this is characters 39812 to 79650 of 173655. The page was read again, so this part may not line up exactly with the one before. To read on, call again with the same url and start=79650.]
```

If `start` is past the end of the page as it is now, the refusal says the page was read again and gives its new length. A call without `start` always reads the page anew; if that finds another text than the one held, later parts say `This page changed when it was last read from the top: a start from an earlier reply may not line up.`

To change the size of a part, or to get every page whole whatever its size, set `max_chars` when creating the tool:

```python
fetch = BrightDataWebFetch(max_chars=100000)
fetch = BrightDataWebFetch(max_chars=None)
```

A page that cannot be read comes back as an error, never as page content. The error names the URL and carries what Bright Data replied, as it was sent:

```
Could not read https://example.com/missing: The navigation resulted in a dead page (404 status code) (dead_page)
Could not read https://example.com (Bright Data replied: HTTP 401: Invalid credentials).
```

Most pages come back in a few seconds. A slow page is waited for up to 120 seconds; then the error carries Bright Data's last reply. To change the limit, set it when creating the tool:

```python
fetch = BrightDataWebFetch(timeout=180)
```

If Bright Data answers HTTP 502 (a server error on its side), the tool asks once more.

Bright Data answers "still working" only after about a minute, so a limit under 75 seconds leaves no time to follow a slow page. No request is sent after the limit; one that is already on its way can end a moment later.

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `url` | str | required | Full URL of the page to read |
| `format` | str | `"markdown"` | `"markdown"` or `"text"` (plain text). `"html"` (page source) only when creating the tool |
| `start` | int | `0` | Where to read from in a long page: the value the previous part gave |

Set when creating the tool, never by the model: `format`, `max_chars` (characters in one part, default `40000`, `None` for no limit) and `timeout`.

`BrightDataUnlocker` was removed. Use `BrightDataWebFetch` instead.

---

### BrightDataSearchScrapers

Find the ready-made Bright Data scraper for a site, the inputs it needs and the fields it returns. It only finds scrapers. It does not run them. It reads Bright Data's public scraper catalogue, so it needs no API key and sends none.

```python
from langchain_brightdata import BrightDataSearchScrapers

search_scrapers = BrightDataSearchScrapers()
found = search_scrapers.invoke({"query": "amazon products", "limit": 1})
```

Use 1 to 3 simple keywords: a site name and a data type. Successful answers are one JSON string, best match first; errors are a plain sentence. Here one is shortened to the first 6 of the 107 field names and one of the five options:

```json
{"query": "amazon products", "results": [{"name": "Amazon products", "site": "amazon.com", "returns": ["title", "seller_name", "brand", "description", "initial_price", "currency"], "options": [{"scraper": "gd_l7q7dkf244hwjntr0/discover_by_keyword", "params": ["keyword"], "optional": ["zipcode", "all_variations"]}]}], "unmatched_words": []}
```

Each scraper has one option per way of collecting. `scraper` is what `BrightDataRunScraper` takes, `params` names the inputs that option needs, and `optional` names the ones it also accepts. `returns` names every field of the scraper's records, names only, in the catalogue's order; these are the names `fields` of `BrightDataRunScraper` takes. A field named in `returns` can be missing or empty in a record. When the methods of a scraper list different fields, those of `collect_by_url` are shown. `unmatched_words` holds the query words that no scraper mentions. A misspelled site name is repaired and reported, as `"corrections": {"linkedn": "linkedin"}`. A pasted URL or domain is searched by its site name.

When there is something to say, a `note` comes right after `query`, before the results: no match, a word no scraper mentions, a corrected spelling, or inputs that could not be loaded (`params` is then `null`). `limit` is 1 to 10, default 5.

The first search downloads the full catalogue, [scrapers-full.json](https://docs.brightdata.com/scrapers-full.json) (one gzipped request of about 0.5 MB), and keeps the names it needs in memory for 24 hours, so a repeated search sends no request. If that file cannot be loaded, an earlier copy is used, and the next try comes 5 minutes later. With no copy at all, the short list (scrapers.json) and one details file per returned scraper stand in; loading those details stops after 20 seconds in one search.

---

### BrightDataRunScraper

Run a ready-made scraper and get its records. Search first, then run: copy the `scraper` of the option you want, and give a value for each name in its `params` (when `params` is `[]`, for at least one name in its `optional`). To keep only some fields, take their names from the `returns` of the search result.

```python
import json

from langchain_brightdata import BrightDataRunScraper, BrightDataSearchScrapers

found = json.loads(BrightDataSearchScrapers().invoke({"query": "walmart products"}))
options = found["results"][0]["options"]
option = next(o for o in options if o["scraper"].endswith("/discover_by_keyword"))
# {"scraper": "gd_l95fol7l1ru6rlo116/discover_by_keyword", "params": ["keyword", "domain"], "optional": ["all_variations"]}

run_scraper = BrightDataRunScraper()
answer = run_scraper.invoke({
    "scraper": option["scraper"],
    "params": {"keyword": "coca cola 12 pack", "domain": "https://www.walmart.com"},
    "limit": 3,
    "fields": ["product_name", "final_price", "url"],
})
```

Successful answers are one JSON string; refusals and errors are a plain sentence. A successful answer:

```json
{"scraper": "gd_l95fol7l1ru6rlo116/discover_by_keyword", "status": "done", "note": "Returned 3 records, the limit. More may exist. A new run that asks for more is billed again.", "count": 3, "records": [{"product_name": "...", "final_price": 0, "url": "..."}]}
```

`status` is one of three:

- `done`: the records are in `records`.
- `running`: the job needs more time. The tool waits for a slow job, up to `wait_seconds` in one call, and answers `running` only when that time is used up. The answer holds a `job_id`. Call the tool again with it, and that call waits again: `run_scraper.invoke({"job_id": "sd_...", "limit": 3, "fields": [...]})`. Picking a job up is free.
- `failed`: no record came back. `note` or `errors` says why.

A page that could not be read is listed in `errors` as `{"input", "code", "message"}`, for example with the code `dead_page`. It is never among the records. A page that Bright Data stopped before reading it (`aborted_page`) is only mentioned in `note` when other records came back.

`scraper` in the answer has the form the input takes, `<dataset_id>/<method>`. An answer to a `job_id` has it when the same tool started the job; for a job started elsewhere it is left out, and the note says when the limit may have capped the records.

Records have the same shape whether they come at once or with a `job_id`. Bright Data adds `discovery_input` (the input of a discover run, the same in every record) to each record; it is left out unless `fields` names it.

Bright Data bills the Web Scraper API per record. So the request that starts a run is sent once and never retried, one call takes one input, and `params` that hold no value (empty, or only `None`, blank text and empty lists or objects) are refused before anything is sent. A request that Bright Data refuses (a missing input, an unknown scraper, an unknown field) comes back as a sentence that names what to change, and nothing is run. For an unknown field the sentence lists the fields the scraper returns, when a `BrightDataSearchScrapers` in the same process loaded the full catalogue in the last 24 hours.

`limit` works in two ways. For a `discover_by_` method it is sent to Bright Data, which collects and bills that many records at most. For `collect_by_url` Bright Data collects every record of the URL, and `limit` only trims the answer: when it left records out, `note` says so, and that getting them takes a new run, which is billed again. An answer that holds a `job_id` is different: calling again with that `job_id` and a higher `limit` (up to `max_limit`) is free.

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `scraper` | str | none | `<dataset_id>/<method>`, as `BrightDataSearchScrapers` returns it. A dataset id alone means `collect_by_url` |
| `params` | dict | none | The inputs of that option, by name. One input per call |
| `limit` | int | `default_limit` | The most records to return. For `discover_by_` methods also the most Bright Data collects; for `collect_by_url` it only trims the answer |
| `fields` | list of str | all | Keep only these fields of each record, by their top-level names. The search result's `returns` names them |
| `job_id` | str | none | Pick up a job that was still running. Give it alone: with `scraper` or `params` the call is refused |

Set these when creating the tool: `default_limit` (10), `max_limit` (1000, a higher `limit` is refused) and `wait_seconds` (120, how long one call waits for a slow job; 0 answers `running` at once). Every record comes back whole: the answer is never cut to a length, so use `limit` and `fields` to keep it small.

#### Strict tool calling

`params` is a free-form object, and a strict tool schema cannot carry one: LangChain turns it into an object that allows no keys, so the model cannot start a run. Do not bind this tool with `strict=True`. `create_agent(model, tools, response_format=Schema)` turns strict on by itself for OpenAI chat models, so pass the schema as a `ToolStrategy` there:

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

agent = create_agent(model, [BrightDataSearchScrapers(), BrightDataRunScraper()], response_format=ToolStrategy(Answer))
```

---

### BrightDataWebScraperAPI

Extract structured data from popular websites.

```python
from langchain_brightdata import BrightDataWebScraperAPI

scraper = BrightDataWebScraperAPI()

# Amazon product
product = scraper.invoke({
    "url": "https://www.amazon.com/dp/B08L5TNJHG",
    "dataset_type": "amazon_product"
})

# LinkedIn profile
profile = scraper.invoke({
    "url": "https://www.linkedin.com/in/satyanadella/",
    "dataset_type": "linkedin_person_profile"
})
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `url` | str | required | URL to scrape |
| `dataset_type` | str | required | Type of data to extract |
| `zipcode` | str | `None` | Zipcode for location-specific data |

#### Supported Dataset Types (44 Datasets)

<details>
<summary><strong>E-Commerce (10 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `amazon_product` | Product details, pricing, specs | `url` (with /dp/) |
| `amazon_product_reviews` | Customer reviews and ratings | `url` (with /dp/) |
| `amazon_product_search` | Search results from Amazon | `keyword`, `url` |
| `walmart_product` | Walmart product data | `url` (with /ip/) |
| `walmart_seller` | Walmart seller information | `url` |
| `ebay_product` | eBay product data | `url` |
| `homedepot_products` | Home Depot product data | `url` |
| `zara_products` | Zara product data | `url` |
| `etsy_products` | Etsy product data | `url` |
| `bestbuy_products` | Best Buy product data | `url` |

</details>

<details>
<summary><strong>LinkedIn (5 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `linkedin_person_profile` | Professional profile data | `url` |
| `linkedin_company_profile` | Company information | `url` |
| `linkedin_job_listings` | Job listing details | `url` |
| `linkedin_posts` | Post content and engagement | `url` |
| `linkedin_people_search` | Search for people | `url`, `first_name`, `last_name` |

</details>

<details>
<summary><strong>Business Intelligence (2 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `crunchbase_company` | Company funding, investors, metrics | `url` |
| `zoominfo_company_profile` | B2B company intelligence | `url` |

</details>

<details>
<summary><strong>Instagram (4 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `instagram_profiles` | Profile data and stats | `url` |
| `instagram_posts` | Post content and engagement | `url` |
| `instagram_reels` | Reel content and metrics | `url` |
| `instagram_comments` | Comments on posts | `url` |

</details>

<details>
<summary><strong>Facebook (4 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `facebook_posts` | Post content and engagement | `url` |
| `facebook_marketplace_listings` | Marketplace listing data | `url` |
| `facebook_company_reviews` | Company reviews | `url`, `num_of_reviews` |
| `facebook_events` | Event details | `url` |

</details>

<details>
<summary><strong>TikTok (4 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `tiktok_profiles` | Profile data and stats | `url` |
| `tiktok_posts` | Video content and metrics | `url` |
| `tiktok_shop` | Shop product data | `url` |
| `tiktok_comments` | Comments on videos | `url` |

</details>

<details>
<summary><strong>YouTube (3 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `youtube_profiles` | Channel profile data | `url` |
| `youtube_videos` | Video content and metrics | `url` |
| `youtube_comments` | Comments on videos | `url`, `num_of_comments` (default: 10) |

</details>

<details>
<summary><strong>Google (3 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `google_maps_reviews` | Business reviews from Maps | `url`, `days_limit` (default: 3) |
| `google_shopping` | Shopping product data | `url` |
| `google_play_store` | App store data | `url` |

</details>

<details>
<summary><strong>Other Platforms (9 datasets)</strong></summary>

| Type | Description | Required Inputs |
|------|-------------|-----------------|
| `apple_app_store` | iOS app data | `url` |
| `x_posts` | X (Twitter) post data | `url` |
| `reddit_posts` | Reddit post data | `url` |
| `github_repository_file` | GitHub file content | `url` |
| `yahoo_finance_business` | Financial business data | `url` |
| `reuter_news` | News article data | `url` |
| `zillow_properties_listing` | Real estate listing data | `url` |
| `booking_hotel_listings` | Hotel listing data | `url` |

</details>

---

## Configuration

### Zone Configuration

Bright Data uses "zones" to manage API configurations. Only `BrightDataSERP` needs one. It uses a zone named `serp`, and you do not have to create it: if the account does not have the zone yet, the first search creates it. This needs an API key with the Admin or Ops role, and that first search can take a few minutes while the new zone starts up.

To use another zone, set it when creating the tool:

```python
from langchain_brightdata import BrightDataSERP

serp = BrightDataSERP(
    bright_data_api_key="your-api-key",
    zone="my_serp_zone"
)
```

The zone cannot be set in a search call, so an AI model can never choose the zone. A call that sets a `zone` is not sent: it returns an error that says to set the zone on the tool.

You can see your zones in the [Bright Data dashboard](https://brightdata.com/cp/zones).

---

## Resources

- [Bright Data Documentation](https://docs.brightdata.com/integrations/langchain)
- [LangChain Tools Guide](https://docs.langchain.com/oss/python/integrations/providers/brightdata)
- [API Reference](https://docs.brightdata.com/api-reference)

---

## License

MIT License - see [LICENSE](LICENSE) for details.
