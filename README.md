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
| `parse_results` | bool | `True` | Structured JSON. `False` returns the raw HTML page |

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

Find the ready-made Bright Data scraper for a site, and the inputs it needs. It only finds scrapers. It does not run them. It reads Bright Data's public scraper catalogue, so it needs no API key and sends none.

```python
from langchain_brightdata import BrightDataSearchScrapers

search_scrapers = BrightDataSearchScrapers()
found = search_scrapers.invoke({"query": "amazon products", "limit": 1})
```

Use 1 to 3 simple keywords: a site name and a data type. The answer is one JSON string, best match first (shortened here to one of the five methods):

```json
{"query": "amazon products", "results": [{"id": "gd_l7q7dkf244hwjntr0", "name": "Amazon products", "site": "amazon.com", "methods": [{"method": "collect_by_url", "required": ["url"], "optional": 5}]}], "unmatched_words": []}
```

Each method lists its required inputs by name and counts the optional ones. `unmatched_words` holds the query words that no scraper mentions. A misspelled site name is repaired and reported, as `"corrections": {"linkedn": "linkedin"}`. A pasted URL or domain is searched by its site name.

When there is something to say, a `note` comes right after `query`, before the results: no match, a word no scraper mentions, a corrected spelling, or inputs that could not be loaded (`required` is then `null`). `limit` is 1 to 10, default 5. The catalogue and the inputs of each returned scraper are kept in memory for 24 hours, so a repeated search sends no request. Loading inputs stops after 20 seconds in one search.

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
