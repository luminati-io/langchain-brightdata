<div align="center">

# langchain-brightdata

**LangChain tools for [Bright Data](https://brightdata.com)'s web data APIs: search, read a page, and run ready-made scrapers**

[![PyPI version](https://img.shields.io/pypi/v/langchain-brightdata?color=blue)](https://pypi.org/project/langchain-brightdata/)
[![Python](https://img.shields.io/pypi/pyversions/langchain-brightdata)](https://pypi.org/project/langchain-brightdata/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Downloads](https://img.shields.io/pypi/dm/langchain-brightdata)](https://pypi.org/project/langchain-brightdata/)

[Installation](#installation) •
[Authentication](#authentication) •
[Use with an agent](#use-with-an-agent) •
[Tools](#brightdataserp) •
[Upgrading](#upgrading-from-020) •
[Resources](#resources)

</div>

---

## Installation

```bash
pip install langchain-brightdata  # Python 3.9 or later
```

## Authentication

Get an API key from your [Bright Data](https://brightdata.com) account and set it in the environment:

```bash
export BRIGHT_DATA_API_KEY="your-api-key"
```

Or pass it when creating a tool: `BrightDataSERP(bright_data_api_key="your-api-key")`. `BrightDataSearchScrapers` needs no key and sends none.

## Use with an agent

Each tool is a LangChain `BaseTool`. This example uses `create_agent` from the `langchain` package, which is installed separately (`pip install langchain`) and can need a newer Python than this package does.

```python
from langchain.agents import create_agent
from langchain_brightdata import BrightDataRunScraper, BrightDataSearchScrapers, BrightDataSERP, BrightDataWebFetch

tools = [BrightDataSERP(), BrightDataWebFetch(), BrightDataSearchScrapers(), BrightDataRunScraper()]
agent = create_agent("provider:model-name", tools)  # your chat model
result = agent.invoke({"messages": [{"role": "user", "content": "What is the latest version of langchain-brightdata on PyPI?"}]})
print(result["messages"][-1].content)
```

When a tool refuses a call or the request fails, it returns a plain sentence that says why, so check a reply before you parse it as JSON. An input that does not fit a tool's schema raises a validation error.

## BrightDataSERP

Search Google or Bing. The reply is JSON text: `{"organic": [{"link", "title", "description"}, ...], "next_start": 10, "omitted": [...]}`. `next_start` is there when the engine reports a next page, and `omitted` names the parts of the page that were left out. Shopping, news and image results come in `organic` in the same shape.

```python
from langchain_brightdata import BrightDataSERP

serp = BrightDataSERP()
results = serp.invoke({"query": "ADAC Elektroauto", "search_engine": "bing", "country": "de", "language": "de"})
```

| Input | Default | Description |
|-------|---------|-------------|
| `query` | required | The search query |
| `search_engine` | `"google"` | `"google"` or `"bing"`. Any other value is refused |
| `country` | `"us"` | Two-letter country code |
| `language` | `"en"` | Language code, such as `"de"` or `"pt-BR"` |
| `search_type` | `None` (web) | Google only: `"isch"` (images), `"shop"` or `"nws"` (news). `"jobs"` returns the regular web results, with Google's box of jobs first when there is one. Refused with Bing |
| `device_type` | `None` (desktop) | `"mobile"`, `"ios"` or `"android"` |
| `start` | none | The `next_start` of the previous reply, to get the next page |

Developer settings, set when creating the tool: the defaults of the inputs above (except `query` and `start`), plus `reply_format` (`"concise"`, or `"full"` for Bright Data's whole parsed page), `parse_results` (`True`; `False` returns the raw HTML page) and `zone` (`"serp"`). A model cannot set these three: a call that sets `zone`, or a `parse_results` other than the tool's, is refused. Searches go through a SERP API zone. If your account has no zone with that name, the first search tries to create it, then waits for it to answer, which can take several minutes. Creating a zone needs an API key with the Admin or Ops role.

## BrightDataWebFetch

Read one web page. The reply is the page as text: markdown by default, or plain text. It needs only the API key, and uses no zone.

```python
from langchain_brightdata import BrightDataWebFetch

fetch = BrightDataWebFetch()
page = fetch.invoke({"url": "https://example.com"})
```

Inputs: `url` (required), `format` (`"markdown"`, the default, or `"text"`) and `start` (`0`). A page longer than `max_chars` comes in parts. Each part ends with one line that gives the `start` value for the next part. Developer settings: `format` (`"html"`, the page source, can only be set here; a tool created with `format` offers the model no choice), `max_chars` (`40000`; `None` returns every page whole) and `timeout` (`120` seconds to wait for one page). If the reply has no content in the format asked for, the tool returns the markdown or the plain text instead.

## BrightDataSearchScrapers

Find the ready-made Bright Data scraper for a site, the inputs it needs and the fields it returns. It reads Bright Data's public scraper catalogue and runs nothing.

```python
from langchain_brightdata import BrightDataSearchScrapers

search_scrapers = BrightDataSearchScrapers()
found = search_scrapers.invoke({"query": "amazon products", "limit": 1})
```

The reply is JSON text: `{"query", "results": [{"name", "site", "returns", "options": [{"scraper", "params", "optional"}]}], "unmatched_words"}`, with a `note` or `corrections` when there is something to say. `scraper`, `params` and `returns` are what `BrightDataRunScraper` takes. Inputs: `query` (required: 1 to 3 keywords, a site name and a data type) and `limit` (how many scrapers to return, 1 to 10, default `5`).

## BrightDataRunScraper

Run a scraper that `BrightDataSearchScrapers` found, and get its records. Copy the `scraper` of the option you want and give a value for each name in its `params`.

```python
from langchain_brightdata import BrightDataRunScraper

run_scraper = BrightDataRunScraper()
answer = run_scraper.invoke({
    "scraper": "gd_l95fol7l1ru6rlo116/collect_by_url",
    "params": {"url": "https://www.walmart.com/ip/Mexican-Coca-Cola-Glass-Bottles-12-oz-10PK-Coke-with-Real-Cane-Sugar/200436063"},
})
```

Successful answers are one JSON string; refusals and errors are a plain sentence. The JSON holds `status`, `count` and `records`, and when they apply `scraper`, `job_id`, `note` and `errors`. `status` is `done`, `running` or `failed`. On `running`, call again with the `job_id` and no `scraper` or `params` to pick the job up. Repeat `limit` and `fields` if you set them.

| Input | Default | Description |
|-------|---------|-------------|
| `scraper` | none | `<dataset_id>/<method>`, as the search returns it |
| `params` | none | The inputs of that option, by name. One input per call |
| `limit` | `default_limit` | The most records to return. |
| `fields` | all | Keep only these fields of each record: names from `returns` |

Developer settings: `default_limit` (`10`), `max_limit` (`1000`; a higher `limit` is refused) and `wait_seconds` (`120`: how long one call waits for a slow job before it answers `running`).

Do not bind this tool with `strict=True`: `params` is a free-form object, and a strict schema leaves it no keys. If you give `create_agent` a `response_format`, pass it as `ToolStrategy(Schema)` (`from langchain.agents.structured_output import ToolStrategy`).

## BrightDataWebScraperAPI

The older scraper tool, with a fixed list of dataset types. `BrightDataWebScraperAPI.get_supported_datasets()` lists them with the inputs each one needs. For a site that is not listed, use `BrightDataSearchScrapers` and `BrightDataRunScraper`.

```python
from langchain_brightdata import BrightDataWebScraperAPI

scraper = BrightDataWebScraperAPI()
product = scraper.invoke({"url": "https://www.amazon.com/dp/B088NRLMPV", "dataset_type": "amazon_product"})
```

## Upgrading from 0.2.0

- `BrightDataUnlocker` and `BrightDataUnlockerAPIWrapper` are removed. Importing them raises an `ImportError`. Use `BrightDataWebFetch`: its inputs are `url`, `format` and `start`, and it takes no `zone`, `country` or `data_format`.
- The default `brightdata_serp` reply is now each result's link, title and description. Set `reply_format="full"` for Bright Data's whole parsed page, or `parse_results=False` for the HTML page.
- `zone` and `parse_results` are no longer inputs of a search call. Set them when creating the tool. A call that still passes the tool's own `parse_results` value works and gives a deprecation warning.
- `search_engine` accepts only `"google"` and `"bing"`, and `search_type` only the four values above. Other values are refused before any request.
- `results_count` does nothing and gives a deprecation warning.
- A search through a zone that your account does not have now tries to create that zone.

## Resources

[Bright Data documentation](https://docs.brightdata.com/integrations/langchain), [API reference](https://docs.brightdata.com/api-reference) and [LangChain provider page](https://docs.langchain.com/oss/python/integrations/providers/brightdata).

## License

MIT License. See [LICENSE](LICENSE) for details.
