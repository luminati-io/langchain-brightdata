from ._utilities import (
    BrightDataAPIWrapper,
    BrightDataSERPAPIWrapper,
    BrightDataWebFetchAPIWrapper,
)
from .brightdata_run_scraper import BrightDataRunScraper
from .brightdata_search import BrightDataSERP
from .brightdata_search_scrapers import BrightDataSearchScrapers
from .brightdata_web_fetch import BrightDataWebFetch

__all__ = [
    "BrightDataRunScraper",
    "BrightDataSearchScrapers",
    "BrightDataSERP",
    "BrightDataWebFetch",
    "BrightDataAPIWrapper",
    "BrightDataSERPAPIWrapper",
    "BrightDataWebFetchAPIWrapper",
]

_USE_WEB_FETCH = "Use BrightDataWebFetch, which reads pages with only an API key and needs no zone."
_USE_SCRAPER_TOOLS = (
    "Use BrightDataSearchScrapers to find a scraper and BrightDataRunScraper to run it."
)
# Each removed name, and what its ImportError says to use instead.
_REMOVED = {
    "BrightDataUnlocker": _USE_WEB_FETCH,
    "BrightDataUnlockerAPIWrapper": _USE_WEB_FETCH,
    "BrightDataWebScraperAPI": _USE_SCRAPER_TOOLS,
    "BrightDataWebScraperAPIWrapper": _USE_SCRAPER_TOOLS,
}


def __getattr__(name: str) -> object:
    if name in _REMOVED:
        raise ImportError(f"{name} was removed from langchain-brightdata. {_REMOVED[name]}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
