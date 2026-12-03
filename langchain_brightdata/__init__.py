from ._utilities import (
    BrightDataAPIWrapper,
    BrightDataSERPAPIWrapper,
    BrightDataWebFetchAPIWrapper,
    BrightDataWebScraperAPIWrapper,
)
from .brightdata_run_scraper import BrightDataRunScraper
from .brightdata_scraper import BrightDataWebScraperAPI
from .brightdata_search import BrightDataSERP
from .brightdata_search_scrapers import BrightDataSearchScrapers
from .brightdata_web_fetch import BrightDataWebFetch

__all__ = [
    "BrightDataRunScraper",
    "BrightDataSearchScrapers",
    "BrightDataSERP",
    "BrightDataWebFetch",
    "BrightDataWebScraperAPI",
    "BrightDataAPIWrapper",
    "BrightDataSERPAPIWrapper",
    "BrightDataWebFetchAPIWrapper",
    "BrightDataWebScraperAPIWrapper",
]

_REMOVED = ("BrightDataUnlocker", "BrightDataUnlockerAPIWrapper")


def __getattr__(name: str) -> object:
    if name in _REMOVED:
        raise ImportError(
            f"{name} was removed from langchain-brightdata. Use BrightDataWebFetch, "
            "which reads pages with only an API key and needs no zone."
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
