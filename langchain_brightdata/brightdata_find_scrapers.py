"""Tool that finds Bright Data's ready-made scrapers and the inputs each one needs."""

import json
import re
import time
from typing import Any, Dict, List, Optional, Type

import requests
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, PrivateAttr

from ._scraper_search import search_catalogue

# Public files on the docs site. They need no API key, and none is ever sent to them.
CATALOGUE_URL = "https://docs.brightdata.com/scrapers.json"
DETAILS_URL = "https://docs.brightdata.com/scrapers/{dataset_id}.json"
# Seconds. Every request has this limit.
REQUEST_TIMEOUT = 30
# Seconds. The catalogue is kept in memory this long, then loaded again.
CATALOGUE_TTL = 24 * 60 * 60
# A dataset id goes into the address of the details file, so only plain ids are used.
_DATASET_ID = re.compile(r"[A-Za-z0-9_]+")
# How much of a failure's own text an error message carries.
_REASON_LIMIT = 300

NO_MATCH_NOTE = (
    "No scraper matched. Try 1 to 3 simple keywords, such as the site name "
    '(for example "amazon" or "linkedin profiles").'
)


def _now() -> float:
    """The clock the 24-hour limit is measured on."""
    return time.monotonic()


def _get_json(url: str) -> Any:
    """GET a public JSON file. Raises ValueError with the reason when it cannot be read."""
    try:
        response = requests.get(url, timeout=REQUEST_TIMEOUT)
    except requests.exceptions.RequestException as e:
        raise ValueError(f"{type(e).__name__}: {e}"[:_REASON_LIMIT]) from None
    if response.status_code != 200:
        raise ValueError(f"HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise ValueError("the reply is not JSON") from None


def _load_catalogue() -> List[Dict[str, Any]]:
    """Download the list of scrapers. Raises ValueError when it cannot be used."""
    body = _get_json(CATALOGUE_URL)
    scrapers = body.get("scrapers") if isinstance(body, dict) else None
    if not isinstance(scrapers, list):
        raise ValueError("the reply holds no list of scrapers")
    usable = [
        scraper
        for scraper in scrapers
        if isinstance(scraper, dict)
        and isinstance(scraper.get("dataset_id"), str)
        and isinstance(scraper.get("name"), str)
    ]
    if not usable:
        raise ValueError("the reply holds no list of scrapers")
    return usable


def _load_methods(dataset_id: str) -> Dict[str, Any]:
    """The collection methods of one scraper, from its details file. {} when it cannot be read."""
    if not _DATASET_ID.fullmatch(dataset_id):
        return {}
    try:
        details = _get_json(DETAILS_URL.format(dataset_id=dataset_id))
    except ValueError:
        return {}
    methods = details.get("collection_methods") if isinstance(details, dict) else None
    return methods if isinstance(methods, dict) else {}


def _inputs(method: Any) -> Optional[Dict[str, Any]]:
    """The required input names and the number of optional ones. None when not known."""
    schema = method.get("input_schema") if isinstance(method, dict) else None
    if not isinstance(schema, list):
        return None
    fields = [field for field in schema if isinstance(field, dict) and field.get("name")]
    required = [str(field["name"]) for field in fields if field.get("required") is True]
    return {"required": required, "optional": len(fields) - len(required)}


def _hit(scraper: Dict[str, Any]) -> Dict[str, Any]:
    """One result: the scraper and, per collection method, the inputs it needs."""
    listed = scraper.get("collection_methods")
    names = [name for name in listed if isinstance(name, str)] if isinstance(listed, list) else []
    described = _load_methods(scraper["dataset_id"])
    # The catalogue's order first, then any method only the details file names.
    names += [name for name in described if name not in names]
    methods = []
    for name in names:
        inputs = _inputs(described.get(name)) or {"required": None, "optional": None}
        methods.append({"method": name, **inputs})
    return {
        "id": scraper["dataset_id"],
        "name": scraper["name"],
        "site": scraper.get("domain"),
        "methods": methods,
    }


def _inputs_missing(hit: Dict[str, Any]) -> bool:
    return not hit["methods"] or any(method["required"] is None for method in hit["methods"])


class BrightDataFindScrapersInput(BaseModel):
    """Input for BrightDataFindScrapers."""

    query: str = Field(
        description=(
            '1 to 3 simple keywords: a site name and a data type, for example "amazon reviews". '
            'A dataset id such as "gd_l7q7dkf244hwjntr0" also works.'
        )
    )

    limit: int = Field(default=5, ge=1, le=10, description="How many scrapers to return, 1 to 10.")


class BrightDataFindScrapers(BaseTool):
    """Find Bright Data's ready-made scrapers and the inputs each one needs.

    Searches the public scraper catalogue on docs.brightdata.com. It needs no API key and
    sends none. It only finds scrapers; it does not run them.

    Example:
        .. code-block:: python

            from langchain_brightdata import BrightDataFindScrapers

            tool = BrightDataFindScrapers()
            tool.invoke({"query": "amazon reviews"})

    The catalogue is downloaded on the first search and kept in memory for 24 hours.
    """

    name: str = "brightdata_find_scrapers"
    description: str = (
        "Find Bright Data's ready-made scrapers for a website, with the inputs each one needs. "
        "Use it before collecting structured data from a known site, to learn which scraper "
        "fits and what to pass to it. It only finds scrapers; it does not run them. "
        "Query with 1 to 3 simple keywords: a site name and a data type, for example "
        '"amazon reviews" or "linkedin profiles". '
        'Leave out words like "best", "scraper" and "data".'
    )

    args_schema: Type[BaseModel] = BrightDataFindScrapersInput
    handle_tool_error: bool = True

    _catalogue: Optional[List[Dict[str, Any]]] = PrivateAttr(default=None)
    _loaded_at: float = PrivateAttr(default=0.0)

    def _scrapers(self) -> List[Dict[str, Any]]:
        """The catalogue: loaded on first use, then reused for 24 hours."""
        if self._catalogue is not None and _now() - self._loaded_at < CATALOGUE_TTL:
            return self._catalogue
        try:
            self._catalogue = _load_catalogue()
            self._loaded_at = _now()
        except ValueError as e:
            # An earlier copy is better than no answer. The next call tries again.
            if self._catalogue is None:
                raise ValueError(
                    f"Could not load the Bright Data scraper catalogue from {CATALOGUE_URL} "
                    f"({e}). Try again in a moment."
                ) from None
        return self._catalogue

    def _run(
        self,
        query: str,
        limit: int = 5,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Find the scrapers that fit `query`."""
        try:
            found = search_catalogue(self._scrapers(), query, limit)
            hits = [_hit(scraper) for scraper in found["results"]]
        except Exception as e:
            raise ToolException(str(e)) from e

        unmatched = found["unmatched_words"]
        notes = []
        if not hits:
            notes.append(NO_MATCH_NOTE)
        elif unmatched:
            words = ", ".join(f'"{word}"' for word in unmatched)
            notes.append(f"No scraper mentions {words}. The results fit the other words only.")
        missing = [hit["id"] for hit in hits if _inputs_missing(hit)]
        if missing:
            notes.append(
                f"The inputs could not be loaded for {', '.join(missing)}, so \"required\" is "
                "null there. Search again later to get them."
            )

        output: Dict[str, Any] = {"query": query, "results": hits, "unmatched_words": unmatched}
        if notes:
            output["note"] = " ".join(notes)
        return json.dumps(output, ensure_ascii=False, separators=(",", ":"))
