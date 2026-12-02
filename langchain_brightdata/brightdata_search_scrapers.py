"""Tool that finds Bright Data's ready-made scrapers and the inputs each one needs."""

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Type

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
# Seconds. The catalogue, and the details of each scraper, are kept in memory this long.
CATALOGUE_TTL = 24 * 60 * 60
# Seconds. After a reload of the catalogue fails, the old copy is used this long before the
# next try, so a docs site that is down does not slow every search.
CATALOGUE_RETRY_AFTER = 5 * 60
# Seconds. All the details requests of one search get this much time together. The hits
# that are left when it runs out come back without their inputs.
DETAILS_BUDGET = 20
# Characters of the query that the reply repeats.
QUERY_ECHO_LIMIT = 200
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


def _get_json(session: requests.Session, url: str, timeout: float = REQUEST_TIMEOUT) -> Any:
    """GET a public JSON file. Raises ValueError with the reason when it cannot be read."""
    try:
        response = session.get(url, timeout=timeout)
    except requests.exceptions.RequestException as e:
        raise ValueError(f"{type(e).__name__}: {e}"[:_REASON_LIMIT]) from None
    if response.status_code != 200:
        raise ValueError(f"HTTP {response.status_code}")
    try:
        return response.json()
    except ValueError:
        raise ValueError("the reply is not JSON") from None


def _load_catalogue(session: requests.Session) -> List[Dict[str, Any]]:
    """Download the list of scrapers. Raises ValueError when it cannot be used."""
    body = _get_json(session, CATALOGUE_URL)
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


def _load_methods(session: requests.Session, dataset_id: str, timeout: float) -> Dict[str, Any]:
    """The collection methods of one scraper, from its details file. {} when it cannot be read."""
    if not _DATASET_ID.fullmatch(dataset_id):
        return {}
    try:
        details = _get_json(session, DETAILS_URL.format(dataset_id=dataset_id), timeout)
    except ValueError:
        return {}
    methods = details.get("collection_methods") if isinstance(details, dict) else None
    return methods if isinstance(methods, dict) else {}


def _inputs(method: Any) -> Optional[Dict[str, Any]]:
    """The names of the required inputs and of the optional ones. None when not known."""
    schema = method.get("input_schema") if isinstance(method, dict) else None
    if not isinstance(schema, list):
        return None
    fields = [field for field in schema if isinstance(field, dict) and field.get("name")]
    required = [str(field["name"]) for field in fields if field.get("required") is True]
    optional = [str(field["name"]) for field in fields if field.get("required") is not True]
    return {"params": required, "optional": optional}


def _tidy(text: Any) -> Any:
    """A name or a site without spaces at the ends or doubled spaces inside."""
    return " ".join(text.split()) if isinstance(text, str) else text


def _hit(scraper: Dict[str, Any], described: Dict[str, Any]) -> Dict[str, Any]:
    """One result: the scraper and its options, one per collection method.

    "scraper" and the names in "params" are what BrightDataRunScraper takes.
    """
    listed = scraper.get("collection_methods")
    names = [name for name in listed if isinstance(name, str)] if isinstance(listed, list) else []
    # The catalogue's order first, then any method only the details file names.
    names += [name for name in described if name not in names]
    options = []
    for name in names:
        inputs = _inputs(described.get(name)) or {"params": None, "optional": None}
        options.append({"scraper": f"{scraper['dataset_id']}/{name}", **inputs})
    return {
        "name": _tidy(scraper["name"]),
        "site": _tidy(scraper.get("domain")),
        "options": options,
    }


def _inputs_missing(hit: Dict[str, Any]) -> bool:
    return not hit["options"] or any(option["params"] is None for option in hit["options"])


def _echo(query: str) -> str:
    """The query as the reply repeats it: cut when it is very long."""
    return query if len(query) <= QUERY_ECHO_LIMIT else query[:QUERY_ECHO_LIMIT] + "..."


class BrightDataSearchScrapersInput(BaseModel):
    """Input for BrightDataSearchScrapers."""

    query: str = Field(
        description=(
            '1 to 3 simple keywords: a site name and a data type, for example "amazon reviews". '
            'A dataset id such as "gd_l7q7dkf244hwjntr0" also works.'
        )
    )

    limit: int = Field(default=5, ge=1, le=10, description="How many scrapers to return, 1 to 10.")


class BrightDataSearchScrapers(BaseTool):
    """Find Bright Data's ready-made scrapers and the inputs each one needs.

    Searches the public scraper catalogue on docs.brightdata.com. It needs no API key and
    sends none. It only finds scrapers; it does not run them. Each option of a result
    holds the ``scraper`` and the ``params`` names that BrightDataRunScraper takes.

    Example:
        .. code-block:: python

            from langchain_brightdata import BrightDataSearchScrapers

            tool = BrightDataSearchScrapers()
            tool.invoke({"query": "amazon reviews"})

    The catalogue is downloaded on the first search and kept in memory for 24 hours,
    and so are the inputs of each scraper that a search returned.
    """

    name: str = "brightdata_search_scrapers"
    description: str = (
        "Find Bright Data's ready-made scrapers for a website, with the inputs each one needs. "
        "Use it before collecting structured data from a known site, to learn which scraper "
        "fits and what to pass to it. It only finds scrapers; it does not run them: each "
        'option gives the "scraper" and the "params" names to pass to brightdata_run_scraper. '
        "Query with 1 to 3 simple keywords: a site name and a data type, for example "
        '"amazon reviews" or "linkedin profiles". '
        'Leave out words like "best", "scraper" and "data".'
    )

    args_schema: Type[BaseModel] = BrightDataSearchScrapersInput
    handle_tool_error: bool = True

    _catalogue: Optional[List[Dict[str, Any]]] = PrivateAttr(default=None)
    _loaded_at: float = PrivateAttr(default=0.0)
    # No reload of the catalogue is tried before this time on the clock.
    _retry_at: float = PrivateAttr(default=0.0)
    # Dataset id -> (its collection methods, when they were loaded).
    _details: Dict[str, Tuple[Dict[str, Any], float]] = PrivateAttr(default_factory=dict)

    def _scrapers(self, session: requests.Session) -> List[Dict[str, Any]]:
        """The catalogue: loaded on first use, then reused for 24 hours."""
        now = _now()
        if self._catalogue is not None:
            if now - self._loaded_at < CATALOGUE_TTL or now < self._retry_at:
                return self._catalogue
        try:
            self._catalogue = _load_catalogue(session)
            self._loaded_at = _now()
        except ValueError as e:
            # An earlier copy is better than no answer. It is used for a few minutes
            # before the next try.
            if self._catalogue is None:
                raise ValueError(
                    f"Could not load the Bright Data scraper catalogue from {CATALOGUE_URL} "
                    f"({e}). Try again in a moment."
                ) from None
            self._retry_at = _now() + CATALOGUE_RETRY_AFTER
        return self._catalogue

    def _methods(
        self, session: requests.Session, dataset_id: str, deadline: float
    ) -> Optional[Dict[str, Any]]:
        """The collection methods of one scraper, from memory when they are there.

        {} when the details file cannot be read. None when the time for details ran out,
        so it was not asked for.
        """
        kept = self._details.get(dataset_id)
        if kept is not None and _now() - kept[1] < CATALOGUE_TTL:
            return kept[0]
        left = deadline - _now()
        if left <= 0:
            return None
        methods = _load_methods(session, dataset_id, min(REQUEST_TIMEOUT, left))
        if methods:
            self._details[dataset_id] = (methods, _now())
        return methods

    def _run(
        self,
        query: str,
        limit: int = 5,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Find the scrapers that fit `query`."""
        hits = []
        # Dataset id of each hit, in the same order. The notes name scrapers by it.
        ids = []
        out_of_time = []
        try:
            # One session, so the requests of a search share a connection.
            with requests.Session() as session:
                found = search_catalogue(self._scrapers(session), query, limit)
                deadline = _now() + DETAILS_BUDGET
                for scraper in found["results"]:
                    described = self._methods(session, scraper["dataset_id"], deadline)
                    if described is None:
                        out_of_time.append(scraper["dataset_id"])
                    hits.append(_hit(scraper, described or {}))
                    ids.append(scraper["dataset_id"])
        except Exception as e:
            raise ToolException(str(e)) from e

        unmatched = found["unmatched_words"]
        corrections = found.get("corrections") or {}
        notes = [f'Read "{word}" as "{name}".' for word, name in corrections.items()]
        if not hits:
            notes.append(NO_MATCH_NOTE)
        elif unmatched:
            words = ", ".join(f'"{word}"' for word in unmatched)
            notes.append(f"No scraper mentions {words}. The results fit the other words only.")
        failed = [
            dataset_id
            for dataset_id, hit in zip(ids, hits)
            if _inputs_missing(hit) and dataset_id not in out_of_time
        ]
        if failed:
            notes.append(
                f"The inputs could not be loaded for {', '.join(failed)}, so \"params\" is "
                "null there. Search again later to get them."
            )
        if out_of_time:
            notes.append(
                f"Time ran out before the inputs were loaded for {', '.join(out_of_time)}, so "
                '"params" is null there. Search again to get them.'
            )

        # The note comes before the results, so it is read first.
        output: Dict[str, Any] = {"query": _echo(query)}
        if notes:
            output["note"] = " ".join(notes)
        output["results"] = hits
        output["unmatched_words"] = unmatched
        if corrections:
            output["corrections"] = corrections
        return json.dumps(output, ensure_ascii=False, separators=(",", ":"))
