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
from ._utilities import _network_failure

# Public files on the docs site. They need no API key, and none is ever sent to them.
# The full catalogue: every scraper with the inputs and the output fields of each method.
# About 7 MB, or 0.5 MB gzipped (2026-12-02).
FULL_CATALOGUE_URL = "https://docs.brightdata.com/scrapers-full.json"
# The short list and one details file per scraper. They stand in when the full catalogue
# cannot be loaded.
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
COLLECT = "collect_by_url"
# A dataset id goes into the address of the details file, so only plain ids are used.
_DATASET_ID = re.compile(r"[A-Za-z0-9_]+")

NO_MATCH_NOTE = (
    "No scraper matched. Try 1 to 3 simple keywords, such as the site name "
    '(for example "amazon" or "linkedin profiles").'
)
# An empty query matches nothing, so it is refused before the catalogue is asked for.
EMPTY_QUERY = (
    "query is empty. Give 1 to 3 simple keywords, such as the site name (for example "
    '"amazon" or "linkedin profiles"). Nothing was sent.'
)

# The full catalogue that a BrightDataSearchScrapers in this process loaded last: dataset
# id -> its methods, and when it was loaded. It is the same object the search tool holds,
# not a copy. BrightDataRunScraper reads it to name the inputs and the fields a scraper
# takes when a run is refused. It never loads the catalogue itself, so it sends no request
# for it. It is dropped when a search falls back to the short list, and not used once it
# is older than CATALOGUE_TTL.
_LOADED: Dict[str, Any] = {"described": None, "at": 0.0}


def _loaded_methods(dataset_id: str) -> Optional[Dict[str, Any]]:
    """The methods of one scraper, from the full catalogue a search in this process loaded.
    None when no search has loaded it, when it is older than 24 hours, or when it does not
    list that scraper."""
    if _now() - _LOADED.get("at", 0.0) >= CATALOGUE_TTL:
        return None
    described = _LOADED["described"]
    methods = described.get(dataset_id) if isinstance(described, dict) else None
    return methods if isinstance(methods, dict) and methods else None


def _loaded_fields(dataset_id: str, method: str) -> Optional[List[str]]:
    """The field names a search result shows in "returns" for this scraper, the method's
    own first. None when they are not in memory."""
    methods = _loaded_methods(dataset_id)
    if methods is None:
        return None
    return _returns(methods, [method] + [name for name in methods if name != method])


def _loaded_inputs(dataset_id: str, method: str) -> Optional[Dict[str, Any]]:
    """{"params": the required inputs, "optional": the others} of one method, as a search
    result shows them. None when they are not in memory."""
    methods = _loaded_methods(dataset_id)
    if methods is None or method not in methods:
        return None
    return _inputs(methods[method])


def _now() -> float:
    """The clock the 24-hour limit is measured on."""
    return time.monotonic()


def _get_json(
    session: requests.Session,
    url: str,
    timeout: float = REQUEST_TIMEOUT,
    headers: Optional[Dict[str, str]] = None,
) -> Any:
    """GET a public JSON file. Raises ValueError with the reason when it cannot be read."""
    try:
        response = session.get(url, timeout=timeout, headers=headers)
    except requests.exceptions.RequestException as e:
        # In words: Python's text of the error is written for programmers.
        raise ValueError(
            f"{_network_failure(e, to=None, seconds=timeout)} [{type(e).__name__}]"
        ) from None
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


def _trim(method: Any) -> Dict[str, Any]:
    """A method of the full catalogue with only what a result shows: the input names and
    the output field names. The samples, links and descriptions are dropped, so the copy
    kept in memory stays small. The shape is the one a details file has."""
    if not isinstance(method, dict):
        return {}
    trimmed: Dict[str, Any] = {}
    schema = method.get("input_schema")
    if isinstance(schema, list):
        trimmed["input_schema"] = [
            {"name": field.get("name"), "required": field.get("required")}
            for field in schema
            if isinstance(field, dict)
        ]
    outputs = method.get("output_fields")
    if isinstance(outputs, list):
        trimmed["output_fields"] = [
            {"name": field["name"]}
            for field in outputs
            if isinstance(field, dict) and isinstance(field.get("name"), str)
        ]
    return trimmed


def _from_full(item: Any) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """One entry of the full catalogue: (the entry as the ranking takes it, its methods).

    The full file names the fields differently from scrapers.json ("id", "scraper_type",
    "scrapers"), so the entry is rebuilt with the names the ranking reads. None when the
    entry cannot be used.
    """
    if not isinstance(item, dict):
        return None
    dataset_id, name = item.get("id"), item.get("name")
    if not isinstance(dataset_id, str) or not isinstance(name, str):
        return None
    scrapers = item.get("scrapers")
    scrapers = scrapers if isinstance(scrapers, dict) else {}
    listed = item.get("scraper_type")
    listed = [method for method in listed if isinstance(method, str)] if isinstance(listed, list) else []
    # The keys of "scrapers" come in the order scrapers.json lists the methods in.
    # "scraper_type" holds the same methods, in another order for some scrapers.
    order = [method for method in scrapers if isinstance(method, str)]
    order += [method for method in listed if method not in order]
    entry: Dict[str, Any] = {"dataset_id": dataset_id, "name": name}
    if "domain" in item:
        entry["domain"] = item["domain"]
    entry["collection_methods"] = order
    return entry, {method: _trim(scrapers.get(method)) for method in order}


def _load_full(
    session: requests.Session,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Download the full catalogue: (the scrapers, dataset id -> its methods).

    One request, gzipped. Raises ValueError when it cannot be used.
    """
    body = _get_json(session, FULL_CATALOGUE_URL, headers={"Accept-Encoding": "gzip"})
    if not isinstance(body, list):
        raise ValueError("the reply holds no list of scrapers")
    scrapers: List[Dict[str, Any]] = []
    described: Dict[str, Dict[str, Any]] = {}
    for item in body:
        found = _from_full(item)
        if found is not None:
            scrapers.append(found[0])
            described[found[0]["dataset_id"]] = found[1]
    if not scrapers:
        raise ValueError("the reply holds no list of scrapers")
    return scrapers, described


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


def _outputs(method: Any) -> List[str]:
    """The output field names of a method, in the catalogue's order. [] when not known."""
    fields = method.get("output_fields") if isinstance(method, dict) else None
    if not isinstance(fields, list):
        return []
    return [
        field["name"]
        for field in fields
        if isinstance(field, dict) and isinstance(field.get("name"), str) and field["name"]
    ]


def _returns(described: Dict[str, Any], names: List[str]) -> Optional[List[str]]:
    """Every output field name of a scraper, in the catalogue's order: what "fields" of
    BrightDataRunScraper takes.

    Names only, and none is left out: a field that is not shown cannot be asked for, and
    the one a task needs is often far down the list (final_price is the 37th of 107 for
    Amazon products on 2026-12-02). They come from the first method that lists any. When the methods list
    different fields, collect_by_url's are used: the discover methods of many scrapers list
    little more than their inputs, though they return the same records (seen for Amazon
    products on 2026-12-02). None when no method lists any.
    """
    lists = [(name, _outputs(described.get(name))) for name in names]
    lists = [(name, fields) for name, fields in lists if fields]
    if not lists:
        return None
    fields = lists[0][1]
    if any(other != fields for _, other in lists[1:]):
        fields = dict(lists).get(COLLECT, fields)
    return list(fields)


def _tidy(text: Any) -> Any:
    """A name or a site without spaces at the ends or doubled spaces inside."""
    return " ".join(text.split()) if isinstance(text, str) else text


def _hit(scraper: Dict[str, Any], described: Dict[str, Any]) -> Dict[str, Any]:
    """One result: the scraper, the fields it returns, and its options, one per collection
    method.

    "scraper" and the names in "params" are what BrightDataRunScraper takes, and so are the
    names in "returns", for its "fields".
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
        "returns": _returns(described, names),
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
    holds the ``scraper`` and the ``params`` names that BrightDataRunScraper takes, and
    ``returns`` names every field a scraper returns, for its ``fields``. A field it names
    can be missing or empty in a record.

    Example:
        .. code-block:: python

            from langchain_brightdata import BrightDataSearchScrapers

            tool = BrightDataSearchScrapers()
            tool.invoke({"query": "amazon reviews"})

    The full catalogue (scrapers-full.json, one gzipped request) is downloaded on the first
    search and kept in memory for 24 hours. When it cannot be loaded, the short list
    (scrapers.json) and one details file per returned scraper stand in, as before.
    """

    name: str = "brightdata_search_scrapers"
    description: str = (
        "Find a ready-made scraper for a website or app. A scraper returns the site's own "
        "data as current records with named fields. Use this first whenever the "
        "question is about what is on a specific website or app, named or implied: one "
        "detail of one item as much as a list of many. It only "
        "finds scrapers and shows what each needs and returns; it collects nothing: pass "
        "the chosen option to brightdata_run_scraper. If no scraper fits, use "
        "brightdata_serp instead. "
        'A field named in "returns" can be missing or empty in a record. '
        "Query with 1 to 3 simple keywords: a site name and a data type, for example "
        '"amazon reviews" or "linkedin profiles". '
        'Leave out words like "best", "scraper" and "data".'
    )

    args_schema: Type[BaseModel] = BrightDataSearchScrapersInput
    handle_tool_error: bool = True

    _catalogue: Optional[List[Dict[str, Any]]] = PrivateAttr(default=None)
    # Dataset id -> its collection methods, from the full catalogue. None while the
    # catalogue is the short list, whose methods are loaded one scraper at a time.
    _described: Optional[Dict[str, Dict[str, Any]]] = PrivateAttr(default=None)
    _loaded_at: float = PrivateAttr(default=0.0)
    # No reload of the catalogue is tried before this time on the clock.
    _retry_at: float = PrivateAttr(default=0.0)
    # Dataset id -> (its collection methods, when they were loaded). Short list only.
    _details: Dict[str, Tuple[Dict[str, Any], float]] = PrivateAttr(default_factory=dict)

    def _scrapers(self, session: requests.Session) -> List[Dict[str, Any]]:
        """The catalogue: loaded on first use, then reused for 24 hours.

        The full catalogue is the source. When a reload fails, the old copy is used for 5
        minutes before the next try. With no copy of it, the short list stands in, and the
        full catalogue is tried again after 5 minutes.
        """
        now = _now()
        if self._catalogue is not None:
            if now < self._retry_at:
                return self._catalogue
            if self._described is not None and now - self._loaded_at < CATALOGUE_TTL:
                return self._catalogue
        try:
            self._catalogue, self._described = _load_full(session)
            self._loaded_at = _now()
            _LOADED.update(described=self._described, at=self._loaded_at)
            return self._catalogue
        except ValueError as e:
            full_failed = e
        # An earlier copy is better than no answer. It is used for a few minutes before
        # the next try.
        short_list_fresh = _now() - self._loaded_at < CATALOGUE_TTL
        if self._catalogue is not None and (self._described is not None or short_list_fresh):
            self._retry_at = _now() + CATALOGUE_RETRY_AFTER
            return self._catalogue
        try:
            self._catalogue = _load_catalogue(session)
            self._described = None
            self._loaded_at = _now()
            # The last search no longer shows what that catalogue says.
            _LOADED["described"] = None
        except ValueError as e:
            if self._catalogue is None:
                raise ValueError(
                    "Could not load the Bright Data scraper catalogue from "
                    f"{FULL_CATALOGUE_URL} ({full_failed}) or from {CATALOGUE_URL} ({e}). "
                    "Try again in a moment."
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
        if not isinstance(query, str) or not query.strip():
            raise ToolException(EMPTY_QUERY)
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
                    if self._described is not None:
                        described = self._described.get(scraper["dataset_id"], {})
                    else:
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
