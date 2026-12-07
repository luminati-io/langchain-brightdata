import json
import warnings
from typing import Any, Dict, List, Literal, Optional, Type

from langchain_core._api import LangChainDeprecationWarning
from langchain_core.callbacks import (
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from ._utilities import (
    SEARCH_START_MAX,
    BrightDataSERPAPIWrapper,
    search_start,
    warn_results_count,
)

# A missing zone is created in the account, so its name is the developer's choice,
# made once on the tool. A search call, and so the model, cannot set it.
ZONE_IN_CALL = (
    "zone cannot be set in a search call. Set it once when creating the tool: "
    'BrightDataSERP(zone="your_zone").'
)


# Parts of a parsed reply that are the page's frame, not results.
_PAGE_FRAME = {"general", "input", "navigation", "pagination"}


def _holds_no_results(reply: Any) -> bool:
    """True for a parsed reply that holds the page's frame and nothing else, as Google
    jobs searches did on 2026-12-01: "general", "input" and the menu links only."""
    if isinstance(reply, str):
        try:
            reply = json.loads(reply)
        except ValueError:
            return False
    return isinstance(reply, dict) and bool(reply) and set(reply) <= _PAGE_FRAME


# The only parts a parsed reply holds when Bright Data did not read the engine's page.
_UNREAD_PARTS = {"general", "input"}


def _was_not_read(reply: Any) -> bool:
    """True for a parsed reply with no results and not even the query: Bright Data did not
    read the engine's page, so other words would get the same reply.

    Seen on 2026-12-07 from a zone whose default response format was Markdown, before a
    parsed search named its format in the request: Google's reply held "general" and
    "input", Bing's "general" only, and neither "general" had a "query". Every recorded
    page that was read has one (tests/fixtures/serp)."""
    if isinstance(reply, str):
        try:
            reply = json.loads(reply)
        except ValueError:
            return False
    if not isinstance(reply, dict) or not set(reply) <= _UNREAD_PARTS:
        return False
    general = reply.get("general")
    return not (isinstance(general, dict) and general.get("query"))


# Raw HTML is a whole page, far too large for a model to read, so the model cannot ask
# for it. parse_results stays a setting of the tool. In 0.2.0 it was also an input of a
# search call, and invoke({"query": ..., "parse_results": True}) was the documented way to
# get JSON. Such a call still works when the value is what the tool does anyway.
_BOOL = TypeAdapter(bool)


def _parse_results_in_call(value: Any, on_tool: bool) -> None:
    """Refuse a parse_results value in a call that the tool would not follow. Warn, once,
    about one that it would: the value is ignored either way."""
    try:
        asked = _BOOL.validate_python(value)
    except ValidationError:
        asked = None
    does = "parsed results" if on_tool else "raw HTML"
    if asked != on_tool:
        shown = value if isinstance(value, bool) else json.dumps(value, default=str)[:50]
        other = "raw HTML" if on_tool else "parsed results"
        raise ToolException(
            f"parse_results={shown} cannot be set in a search call, because this tool "
            f"returns {does}: to get {other}, create the tool with "
            f"BrightDataSERP(parse_results={not on_tool})."
        )
    # For a direct invoke() the stack level points at the calling line, as for
    # results_count.
    warnings.warn(
        f"parse_results in a search call is deprecated and ignored: this tool already "
        f"returns {does}. Remove it from the call. It is set when the tool is created: "
        f"BrightDataSERP(parse_results={on_tool}).",
        LangChainDeprecationWarning,
        stacklevel=5,
    )


# What a concise reply keeps of each result.
_RESULT_FIELDS = ("link", "title", "description")
# search_type -> the part of Bright Data's parsed page that holds that search's results.
# Names read from recorded replies on 2026-12-03. "jobs": a jobs search returns a web page
# today: the reply's input.original_url has no "ibp" (the tool sends ibp=htl;jobs
# unencoded; seen on 2026-12-03). Its jobs box, when it has one, is "jobs.items".
_TYPED_RESULTS = {"shop": "shopping", "nws": "news", "isch": "images", "jobs": "jobs"}
# The parts only a page of search results has. A JSON reply with none of them, or with an
# "error" part, is not a page of results.
_PAGE_KEYS = _PAGE_FRAME | {"organic"} | set(_TYPED_RESULTS.values())


def _kept(value: Any) -> bool:
    """False for a missing value and for embedded image data ("data:image/...;base64,...")."""
    if value is None:
        return False
    return not (isinstance(value, str) and value.lstrip().lower().startswith("data:"))


def _organic_result(item: Dict[str, Any]) -> Dict[str, Any]:
    """A web result with its link, title and description exactly as the engine sent them."""
    return {name: item[name] for name in _RESULT_FIELDS if name in item and _kept(item[name])}


def _typed_result(item: Dict[str, Any]) -> Dict[str, Any]:
    """A shopping, news, image or job result in the shape of a web result. The description
    is the item's own description, else its snippet, else its source. A product has none
    of these, so its description is its price and shop."""
    result: Dict[str, Any] = {}
    for name, sources in (("link", ("link", "url")), ("title", ("title", "name"))):
        for source in sources:
            if _kept(item.get(source)) and item[source] != "":
                result[name] = item[source]
                break
    described = [
        item[name]
        for name in ("description", "snippet", "source")
        if isinstance(item.get(name), str) and item[name].strip() and _kept(item[name])
    ]
    if described:
        result["description"] = described[0]
    else:
        facts = [
            f"{label}: {item[name]}."
            for label, name in (("Price", "price"), ("Shop", "shop"))
            if isinstance(item.get(name), (str, int, float)) and str(item[name]).strip()
        ]
        if facts:
            result["description"] = " ".join(facts)
    return result


def _items(section: Any) -> Optional[List[Any]]:
    """The list of items of a part of the page, or None when the part holds no list."""
    if isinstance(section, dict):
        section = section.get("items")
    return section if isinstance(section, list) else None


def _not_a_page(page: Dict[str, Any], engine: str, query: str) -> str:
    """One sentence for a JSON reply that is not a page of results."""
    if len(query) > 100:
        query = query[:100] + "..."
    names = [json.dumps(name, ensure_ascii=False) for name in list(page)[:10]]
    if len(page) > 10:
        names.append("...")
    if not names:
        had = "no top-level keys"
    elif len(names) == 1:
        had = f"the one top-level key {names[0]}"
    else:
        had = "the top-level keys " + ", ".join(names)
    return (
        f'{engine.strip().capitalize()} search for "{query}" got a reply that is not a page '
        f"of results, with {had}."
    )


def _concise(body: str, search_type: Optional[str], engine: str, query: str) -> str:
    """The results of a parsed reply and nothing else, as compact JSON text:

        {"organic": [{"link": ..., "title": ..., "description": ...}, ...],
         "next_start": 10, "omitted": ["general", "navigation", ...]}

    Every result that has a link or a title is kept. "next_start" is the engine's own
    pagination.next_page_start, when it reports a next page. "omitted" names every part of
    the page that was left out. "note" says how many items were left out because they had
    no link and no title, when there were any.

    A page with other parts but no results gives "organic": []. A JSON object that is not
    a page of results (it has an "error" part, or none of the parts of a page) raises a
    ToolException. A reply that is not a JSON object (HTML, an error text) is returned as
    it is.
    """
    try:
        page = json.loads(body)
    except ValueError:
        return body
    if not isinstance(page, dict):
        return body
    if "error" in page or not set(page) & _PAGE_KEYS:
        raise ToolException(_not_a_page(page, engine, query))

    kept = {"organic"}
    found: List[Dict[str, Any]] = []
    items = 0
    typed = _TYPED_RESULTS.get(search_type or "")
    typed_items = _items(page.get(typed)) if typed else None
    if typed_items is not None:
        kept.add(typed)
        items += len(typed_items)
        found.extend(_typed_result(item) for item in typed_items if isinstance(item, dict))
    organic_items = _items(page.get("organic")) or []
    items += len(organic_items)
    found.extend(_organic_result(item) for item in organic_items if isinstance(item, dict))
    # An item with neither a link nor a title tells the model nothing it can use, and an
    # item that is not an object has neither.
    results = [result for result in found if result.get("link") or result.get("title")]

    reply: Dict[str, Any] = {"organic": results}
    pagination = page.get("pagination")
    next_start = pagination.get("next_page_start") if isinstance(pagination, dict) else None
    # A value the tool would refuse as start is no use to the model.
    if isinstance(next_start, int) and not isinstance(next_start, bool):
        if 0 <= next_start <= SEARCH_START_MAX:
            reply["next_start"] = next_start
    reply["omitted"] = [name for name in page if name not in kept]
    dropped = items - len(results)
    if dropped:
        reply["note"] = (
            f"{dropped} result{'s' if dropped > 1 else ''} with no link and no title "
            f"{'were' if dropped > 1 else 'was'} left out."
        )
    return json.dumps(reply, ensure_ascii=False, separators=(",", ":"))


class BrightDataSERPInput(BaseModel):
    """Input for BrightData's SERP API."""

    query: str = Field(description="Search query to perform with the SERP API")

    @model_validator(mode="before")
    @classmethod
    def _zone_is_set_on_the_tool(cls, data: Any) -> Any:
        # Backstop for code that validates this schema itself. Tool calls are
        # refused earlier, in BrightDataSERP._to_args_and_kwargs.
        if isinstance(data, dict) and data.get("zone") is not None:
            raise ValueError(ZONE_IN_CALL)
        return data

    # The settings below default to None here, so a call that leaves one out gets the
    # value set on the tool. A default written here would override the tool's.
    search_engine: Optional[str] = Field(
        default=None,
        description="""Search engine to use for the query: "google" or "bing".

        Default is "google", unless the tool was created with another.
        """,
        # Shown to the model as the only choices. A wrong value is answered with a
        # readable error from the wrapper instead of a validation exception.
        json_schema_extra={"enum": ["google", "bing"]},
    )
    
    country: Optional[str] = Field(
        default=None,
        description="""Two-letter country code for localized search results.
        
        Examples: "us", "gb", "de", "jp", etc.
        
        Default is "us", unless the tool was created with another.
        On Bing the country is followed most of the time, not always.
        """
    )
    
    language: Optional[str] = Field(
        default=None,
        description="""Language code for the search results.
        
        Examples: "en", "es", "fr", "de", "pt-BR".
        
        Default is "en", unless the tool was created with another.
        Google only in practice: Bing answers in the language of the country.
        """
    )
    
    search_type: Optional[str] = Field(
        default=None,
        description="""Type of search to perform. Google only: Bing has no search types.

        Options include:
        - None: Regular web search. This is the default, unless the tool was created with another.
        - "isch": Images search
        - "shop": Shopping search
        - "nws": News search
        - "jobs": Returns the regular web results, with the box of jobs first when Google shows one.
        """
    )
    
    device_type: Optional[str] = Field(
        default=None,
        description="""Device type to simulate for the search.
        
        Options include:
        - None: Desktop device. This is the default, unless the tool was created with another.
        - "mobile": Generic mobile device
        - "ios": iOS device (iPhone)
        - "android": Android device
        """
    )
    
    start: Optional[int] = Field(
        default=None,
        description=(
            "To get the next page of results, pass the next_start value of the previous reply."
        ),
    )


class BrightDataSERP(BaseTool):
    """Tool that uses Bright Data's SERP API to perform search engine queries.

    This tool allows you to search the web and get results from various search engines,
    with options for geo-targeting, language, device type, and search type.

    Settings of the tool, which a search call (and so the model) cannot change:

    - ``reply_format``: ``"concise"`` (the default) returns the results only, as compact
      JSON text: ``{"organic": [{"link", "title", "description"}, ...], "next_start": 10,
      "omitted": [...]}``. Every result with a link or a title is kept. ``next_start`` is
      the value to pass as ``start`` for the next page, and ``omitted`` names the parts of
      the page that were left out. A shopping, news or image search returns its results
      in the same shape. ``"full"`` returns Bright Data's whole parsed page, unchanged: it
      can be over a million characters for a shopping search. (``response_format`` is
      LangChain's own setting of every tool, and is left as LangChain defines it.)
    - ``parse_results``: ``False`` returns the raw page instead of parsed results: HTML,
      unless the zone is set to return another format.
    - ``zone``: the SERP API zone to search through.
    """

    name: str = "brightdata_serp"
    description: str = (
        "Search the web with Google or Bing and get the results page: titles, links and "
        "short snippets. Use it to find pages when the answer could be anywhere on the web. "
        "When the answer is data inside one specific website or app, named or implied, "
        "one item or many, do not start here: call brightdata_search_scrapers first and "
        "search only if no scraper fits. It returns pointers to pages, not what is inside "
        "them, and a snippet can lack the exact detail: to read a page, use "
        "brightdata_web_fetch. On Google, results can be limited to images, "
        "shopping or news; Bing has no search types. "
        "The reply holds each result's title, link and description, and a next_start value: "
        "pass it as start to get the next page."
    )

    args_schema: Type[BaseModel] = BrightDataSERPInput
    handle_tool_error: bool = True

    zone: str = "serp"
    search_engine: str = "google"
    country: str = "us"
    language: str = "en"
    # Does nothing: Google and Bing no longer let a request choose the number of
    # results. Still accepted so existing code keeps working. Removed in 0.4.0.
    results_count: Optional[int] = None
    search_type: Optional[str] = None
    device_type: Optional[str] = None
    # The same default on every langchain-core version: structured JSON. Set on the tool
    # only: the model is not offered raw HTML.
    parse_results: bool = True
    # "concise": the results only, each with its link, title and description. "full":
    # Bright Data's whole parsed page, unchanged. Set on the tool only. Not named
    # response_format: BaseTool already has a field of that name, with other values.
    reply_format: Literal["concise", "full"] = "concise"

    api_wrapper: BrightDataSERPAPIWrapper = Field(default_factory=BrightDataSERPAPIWrapper)

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the BrightDataSERP tool."""
        if "bright_data_api_key" in kwargs:
            kwargs["api_wrapper"] = BrightDataSERPAPIWrapper(
                bright_data_api_key=kwargs["bright_data_api_key"]
            )

        if kwargs.get("results_count") is not None:
            warn_results_count(stacklevel=3)

        super().__init__(**kwargs)

    def _to_args_and_kwargs(self, tool_input: Any, *args: Any, **kwargs: Any) -> Any:
        # Refused here, before validation, so it reaches the model as readable text
        # like this tool's other errors. A validation error raised by the input
        # schema as a whole arrives blank on some agent executors, and a bad start
        # would otherwise reach the caller as a pydantic error dump.
        if isinstance(tool_input, dict):
            if tool_input.get("zone") is not None:
                raise ToolException(ZONE_IN_CALL)
            if tool_input.get("start") is not None:
                try:
                    search_start(tool_input["start"])
                except ValueError as error:
                    raise ToolException(str(error)) from None
            if "parse_results" in tool_input:
                # Not an input any more, and not in the schema. A value that matches the
                # tool is ignored with a warning; one that does not is refused, so a call
                # that asked for raw HTML never gets parsed results without being told.
                asked = tool_input["parse_results"]
                tool_input = {k: v for k, v in tool_input.items() if k != "parse_results"}
                if asked is not None:
                    _parse_results_in_call(asked, self.parse_results)
            if tool_input.get("results_count") is not None:
                # Still accepted, and it does nothing: say so instead of dropping it
                # silently. For a direct invoke() the stack level points at the calling
                # line. Through run(), async calls, batch or an agent it points at
                # library code.
                warn_results_count(stacklevel=5)
        return super()._to_args_and_kwargs(tool_input, *args, **kwargs)

    def _run(
        self,
        query: str,
        search_engine: Optional[str] = None,
        country: Optional[str] = None,
        language: Optional[str] = None,
        search_type: Optional[str] = None,
        device_type: Optional[str] = None,
        start: Optional[int] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        """Execute a search query using the Bright Data SERP API.

        Returns text. With reply_format="concise" (the default) it is the results only;
        with "full", or with parse_results=False, it is Bright Data's reply as it arrived.
        """
        try:
            search_engine_to_use = search_engine if search_engine is not None else self.search_engine
            country_to_use = country if country is not None else self.country
            language_to_use = language if language is not None else self.language
            search_type_to_use = search_type if search_type is not None else self.search_type
            device_type_to_use = device_type if device_type is not None else self.device_type
            parse_results_to_use = self.parse_results

            results = self.api_wrapper.get_search_results(
                query=query,
                zone=self.zone,
                search_engine=search_engine_to_use,
                country=country_to_use,
                language=language_to_use,
                search_type=search_type_to_use,
                device_type=device_type_to_use,
                parse_results=parse_results_to_use,
                start=start,
            )

            if not results or (isinstance(results, dict) and not results.get("results") and not results.get("content")):

                error_message = (
                    f"No search results found for '{query}'. "
                    f"Try modifying your search parameters."
                )
                raise ToolException(error_message)

            if parse_results_to_use and _holds_no_results(results):
                engine_name = str(search_engine_to_use).strip().capitalize()
                if _was_not_read(results):
                    raise ToolException(
                        f'Bright Data returned an empty page for "{query}": it holds no '
                        f"results and not even the query, so {engine_name}'s page was not "
                        "read. Other words will not help. Check the settings of the zone "
                        f'"{self.zone}" at https://brightdata.com/cp/zones.'
                    )
                asked_type = (
                    f' with search_type "{search_type_to_use}"' if search_type_to_use else ""
                )
                raise ToolException(
                    f'{engine_name} returned a page with '
                    f'no results in it for "{query}"{asked_type}. Try other words'
                    + (", or leave search_type empty." if search_type_to_use else ".")
                )

            if (
                self.reply_format == "concise"
                and parse_results_to_use
                and isinstance(results, str)
            ):
                return _concise(
                    results, search_type_to_use, str(search_engine_to_use), query
                )
            return results
        except Exception as e:
            if isinstance(e, ToolException):
                raise e
            # The key is taken out of the message, and out of the cause when it is there.
            if isinstance(e, ValueError):
                # Already a full message: what failed, why, and what to do next.
                error = self.api_wrapper._tool_error(str(e), e)
            else:
                error = self.api_wrapper._tool_error(
                    f"Error performing search for '{query}': {e}", e
                )
        # Raised after the except block, so Python does not attach `e` as its context.
        raise error
