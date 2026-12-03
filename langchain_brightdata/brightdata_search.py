import json
import warnings
from typing import Any, Dict, List, Literal, Optional, Type

from langchain_core._api import LangChainDeprecationWarning
from langchain_core.callbacks import (
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, TypeAdapter, ValidationError, model_validator

from ._utilities import BrightDataSERPAPIWrapper, warn_results_count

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
# today, because Bright Data drops Google's jobs parameter (seen on 2026-12-03: its
# input.original_url has no "ibp"). Its jobs box, when it has one, is "jobs.items".
_TYPED_RESULTS = {"shop": "shopping", "nws": "news", "isch": "images", "jobs": "jobs"}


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


def _items(section: Any) -> List[Dict[str, Any]]:
    if isinstance(section, dict):
        section = section.get("items")
    if not isinstance(section, list):
        return []
    return [item for item in section if isinstance(item, dict)]


def _concise(body: str, search_type: Optional[str] = None) -> str:
    """The results of a parsed reply and nothing else, as JSON text:

        {"organic": [{"link": ..., "title": ..., "description": ...}, ...],
         "next_start": 10, "omitted": ["general", "navigation", ...]}

    Every result is kept. "next_start" is the engine's own pagination.next_page_start,
    when it reports a next page. "omitted" names every part of the page that was left
    out. A reply that is not a parsed page (HTML, an error text) is returned as it is.
    """
    try:
        page = json.loads(body)
    except ValueError:
        return body
    if not isinstance(page, dict):
        return body

    kept = {"organic"}
    results: List[Dict[str, Any]] = []
    typed = _TYPED_RESULTS.get(search_type or "")
    if typed and _items(page.get(typed)):
        kept.add(typed)
        results.extend(_typed_result(item) for item in _items(page[typed]))
    results.extend(_organic_result(item) for item in _items(page.get("organic")))

    reply: Dict[str, Any] = {"organic": results}
    pagination = page.get("pagination")
    next_start = pagination.get("next_page_start") if isinstance(pagination, dict) else None
    if isinstance(next_start, int) and not isinstance(next_start, bool):
        reply["next_start"] = next_start
    reply["omitted"] = [name for name in page if name not in kept]
    return json.dumps(reply, ensure_ascii=False)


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
        - "jobs": Jobs search. Google sometimes returns no listings; the tool then says so.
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

    - ``reply_format``: ``"concise"`` (the default) returns the results only, as JSON
      text: ``{"organic": [{"link", "title", "description"}, ...], "next_start": 10,
      "omitted": [...]}``. Every result is kept. ``next_start`` is the value to pass as
      ``start`` for the next page, and ``omitted`` names the parts of the page that were
      left out. A shopping, news or image search returns its results in the same
      shape. ``"full"`` returns Bright Data's whole parsed page, unchanged: it can be
      over a million characters for a shopping search. (``response_format`` is
      LangChain's own setting of every tool, and is left as LangChain defines it.)
    - ``parse_results``: ``False`` returns the raw HTML page instead of parsed results.
    - ``zone``: the SERP API zone to search through.
    """

    name: str = "brightdata_serp"
    description: str = (
        "Perform search engine queries with geo-targeting and customization options. "
        "Useful for finding information on the web from specific countries or languages. "
        "Returns search engine results. On Google they can be limited to images, shopping, news or jobs. "
        "The reply holds each result's title, link and description, and a next_start value: "
        "pass it as start to get the next page. "
        "Input should be a search query along with optional parameters."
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
        # schema as a whole arrives blank on some agent executors.
        if isinstance(tool_input, dict):
            if tool_input.get("zone") is not None:
                raise ToolException(ZONE_IN_CALL)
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
                asked_type = (
                    f' with search_type "{search_type_to_use}"' if search_type_to_use else ""
                )
                raise ToolException(
                    f'{str(search_engine_to_use).strip().capitalize()} returned a page with '
                    f'no results in it for "{query}"{asked_type}. Try other words'
                    + (", or leave search_type empty." if search_type_to_use else ".")
                )

            if (
                self.reply_format == "concise"
                and parse_results_to_use
                and isinstance(results, str)
            ):
                return _concise(results, search_type_to_use)
            return results
        except Exception as e:
            if isinstance(e, ToolException):
                raise e
            if isinstance(e, ValueError):
                # Already a full message: what failed, why, and what to do next.
                raise ToolException(str(e))
            raise ToolException(f"Error performing search for '{query}': {e}")
