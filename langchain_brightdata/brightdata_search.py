import json
from typing import Any, Dict, Optional, Type

from langchain_core.callbacks import (
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, model_validator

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
    
    parse_results: Optional[bool] = Field(
        default=None,
        description="""Whether to return parsed JSON results.
        
        True returns structured JSON. This is the default, unless the tool was created with another.
        Set to False to get raw HTML response.
        """
    )

class BrightDataSERP(BaseTool):
    """Tool that uses Bright Data's SERP API to perform search engine queries.
    
    This tool allows you to search the web and get results from various search engines,
    with options for geo-targeting, language, device type, and search type.
    """

    name: str = "brightdata_serp"
    description: str = (
        "Perform search engine queries with geo-targeting and customization options. "
        "Useful for finding information on the web from specific countries or languages. "
        "Returns search engine results. On Google they can be limited to images, shopping, news or jobs. "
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
    # The same default on every langchain-core version: structured JSON.
    parse_results: bool = True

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
        if isinstance(tool_input, dict) and tool_input.get("zone") is not None:
            raise ToolException(ZONE_IN_CALL)
        if isinstance(tool_input, dict) and tool_input.get("results_count") is not None:
            # Still accepted, and it does nothing: say so instead of dropping it silently.
            # For a direct invoke() the stack level points at the calling line. Through
            # run(), async calls, batch or an agent it points at library code.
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
        parse_results: Optional[bool] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> Dict[str, Any]:
        """Execute a search query using the Bright Data SERP API."""
        try:
            search_engine_to_use = search_engine if search_engine is not None else self.search_engine
            country_to_use = country if country is not None else self.country
            language_to_use = language if language is not None else self.language
            search_type_to_use = search_type if search_type is not None else self.search_type
            device_type_to_use = device_type if device_type is not None else self.device_type
            parse_results_to_use = parse_results if parse_results is not None else self.parse_results

            results = self.api_wrapper.get_search_results(
                query=query,
                zone=self.zone,
                search_engine=search_engine_to_use,
                country=country_to_use,
                language=language_to_use,
                search_type=search_type_to_use,
                device_type=device_type_to_use,
                parse_results=parse_results_to_use,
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
