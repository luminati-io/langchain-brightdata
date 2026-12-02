"""Tool that reads a web page through the Bright Data Fetch API."""

from typing import Any, Literal, Optional, Type

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

from ._utilities import FETCH_TIMEOUT, BrightDataWebFetchAPIWrapper

PageFormat = Literal["markdown", "text", "html"]


class BrightDataWebFetchInput(BaseModel):
    """Input for BrightDataWebFetch."""

    url: str = Field(description="The full URL of the page to read, starting with https://")

    format: Optional[PageFormat] = Field(
        default=None,
        description=(
            'How to return the page: "markdown" (default, best for reading), '
            '"text" (plain text) or "html" (the page source).'
        ),
    )


class BrightDataWebFetch(BaseTool):
    """Read one web page and return its content.

    Uses the Bright Data Fetch API, which gets past bot protection and needs only
    an API key. No zone is used or created.

    Setup:
        Set the ``BRIGHT_DATA_API_KEY`` environment variable, or pass
        ``bright_data_api_key`` when creating the tool.

    Example:
        .. code-block:: python

            from langchain_brightdata import BrightDataWebFetch

            tool = BrightDataWebFetch()
            tool.invoke({"url": "https://example.com"})

    A slow page is waited for up to 120 seconds. To change that:

        .. code-block:: python

            tool = BrightDataWebFetch(timeout=180)
    """

    name: str = "brightdata_web_fetch"
    description: str = (
        "Read one web page and return its content as markdown, including pages that block "
        "ordinary requests. Use it when you have a URL and need what the page says. "
        "Input is the page URL."
    )

    args_schema: Type[BaseModel] = BrightDataWebFetchInput
    handle_tool_error: bool = True

    format: PageFormat = "markdown"

    timeout: float = Field(default=FETCH_TIMEOUT, gt=0, allow_inf_nan=False)
    """Seconds to wait for one page, in all. Set it when creating the tool.

    No request is sent after this limit; one that is already on its way can end a moment
    later. Bright Data answers "still working" only after about a minute, so a limit
    under 75 seconds leaves no time to follow a slow page.
    """

    api_wrapper: BrightDataWebFetchAPIWrapper = Field(default_factory=BrightDataWebFetchAPIWrapper)

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the BrightDataWebFetch tool."""
        if "bright_data_api_key" in kwargs:
            kwargs["api_wrapper"] = BrightDataWebFetchAPIWrapper(
                bright_data_api_key=kwargs["bright_data_api_key"]
            )

        super().__init__(**kwargs)

    def _run(
        self,
        url: str,
        format: Optional[PageFormat] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Read the page at `url`."""
        try:
            return self.api_wrapper.fetch_page(
                url, format=format or self.format, timeout=self.timeout
            )
        except Exception as e:
            # The key is taken out of the message, and out of the cause when it is there.
            error = self.api_wrapper._tool_error(str(e), e)
        # Raised after the except block, so Python does not attach `e` as its context.
        raise error
