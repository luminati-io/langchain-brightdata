"""Tool that reads a web page through the Bright Data Fetch API."""

import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Literal, Optional, Tuple, Type

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, PrivateAttr

from ._utilities import FETCH_TIMEOUT, BrightDataWebFetchAPIWrapper

PageFormat = Literal["markdown", "text", "html"]
# What a model may ask for. The page source ("html") is far larger than the page a
# person reads, so only a developer can choose it, when creating the tool.
ReadingFormat = Literal["markdown", "text"]

# Characters of the page in one reply, unless the tool is created with another number.
MAX_CHARS = 40000
# A long page is held in memory so its next part needs no second request: at most
# this many pages for each tool, each for this many seconds after it was last read.
HELD_PAGES = 5
HELD_SECONDS = 600

_URL = "The full URL of the page to read, starting with https://"
_START = "To read the next part of a long page, pass the start value the previous reply gave."


class BrightDataWebFetchInput(BaseModel):
    """Input for BrightDataWebFetch."""

    url: str = Field(description=_URL)

    format: Optional[ReadingFormat] = Field(
        default=None,
        description=(
            'How to return the page: "markdown" (default, best for reading) or '
            '"text" (plain text).'
        ),
    )

    start: Optional[int] = Field(default=0, description=_START)


class BrightDataWebFetchFixedFormatInput(BaseModel):
    """Input for a BrightDataWebFetch whose format was set when it was created."""

    url: str = Field(description=_URL)

    start: Optional[int] = Field(default=0, description=_START)


class _HeldPages:
    """The last few long pages one tool read, so a next part is cut from the same text.

    Bounded by count (the page read longest ago goes first) and by age (the time since
    a page was last read, so a page that is being read part by part stays). Nothing is
    shared between tools, and nothing is written to disk.
    """

    def __init__(self) -> None:
        self.clock: Callable[[], float] = time.monotonic
        self._pages: "OrderedDict[Tuple[str, str], Tuple[float, str]]" = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Tuple[str, str]) -> Optional[str]:
        with self._lock:
            held = self._pages.get(key)
            if held is None:
                return None
            if self.clock() - held[0] > HELD_SECONDS:
                del self._pages[key]
                return None
            self._pages[key] = (self.clock(), held[1])
            self._pages.move_to_end(key)
            return held[1]

    def put(self, key: Tuple[str, str], page: str) -> None:
        with self._lock:
            self._pages.pop(key, None)
            self._pages[key] = (self.clock(), page)
            while len(self._pages) > HELD_PAGES:
                self._pages.popitem(last=False)

    def drop(self, key: Tuple[str, str]) -> None:
        with self._lock:
            self._pages.pop(key, None)

    def __len__(self) -> int:
        return len(self._pages)

    def __deepcopy__(self, memo: Any) -> "_HeldPages":
        # A copy of the tool starts with no pages: a lock cannot be copied.
        return _HeldPages()

    def __reduce__(self) -> Any:
        return (_HeldPages, ())


def _part_end(page: str, start: int, max_chars: int) -> int:
    """Where the part that begins at `start` ends: after the last line break within
    `max_chars`, or at `max_chars` when one line is longer than that."""
    limit = start + max_chars
    if limit >= len(page):
        return len(page)
    line_break = page.rfind("\n", start, limit)
    return limit if line_break == -1 else line_break + 1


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

    A page longer than 40,000 characters comes in parts. The page itself is never
    changed: each part is a slice of it, cut on a line break, followed by one line that
    says where the part ends and which ``start`` reads the next one. To change the size
    of a part, or to get every page whole:

        .. code-block:: python

            tool = BrightDataWebFetch(max_chars=100000)
            tool = BrightDataWebFetch(max_chars=None)

    A model can ask for markdown or plain text. The page source is for developers:

        .. code-block:: python

            tool = BrightDataWebFetch(format="html")

    A tool created with ``format`` always returns that format, and the model is not
    offered a choice.
    """

    name: str = "brightdata_web_fetch"
    description: str = (
        "Read one web page and return its content as markdown, including pages that block "
        "ordinary requests. Use it when you have a URL and need what the page says. "
        "Input is the page URL. A long page comes in parts: each part ends with a line "
        "that gives the start value to pass to read the next part."
    )

    args_schema: Type[BaseModel] = BrightDataWebFetchInput
    handle_tool_error: bool = True

    format: PageFormat = "markdown"
    """The format of the page: "markdown", "text" or "html" (the page source).

    Left unset, pages come as markdown and the model may ask for "text" instead. Set
    when creating the tool, it is the only format the tool returns.
    """

    max_chars: Optional[int] = Field(default=MAX_CHARS, gt=0)
    """Characters of the page in one reply. Set it when creating the tool.

    A longer page comes in parts, and the line added after a part is not counted.
    ``None`` returns every page whole, whatever its size.
    """

    timeout: float = Field(default=FETCH_TIMEOUT, gt=0, allow_inf_nan=False)
    """Seconds to wait for one page, in all. Set it when creating the tool.

    No request is sent after this limit; one that is already on its way can end a moment
    later. Bright Data answers "still working" only after about a minute, so a limit
    under 75 seconds leaves no time to follow a slow page.
    """

    api_wrapper: BrightDataWebFetchAPIWrapper = Field(default_factory=BrightDataWebFetchAPIWrapper)

    _held: _HeldPages = PrivateAttr(default_factory=_HeldPages)

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the BrightDataWebFetch tool."""
        if "bright_data_api_key" in kwargs:
            kwargs["api_wrapper"] = BrightDataWebFetchAPIWrapper(
                bright_data_api_key=kwargs["bright_data_api_key"]
            )
        # A developer who sets the format has chosen it: the model is not asked.
        if "format" in kwargs and "args_schema" not in kwargs:
            kwargs["args_schema"] = BrightDataWebFetchFixedFormatInput

        super().__init__(**kwargs)

    def _run(
        self,
        url: str,
        format: Optional[PageFormat] = None,
        start: Optional[int] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Read the page at `url`, or the part of it that begins at `start`."""
        start = start or 0
        key = (url, format or self.format)
        if start < 0:
            # Refused before any request. The length is known only for a page that is held.
            held = self._held.get(key)
            length = "" if held is None else f": {url} is {len(held):,} characters long"
            raise ToolException(f'start must be 0 or more{length}. Got "{start}".')
        # A next part is cut from the page as it was first read. A read from the top
        # always asks Bright Data, so the page is never older than the call.
        page = self._held.get(key) if start else None
        if page is None:
            try:
                page = self.api_wrapper.fetch_page(url, format=key[1], timeout=self.timeout)
            except Exception as e:
                raise ToolException(str(e)) from e
            if self.max_chars is not None and len(page) > self.max_chars:
                self._held.put(key, page)
            else:
                self._held.drop(key)
        if start >= len(page):
            raise ToolException(
                f"start must be a number from 0 to {len(page) - 1:,}: {url} is "
                f'{len(page):,} characters long. Got "{start}".'
            )

        end = len(page) if self.max_chars is None else _part_end(page, start, self.max_chars)
        if start == 0 and end == len(page):
            return page
        span = f"this is characters {start:,} to {end:,} of {len(page):,}"
        if end < len(page):
            note = (
                f"[Page continues: {span}. To read on, call again with the same url "
                f"and start={end}.]"
            )
        else:
            note = f"[End of page: {span}. The page is complete.]"
        return f"{page[start:end]}\n\n{note}"
