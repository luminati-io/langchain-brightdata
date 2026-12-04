"""Tool that reads a web page through the Bright Data Fetch API."""

import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Literal, Optional, Tuple, Type, get_args
from urllib.parse import urldefrag

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field, PrivateAttr, model_validator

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

# Said in the last line of a part that may not follow the part before it.
_READ_AGAIN = "The page was read again, so this part may not line up exactly with the one before."
_CHANGED = (
    "This page changed when it was last read from the top: a start from an earlier "
    "reply may not line up."
)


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


def _fixed_format_input(fixed: str, name: str) -> Type[BaseModel]:
    """The input of a tool that always returns `fixed`. The model is offered no format,
    and an input that asks for another one is refused instead of being dropped."""

    class FixedFormatInput(BrightDataWebFetchFixedFormatInput):
        @model_validator(mode="before")
        @classmethod
        def _only_the_set_format(cls, data: Any) -> Any:
            asked = data.get("format") if isinstance(data, dict) else None
            if asked is not None and asked != fixed:
                raise ToolException(
                    f'This tool always returns "{fixed}": the format cannot be changed in '
                    f'the input. Got "{asked}".'
                )
            return data

    FixedFormatInput.__name__ = FixedFormatInput.__qualname__ = name
    FixedFormatInput.__doc__ = BrightDataWebFetchFixedFormatInput.__doc__
    return FixedFormatInput


# One input class for each format, each under its own name in this module, so a tool
# that holds one can be pickled. The names do not say the format: a model that is
# offered no choice is not shown one either.
_FIXED_FORMAT_INPUTS = {}
for _number, _format in enumerate(get_args(PageFormat)):
    _name = f"_FixedFormatInput{_number}"
    _FIXED_FORMAT_INPUTS[_format] = globals()[_name] = _fixed_format_input(_format, _name)


class _HeldPages:
    """The last few long pages one tool read, so a next part is cut from the same text.

    Bounded by count (the page read longest ago goes first) and by age (the time since
    a page was last read, so a page that is being read part by part stays). Pages held
    too long are dropped whenever any page is read. There is no bound on the size of a
    page: up to HELD_PAGES pages of any size are in memory. Nothing is shared between
    tools, and nothing is written to disk.

    With each page goes one fact: whether the read from the top that put it here found
    another text than the one held before. A reader who is partway through the older
    text is then told that its `start` may not line up.
    """

    def __init__(self) -> None:
        self.clock: Callable[[], float] = time.monotonic
        self._pages: "OrderedDict[Tuple[str, str], Tuple[float, str, bool]]" = OrderedDict()
        self._lock = threading.Lock()

    def _drop_expired(self) -> None:
        now = self.clock()
        for key in [key for key, held in self._pages.items() if now - held[0] > HELD_SECONDS]:
            del self._pages[key]

    def get(self, key: Tuple[str, str]) -> Optional[Tuple[str, bool]]:
        """The held page and whether it replaced another text, or None."""
        with self._lock:
            self._drop_expired()
            held = self._pages.get(key)
            if held is None:
                return None
            self._pages[key] = (self.clock(), held[1], held[2])
            self._pages.move_to_end(key)
            return held[1], held[2]

    def put(self, key: Tuple[str, str], page: str) -> None:
        with self._lock:
            self._drop_expired()
            before = self._pages.pop(key, None)
            changed = before is not None and before[1] != page
            self._pages[key] = (self.clock(), page, changed)
            while len(self._pages) > HELD_PAGES:
                self._pages.popitem(last=False)

    def drop(self, key: Tuple[str, str]) -> None:
        with self._lock:
            self._drop_expired()
            self._pages.pop(key, None)

    def __len__(self) -> int:
        return len(self._pages)

    def __deepcopy__(self, memo: Any) -> "_HeldPages":
        # A copy of the tool starts with no pages: a lock cannot be copied.
        return _HeldPages()

    def __reduce__(self) -> Any:
        return (_HeldPages, ())


def _part_end(page: str, start: int, max_chars: int) -> int:
    """Where the part that begins at `start` ends: after the last line break in the later
    half of the `max_chars` that follow, or at `max_chars` when there is none. A line
    break earlier than that is not used, so one short line before a very long one does
    not make a part of a few characters."""
    limit = start + max_chars
    if limit >= len(page):
        return len(page)
    line_break = page.rfind("\n", start + max_chars // 2, limit)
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

    A page longer than 40000 characters comes in parts. The page itself is never
    changed: each part is a slice of it, cut on a line break in the later half of the
    part (or at the limit when there is none), followed by one line that says where the
    part ends and which ``start`` reads the next one. To change the size of a part, or
    to get every page whole:

        .. code-block:: python

            tool = BrightDataWebFetch(max_chars=100000)
            tool = BrightDataWebFetch(max_chars=None)

    The next part is cut from the page as it was read, with no new request: each tool
    keeps the last 5 long pages it read in memory, each for 10 minutes after it was
    last read. The bound is the number of pages, not their size: up to 5 pages of any
    size. A page is held under its URL without the ``#fragment`` and is otherwise not
    normalised, so ``/page`` and ``/page/`` are two pages. When a part is asked for and
    the page is no longer held, the page is read again and the last line of the reply
    says so, because the new text may not line up with the part before. A copy of the
    tool (``model_copy``, ``copy.copy``, ``copy.deepcopy``) starts with no pages.

    A model can ask for markdown or plain text. The page source is for developers:

        .. code-block:: python

            tool = BrightDataWebFetch(format="html")

    A tool created with ``format`` always returns that format. The model is not offered
    a choice, and an input that asks for another format is refused. The same holds for
    a subclass that changes the default of ``format``. Set ``format`` when creating the
    tool: assigning it later (``tool.format = "html"``) does not change what the model
    is offered or what an input may ask for.
    """

    name: str = "brightdata_web_fetch"
    description: str = (
        "Read one web page and return its content as markdown, including pages that block "
        "ordinary requests. Use it when you have a URL and need what the page says. "
        "Input is the page URL. Use it when you already have the URL; it does not search. "
        "A long page comes in parts: each part ends with a line "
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
        # A developer who sets the format has chosen it: the model is not asked. The
        # format is set when it is passed here, or when a subclass changed the default.
        fields = type(self).model_fields
        if "format" in kwargs:
            fixed = kwargs["format"]
        elif fields["format"].default != BrightDataWebFetch.model_fields["format"].default:
            fixed = fields["format"].default
        else:
            fixed = None
        if (
            "args_schema" not in kwargs
            and fields["args_schema"].default is BrightDataWebFetchInput
            and isinstance(fixed, str)
            and fixed in _FIXED_FORMAT_INPUTS
        ):
            kwargs["args_schema"] = _FIXED_FORMAT_INPUTS[fixed]

        super().__init__(**kwargs)

    def __copy__(self) -> "BrightDataWebFetch":
        # A shallow copy (this is what model_copy makes) would share the held pages
        # with the tool it was copied from. Each tool holds its own.
        copied = super().__copy__()
        copied._held = _HeldPages()
        return copied

    def _run(
        self,
        url: str,
        format: Optional[PageFormat] = None,
        start: Optional[int] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Read the page at `url`, or the part of it that begins at `start`."""
        if self.max_chars is not None and self.max_chars < 1:
            # Refused when the tool is created; this is for a value assigned later,
            # which would give empty parts that never reach the end of the page.
            raise ValueError(f"max_chars must be above 0, or None. Got {self.max_chars!r}.")
        start = start or 0
        # The fragment is not part of the page; nothing else in the URL is touched.
        key = (urldefrag(url)[0], format or self.format)
        if start < 0:
            # Refused before any request. The length is known only for a page that is held.
            held = self._held.get(key)
            length = "" if held is None else f": {url} is {len(held[0])} characters long"
            raise ToolException(f'start must be 0 or more{length}. Got "{start}".')
        # A next part is cut from the page as it was first read. A read from the top
        # always asks Bright Data, so the page is never older than the call.
        held = self._held.get(key) if start else None
        warning = ""
        if held is None:
            error = None
            try:
                page = self.api_wrapper.fetch_page(url, format=key[1], timeout=self.timeout)
            except Exception as e:
                # The key is taken out of the message, and out of the cause when it is there.
                error = self.api_wrapper._tool_error(str(e), e)
            if error is not None:
                # Raised after the except block, so Python does not attach `e` as its context.
                raise error
            if self.max_chars is not None and len(page) > self.max_chars:
                self._held.put(key, page)
            else:
                self._held.drop(key)
            if start:
                # The part before this one was cut from an earlier read of the page.
                warning = _READ_AGAIN
        else:
            page = held[0]
            if held[1]:
                warning = _CHANGED
        if start >= len(page):
            if warning:
                raise ToolException(
                    f"start must be a number from 0 to {len(page) - 1}: the page was read "
                    f'again, and {url} is now {len(page)} characters long. Got "{start}".'
                )
            raise ToolException(
                f"start must be a number from 0 to {len(page) - 1}: {url} is "
                f'{len(page)} characters long. Got "{start}".'
            )

        end = len(page) if self.max_chars is None else _part_end(page, start, self.max_chars)
        if start == 0 and end == len(page):
            return page
        span = f"this is characters {start} to {end} of {len(page)}."
        if warning:
            span = f"{span} {warning}"
        if end < len(page):
            note = f"[Page continues: {span} To read on, call again with the same url and start={end}.]"
        else:
            note = f"[End of page: {span} The page is complete.]"
        return f"{page[start:end]}\n\n{note}"
