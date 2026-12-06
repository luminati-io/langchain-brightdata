"""Utility for Bright Data API interactions."""
import json
import re
import ssl
import time
import traceback
import urllib.parse
import warnings
from typing import Any, Dict, List, Optional

import aiohttp
import requests
from langchain_core._api import LangChainDeprecationWarning
from langchain_core.tools import ToolException
from langchain_core.utils import get_from_dict_or_env
from pydantic import BaseModel, ConfigDict, SecretStr, TypeAdapter, ValidationError, model_validator
from urllib3.exceptions import ConnectTimeoutError, MaxRetryError, ProtocolError
from urllib3.exceptions import ProxyError as UrllibProxyError
from urllib3.exceptions import SSLError as UrllibSSLError

BRIGHTDATA_API_URL = "https://api.brightdata.com"
# What an API key that can be sent looks like, once the spaces and line breaks at its ends
# are gone: visible ASCII characters only. requests and http.client refuse anything else
# in a header, and some versions of requests repeat the whole header in that error.
_KEY = re.compile(r"[!-~]+")
# A form of the key shorter than this is not searched for in messages: it would hide
# ordinary words. Real keys are far longer.
_KEY_SHORTEST_HIDDEN = 4

# Seconds. How long one search may take. Measured 2026-12-01: Google jobs answered in 27 to 60 s
# and Bing in 47 to 57 s, so a 60 s limit cut off answers that were on their way.
# 120 s is the limit BrightDataWebFetch has.
SEARCH_TIMEOUT = 120
# Measured on 2026-11-25: POST /zone took 32-52 s, and a new zone went on
# answering "not found" for up to 145 s after that.
ZONE_CREATE_TIMEOUT = 120
ZONE_READY_TIMEOUT = 240
ZONE_READY_POLL = 5
# A request with no timeout can hang for ever.
SCRAPER_TIMEOUT = 120

# Only these two return structured results (measured 2026-11-26, 10 runs per engine).
SEARCH_ENGINES = ("google", "bing")
# The query parameters below are the ones in Bright Data's SERP API documentation
# (read 2026-12-01):
# https://docs.brightdata.com/scraping-automation/serp-api/query-parameters/google
# https://docs.brightdata.com/scraping-automation/serp-api/query-parameters/bing
# Engine -> its names for the country and the language.
_SEARCH_LOCALE = {"google": ("gl", "hl"), "bing": ("cc", "setLang")}
# Engine -> its name for where a page of results starts.
_SEARCH_START = {"google": "start", "bing": "first"}
# The largest start the tool sends. Neither engine's page in the docs above names a
# largest value: they give 0, 10, 20 (Google) and 1, 11, 21 (Bing) as examples only.
# 1000 is 100 pages of about 10 results. The bound keeps a stray value such as 10**30
# from being sent as a paid request.
SEARCH_START_MAX = 1000
_WHOLE_NUMBER = TypeAdapter(int)
# Google only: Bing has no parameter for a search type. "tbm=isch" was retired in March
# 2026 in favour of "udm=2". A value not listed here is refused: sent as it is, a guess
# such as "news" cost two paid calls and 144 seconds before it failed.
_GOOGLE_SEARCH_TYPES = {
    "isch": "udm=2",
    "shop": "udm=28",
    "nws": "tbm=nws",
    "jobs": "ibp=htl;jobs",
}
# Bright Data blocks a query for 15 seconds after it fails, so an instant retry cannot work:
# https://docs.brightdata.com/scraping-automation/serp-api/debugging
SEARCH_RETRY_WAIT = 15
# Failures that the same request will hit again: the caller has to change something first.
_RATE_LIMIT_CODES = ("sr_rate_limit", "bucket_rate_limit", "client_10110")
# The 15-second block on one query. Sent as HTTP 429, but waiting does fix it.
_QUERY_BLOCKED_CODES = ("failed_query_rejected", "repeat_query_rejected")
# Bright Data says how long the block lasts: "after a minimum of 60 seconds".
_BLOCKED_FOR = re.compile(r"minimum of (\d+) seconds")
# What a country and a language code look like: "us", "de"; "en", "pt-BR", "zh-CN".
_COUNTRY = re.compile(r"[A-Za-z]{2}")
_LANGUAGE = re.compile(r"[A-Za-z]{2,3}([-_][A-Za-z0-9]{2,4})?")
# Device -> brd_mobile value. None and "desktop" send nothing.
_DEVICES = {"mobile": "1", "ios": "ios", "android": "android"}

# The Fetch API: one page per call, no zone. Tool format -> field in the reply.
FETCH_DATASET_ID = "gd_m6gjtfmeh43we6cqc"
FETCH_FIELDS = {"markdown": "markdown", "text": "html2text", "html": "page_html"}
# Seconds. The Fetch API holds a request for about one minute. Then it answers 202 with a
# snapshot id and goes on reading the page:
# https://docs.brightdata.com/api-reference/scrapers/synchronous-requests
# So the first request waits longer than that minute, and a 202 is followed until the page
# is ready or FETCH_TIMEOUT seconds have passed since the call started.
FETCH_FIRST_REPLY = 70
FETCH_TIMEOUT = 120
# One follow-up request. It never gets more than the time that is left.
FETCH_POLL_REPLY = 30
# Between follow-up requests the reply's own Retry-After is used (seen live on 2026-11-30:
# 10 from the 202 of /scrape, 1 or 5 from /progress, 30 from /snapshot). FETCH_POLL when it names none, FETCH_POLL_MAX at most.
FETCH_POLL = 2
FETCH_POLL_MAX = 10
# A 502 from the first request is a server error at Bright Data's end. The request is
# sent once more, as Bright Data's own MCP server does, when the limit leaves time for it.
FETCH_RETRY_STATUS = 502
# Bright Data's docs spell it "canceled"; its JS SDK checks "cancelled".
_FETCH_ENDED = ("failed", "canceled", "cancelled")
# A snapshot id goes into the address of the follow-up requests, so only plain ids are used.
_SNAPSHOT_ID = re.compile(r"[A-Za-z0-9_-]+")

_ZONE_NOT_FOUND = re.compile(r'zone ".*" not found')
# How much of Bright Data's own text an error message carries. The longest reply seen
# (a request validation error) is about 250 characters.
_SAID_LIMIT = 600


def search_start(value: Any) -> int:
    """The start of a page of results as a whole number, or a ValueError in one sentence.

    A whole number in text, such as "10", is taken as the number, as the input schema
    takes it. True is refused: the schema would send it as start=1.
    """
    number = None
    if not isinstance(value, bool):
        try:
            number = _WHOLE_NUMBER.validate_python(value)
        except ValidationError:
            pass
    if number is None or not 0 <= number <= SEARCH_START_MAX:
        try:
            shown = json.dumps(value, ensure_ascii=False)
        except (TypeError, ValueError):
            shown = repr(value)
        if len(shown) > 50:
            shown = shown[:50] + "..."
        raise ValueError(
            f"start must be a whole number from 0 to {SEARCH_START_MAX}, the next_start "
            f"value of the previous reply, not {shown}."
        )
    return number


def warn_results_count(stacklevel: int = 2) -> None:
    """Tell the developer that results_count no longer does anything."""
    warnings.warn(
        "results_count no longer does anything and will be removed in "
        "langchain-brightdata 0.4.0. Google and Bing stopped letting a request choose "
        "the number of results; each search returns about 10. Remove the setting.",
        LangChainDeprecationWarning,
        stacklevel=stacklevel,
    )


def _error_code(response: requests.Response) -> str:
    """Bright Data's short error code. Both header spellings are in use."""
    headers = response.headers
    return headers.get("x-brd-error-code") or headers.get("x-brd-err-code") or ""


def _real_status(response: requests.Response) -> int:
    """The status of the search itself.

    Once a request passes the key and request checks, Bright Data answers HTTP 200 and
    puts the real status in the x-brd-status-code header (seen live on 2026-11-29 for 400,
    403 and 502). An outer status that is itself an error always stands.
    """
    inner = response.headers.get("x-brd-status-code", "").strip()
    if response.status_code < 400 and re.fullmatch(r"[1-5][0-9]{2}", inner):
        return int(inner)
    return response.status_code


def _error_reason(response: requests.Response) -> str:
    """The text Bright Data sent about a failed request, unchanged, or "" when it sent none.

    x-brd-error is the short sentence and x-brd-err-msg the long one, which usually repeats
    the short one and adds the fix. A bad key or a bad request has neither header: the
    reason is the body.
    """
    headers = response.headers
    short = (headers.get("x-brd-error") or "").strip()
    long = (headers.get("x-brd-err-msg") or "").strip()
    if short and long and short not in long and long not in short:
        said = f"{short} | {long}"
    else:
        said = max(short, long, key=len)
    if not said and (_real_status(response) >= 400 or _error_code(response)):
        said = response.text.strip()
    if len(said) > _SAID_LIMIT:
        said = said[:_SAID_LIMIT] + "..."
    return said


def _zone_missing(response: requests.Response) -> bool:
    """Bright Data reports a missing zone as HTTP 400 text or as a header on an empty 200."""
    if _error_code(response) == "client_10002":
        return True
    return response.status_code >= 400 and bool(_ZONE_NOT_FOUND.search(response.text))


def _reply(response: requests.Response) -> str:
    """A failed reply as an error message shows it: real status, Bright Data's text, code."""
    reason = _error_reason(response)
    code = _error_code(response)
    said = f"HTTP {_real_status(response)}"
    if reason:
        said += f": {reason}"
    elif not code:
        said += " with an empty reply"
    if code:
        said += f" [{code}]"
    return said


def _search_failed(response: requests.Response) -> bool:
    """A failed search is often HTTP 200 with an empty body and the reason in a header."""
    if _real_status(response) >= 400 or not response.text.strip():
        return True
    return bool(_error_code(response) or _error_reason(response))


def _is_rate_limit(response: requests.Response) -> bool:
    code = _error_code(response)
    if code in _QUERY_BLOCKED_CODES:
        return False
    return _real_status(response) == 429 or code in _RATE_LIMIT_CODES


def _blocked_for(response: requests.Response) -> int:
    """Seconds Bright Data says to wait before this query is tried again, 0 when it
    names none."""
    found = _BLOCKED_FOR.search(response.text or "")
    return int(found.group(1)) if found else 0


def _search_can_retry(response: requests.Response) -> bool:
    """False when the same request would get the same answer: a 4xx status or a rate limit.

    The one exception is the 15-second block on a query that just failed: it is sent
    with status 429, and waiting does fix it.
    """
    code = _error_code(response)
    if code in _QUERY_BLOCKED_CODES:
        return True
    if _is_rate_limit(response):
        return False
    return not (400 <= _real_status(response) < 500 or code.startswith("client_"))


def _final_for_a_new_zone(response: requests.Response) -> bool:
    """True when a reply from a zone that was just created is an answer, not start-up noise.

    A zone that is starting up answers with odd replies for a couple of minutes, so the
    wait only ends early on an outer error status or on a reply that carries an error code.
    """
    if _search_can_retry(response):
        return False
    return response.status_code >= 400 or bool(_error_code(response))


def _search_error(
    response: requests.Response,
    engine: str,
    query: str,
    tries: int,
    first: Optional[requests.Response] = None,
) -> str:
    """What failed, the reply Bright Data sent, and a next step.

    The reason is always the text of the reply, unchanged. This function never names a
    cause itself, so it cannot contradict the API.
    """
    if len(query) > 100:
        query = query[:100] + "..."
    if _is_rate_limit(response):
        next_step = "Send fewer searches per minute, then try again."
    elif not _search_can_retry(response):
        next_step = (
            "A retry would send the same request. Check the API key, the zone and the "
            "search settings against Bright Data's reply."
        )
    else:
        wait = max(_blocked_for(response), SEARCH_RETRY_WAIT)
        next_step = f"You can search again after {wait} seconds, or reword the query."
    attempts = f"after {tries} tries" if tries > 1 else "and was not retried"
    said = _reply(response)
    if first is not None and _error_code(response) in _QUERY_BLOCKED_CODES:
        # The second try met the block that the first failure set. The first reply is
        # the reason the search failed, so it is shown too.
        said = f"{_reply(first)}; and to the second try: {said}"
    return (
        f'{engine.capitalize()} search for "{query}" failed {attempts} '
        f"(Bright Data replied: {said}). {next_step}"
    )


class BrightDataAPIWrapper(BaseModel):
    """Base wrapper for Bright Data API."""
    bright_data_api_key: SecretStr

    model_config = ConfigDict(
        extra="forbid",
    )

    @model_validator(mode="before")
    @classmethod
    def validate_environment(cls, values: Dict) -> Dict:
        """Validate that api key exists in environment."""
        bright_data_api_key = get_from_dict_or_env(
            values, "bright_data_api_key", "BRIGHT_DATA_API_KEY"
        )
        values["bright_data_api_key"] = bright_data_api_key
        return values

    def _get_headers(self) -> Dict[str, str]:
        """Get headers for API requests.

        The key is stripped here, and only here: a key read from a file often ends in a
        line break. A key that still holds a space, a control character or a letter
        outside ASCII is refused before any request, with a message that never repeats
        it. Some versions of requests put the whole header, key and all, in the text of
        the error they raise for such a value.
        """
        key = self.bright_data_api_key.get_secret_value().strip()
        if not key:
            raise ValueError(
                "The Bright Data API key is empty. Set BRIGHT_DATA_API_KEY or pass "
                "bright_data_api_key. Nothing was sent."
            )
        if not _KEY.fullmatch(key):
            raise ValueError(
                "The Bright Data API key holds a character that cannot be sent: a space or "
                "line break inside it, a curly quote, or another character outside plain "
                "ASCII. Set the key again, exactly as Bright Data shows it. Nothing was sent."
            )
        return {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }

    def _hide_key(self, text: str) -> str:
        """`text` with every form of the API key in it replaced by [API key].

        For messages built from errors that this package did not write.
        """
        key = self.bright_data_api_key.get_secret_value()
        forms = {key, key.strip(), re.sub(r"[^!-~]", "", key)}
        for form in sorted(forms, key=len, reverse=True):
            if len(form) >= _KEY_SHORTEST_HIDDEN:
                text = text.replace(form, "[API key]")
        return text

    def _tool_error(self, message: str, error: BaseException) -> ToolException:
        """The ToolException a tool raises for `error`, with the key taken out of `message`.

        The original error stays attached as the cause, for debugging, unless the key is
        anywhere in its chain: then it is left out. A context that a traceback never prints
        (the error was raised "from None" or from a cause) is cut off first: code can still
        reach it, and it is often the requests error that holds the request, key and all.

        The ToolException itself has no context. Raise it after the except block ends:
        inside it, Python sets the context to the error being handled.
        """
        tool_error = ToolException(self._hide_key(message))
        for link in _chain(error):
            if link.__suppress_context__:
                link.__context__ = None
        if not any(self._hide_key(text) != text for text in _texts(_chain(error))):
            tool_error.__cause__ = error
        tool_error.__suppress_context__ = True
        tool_error.__context__ = None
        return tool_error


def _chain(error: BaseException) -> List[BaseException]:
    """`error` and every error behind it: causes and contexts, all the way down."""
    found: List[BaseException] = []
    seen = set()
    todo: List[Optional[BaseException]] = [error]
    while todo:
        link = todo.pop()
        if link is None or id(link) in seen:
            continue
        seen.add(id(link))
        found.append(link)
        todo += [link.__cause__, link.__context__]
    return found


def _texts(errors: List[BaseException]) -> List[str]:
    """What a log or a debugger shows of each error: its text, its traceback, and the
    headers of the request it carries (a requests or aiohttp error keeps the request)."""
    texts = []
    for error in errors:
        texts += [repr(error), str(error)]
        printed = traceback.format_exception(type(error), error, error.__traceback__, chain=False)
        texts.append("".join(printed))
        response = getattr(error, "response", None)
        for request in (
            getattr(error, "request", None),
            getattr(response, "request", None),
            getattr(error, "request_info", None),
        ):
            headers = getattr(request, "headers", None)
            if headers is not None:
                texts.append(repr(headers))
    return texts


class BrightDataWebFetchAPIWrapper(BrightDataAPIWrapper):
    """Wrapper for the Bright Data Fetch API. Reads one page; needs no zone."""

    def fetch_page(
        self, url: str, format: str = "markdown", timeout: float = FETCH_TIMEOUT
    ) -> str:
        """Return the page at `url` as markdown, plain text or HTML.

        Waits up to `timeout` seconds in all. Raises ValueError with what went wrong
        when the page cannot be read.
        """
        if format not in FETCH_FIELDS:
            raise ValueError(f'format must be one of {", ".join(FETCH_FIELDS)}, not "{format}"')
        if not 0 < timeout < float("inf"):
            raise ValueError(f"timeout must be a number of seconds above 0, not {timeout}")
        deadline = time.monotonic() + timeout
        first_reply = min(FETCH_FIRST_REPLY, timeout)
        try:
            response = self._scrape(url, first_reply)
        except requests.exceptions.RequestException as error:
            raise ValueError(_fetch_broke(url, error, first_reply)) from None
        if response.status_code == FETCH_RETRY_STATUS:
            response = self._scrape_again(url, response, deadline)
        if response.status_code == 202:
            response = self._follow_snapshot(url, response, deadline, timeout)
        # Every failure below carries what Bright Data replied, as sent. Nothing is added
        # about the cause: the reply is the only thing known about it.
        if response.status_code >= 400:
            raise ValueError(f"Could not read {url} (Bright Data replied: {_fetch_said(response)}).")

        try:
            records = response.json()
        except ValueError:
            records = None
        record = records[0] if isinstance(records, list) and records else None
        if not isinstance(record, dict):
            raise ValueError(
                f"Could not read {url}: the reply holds no page "
                f"(Bright Data replied: {_fetch_said(response)})."
            )
        # A page error is shown whole: Bright Data's reason often ends after the URL.
        error, code = record.get("error"), record.get("error_code")
        if error or code:
            said = " ".join([_as_sent(error)] * bool(error) + [f"({_as_sent(code)})"] * bool(code))
            raise ValueError(f"Could not read {url}: {said}")

        # A page can lack one format (for example markdown); fall back to the readable ones.
        tried = [format] + [other for other in ("markdown", "text") if other != format]
        for name in tried:
            content = record.get(FETCH_FIELDS[name])
            if isinstance(content, str) and content.strip():
                return content
        raise ValueError(
            f"Could not read {url}: the reply holds no {', '.join(tried[:-1])} or {tried[-1]} "
            f"(Bright Data replied: {_fetch_said(response)})."
        )


    def _scrape(self, url: str, timeout: float) -> requests.Response:
        return requests.post(
            f"{BRIGHTDATA_API_URL}/datasets/v3/scrape",
            params={"dataset_id": FETCH_DATASET_ID, "format": "json", "include_errors": "true"},
            json=[{"url": url}],
            headers=self._get_headers(),
            timeout=timeout,
        )

    def _scrape_again(
        self, url: str, failed: requests.Response, deadline: float
    ) -> requests.Response:
        """Send the request once more after a 502, and return the reply to report.

        That is the second reply. When the limit leaves no time for a second request, or
        it gets no reply, it is the first one: the last thing Bright Data said.
        """
        wait = _fetch_wait(failed)
        reply_in = min(FETCH_FIRST_REPLY, deadline - time.monotonic() - wait)
        if reply_in <= 0:
            return failed
        time.sleep(wait)
        try:
            return self._scrape(url, reply_in)
        except requests.exceptions.RequestException:
            return failed

    def _follow_snapshot(
        self, url: str, still_running: requests.Response, deadline: float, timeout: float
    ) -> requests.Response:
        """Follow a 202 from the Fetch API and return the reply that ends the wait.

        That is the ready snapshot, or an error reply; fetch_page reads both the same way
        as a first reply. Raises ValueError when Bright Data ends the request, or when
        `deadline` passes: the message then carries the last reply Bright Data sent.

        No request is sent, and no wait is started, once `deadline` has passed. A request
        that is already on its way gets the time that is left; `requests` applies that to
        each read, so such a request can end a moment after the deadline.
        """
        try:
            snapshot = still_running.json().get("snapshot_id")
        except (ValueError, AttributeError):
            snapshot = None
        if not isinstance(snapshot, str) or not _SNAPSHOT_ID.fullmatch(snapshot):
            raise ValueError(
                f"Could not read {url}: the reply holds no snapshot id to ask again with "
                f"(Bright Data replied: {_fetch_said(still_running)})."
            )
        last = still_running

        def left() -> float:
            """Seconds for the next request. Raises when the limit has passed."""
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise ValueError(
                    f"Could not read {url} within {_seconds(timeout)} seconds "
                    f"(Bright Data replied: {_fetch_said(last)})."
                )
            return min(FETCH_POLL_REPLY, seconds)

        while True:
            wait = _fetch_wait(last)
            if deadline - time.monotonic() <= wait:
                # Raises: there is no time for the wait and a request after it.
                deadline = time.monotonic()
                left()
            time.sleep(wait)
            try:
                reply_in = left()
                progress = requests.get(
                    f"{BRIGHTDATA_API_URL}/datasets/v3/progress/{snapshot}",
                    headers=self._get_headers(),
                    timeout=reply_in,
                )
                if progress.status_code >= 400:
                    return progress
                last = progress
                status = _fetch_status(progress)
                if status in _FETCH_ENDED:
                    raise ValueError(
                        f"Could not read {url}: Bright Data ended the request "
                        f"(Bright Data replied: {_fetch_said(progress)})."
                    )
                if status != "ready":
                    continue
                reply_in = left()
                page = requests.get(
                    f"{BRIGHTDATA_API_URL}/datasets/v3/snapshot/{snapshot}",
                    params={"format": "json"},
                    headers=self._get_headers(),
                    timeout=reply_in,
                )
                if page.status_code != 202:
                    return page
                last = page
            except requests.exceptions.RequestException:
                # This one request got no reply, or the connection broke. The page may
                # still arrive, so the wait goes on until the limit.
                continue


def _as_sent(value: Any) -> str:
    """A value from a JSON reply, written as JSON when it is not text."""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _cut(said: str) -> str:
    return said[:_SAID_LIMIT] + "..." if len(said) > _SAID_LIMIT else said


def _fetch_said(response: requests.Response) -> str:
    """What Bright Data replied, as it was sent: the status and the body."""
    said = _cut((response.text or "").strip())
    if not said:
        return f"HTTP {response.status_code} with an empty reply"
    return f"HTTP {response.status_code}: {said}"


def _seconds(seconds: float) -> str:
    """120.0 -> "120", 2.5 -> "2.5", and never 1.2e+06."""
    return f"{seconds:.10g}"


def _fetch_status(response: requests.Response) -> str:
    try:
        status = response.json().get("status")
    except (ValueError, AttributeError):
        return ""
    return status.strip().lower() if isinstance(status, str) else ""


def _fetch_wait(response: requests.Response) -> float:
    """Seconds to wait before asking again: the reply's Retry-After, within our limits."""
    try:
        wait = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return FETCH_POLL
    if not 0 < wait < float("inf"):
        return FETCH_POLL
    return min(wait, FETCH_POLL_MAX)


def _urllib3_reason(error: requests.exceptions.RequestException) -> Any:
    """The urllib3 error behind a requests error: the reason of its MaxRetryError, and for
    a proxy, the error behind the proxy's."""
    reason = error.args[0] if error.args else None
    if isinstance(reason, MaxRetryError):
        reason = reason.reason
    if isinstance(reason, UrllibProxyError):
        reason = getattr(reason, "original_error", None)
    return reason


def _no_connection(error: requests.exceptions.RequestException) -> bool:
    """True when no connection was made, so the request never left this machine.

    requests documents a ConnectTimeout as safe to retry: it ends the attempt to connect.
    urllib3 raises NameResolutionError, NewConnectionError and ConnectTimeoutError (the
    first two are kinds of the third) only while it opens the connection, in the _new_conn
    of HTTPConnection and of its SOCKS twin, and requests passes them on inside a
    MaxRetryError: in a ConnectionError, or in a ProxyError when the connection not made
    was the one to a proxy. urllib3's own Retry._is_connection_error makes the same test
    for "the server did not receive the request" (urllib3 2.8.0).
    """
    if isinstance(error, requests.exceptions.ConnectTimeout):
        return True
    return isinstance(_urllib3_reason(error), ConnectTimeoutError)


def _certificate_refused(error: requests.exceptions.RequestException) -> bool:
    """True when a certificate could not be verified, so the request was not sent.

    ssl raises SSLCertVerificationError in the TLS handshake, which urllib3 runs while it
    opens the connection, before any byte of the request is sent, and urllib3 wraps it in
    its SSLError. Only a TLS 1.2 renegotiation could check a certificate again later, and
    the server just verified would have to fail that check. Any other TLS error can also
    come while the request is sent or its reply read: urllib3 raises the same SSLError.
    """
    reason = _urllib3_reason(error)
    if isinstance(reason, UrllibSSLError) and reason.args:
        reason = reason.args[0]
    return isinstance(reason, ssl.SSLCertVerificationError)


def _not_sent(error: requests.exceptions.RequestException) -> bool:
    """True when the request never left this machine, so nothing was billed."""
    return _no_connection(error) or _certificate_refused(error)


def _what_to_check(error: requests.exceptions.RequestException) -> str:
    """What to check before a request that was not sent is tried again."""
    if _certificate_refused(error):
        return "check the certificates this machine trusts"
    return "check the network connection"


def _network_failure(
    error: requests.exceptions.RequestException,
    to: Optional[str] = "Bright Data",
    seconds: Optional[float] = None,
) -> str:
    """What happened to a request that got no reply, in words that hold for its kind of
    error: "no connection to Bright Data could be made" when none was made, "a certificate
    could not be verified" when one was refused, or "the connection to Bright Data was
    closed before the reply arrived" for urllib3's "Connection aborted.", which comes only
    after a connection was made. `to` is where the request went (None leaves it out), and
    `seconds` is its time limit.

    Python's own text of the error is never used. It is written for programmers, as in
    "('Connection aborted.', ConnectionResetError(10054, ...))", and it can repeat the
    address of the request.
    """
    there = f" to {to}" if to else ""
    within = f"in {_seconds(seconds)} seconds" if seconds is not None else "in time"
    if _certificate_refused(error):
        return "a certificate could not be verified"
    if _no_connection(error):
        if isinstance(error, requests.exceptions.ProxyError):
            between = f" between this machine and {to}" if to else ""
            return f"no connection to the proxy{between} could be made"
        if isinstance(error, requests.exceptions.ConnectTimeout):
            return f"no connection{there} could be made {within}"
        return f"no connection{there} could be made"
    # The order matters: ProxyError and SSLError are ConnectionErrors.
    if isinstance(error, requests.exceptions.ProxyError):
        return f"the proxy between this machine and {to} failed" if to else "the proxy failed"
    if isinstance(error, requests.exceptions.SSLError):
        return f"the secure connection{there} failed"
    if isinstance(error, requests.exceptions.Timeout):
        return f"{to} sent no reply {within}" if to else f"no reply came {within}"
    if isinstance(error, requests.exceptions.ChunkedEncodingError):
        return f"the connection{there} was closed while the reply was arriving"
    if isinstance(error, requests.exceptions.ContentDecodingError):
        source = f" from {to}" if to else ""
        return f"the reply{source} arrived but could not be decoded"
    if isinstance(error, requests.exceptions.ConnectionError):
        # urllib3's "Connection aborted.": a reset or a close after the connection was made.
        if error.args and isinstance(error.args[0], ProtocolError):
            return f"the connection{there} was closed before the reply arrived"
        return f"the connection{there} failed"
    return f"the request{there} failed"


def _fetch_broke(url: str, error: requests.exceptions.RequestException, seconds: float) -> str:
    """The message for the request that starts a read when it got no reply. The job id of
    the read is not known then: the Fetch API sends it in that reply."""
    failed = f"Could not read {url}"
    name = type(error).__name__
    if _not_sent(error):
        return (
            f"{failed}: {_network_failure(error, seconds=seconds)}. Nothing was sent, so "
            f"nothing was billed: {_what_to_check(error)}, then read the page again. [{name}]"
        )
    if isinstance(error, requests.exceptions.Timeout):
        return f"{failed}: Bright Data sent no reply in {_seconds(seconds)} seconds."
    if isinstance(error, requests.exceptions.InvalidHeader):
        # Raised while the request is built: nothing left this machine.
        return (
            f"{failed}: a header of the request cannot be sent, so nothing was sent. Check "
            "the Bright Data API key."
        )
    # The connection was made, or may have been: Bright Data may have read the page.
    return (
        f"{failed}: {_network_failure(error)}. Bright Data may already have read the page "
        "and billed for it, and its job id is not known: reading the page again starts a new "
        f"paid read. [{name}]"
    )


def _search_broke(
    error: requests.exceptions.RequestException,
    engine: str,
    query: str,
    tries: int,
    first: Optional[requests.Response] = None,
) -> str:
    """What failed, what happened, whether the search was sent again, and what searching
    again costs: the message for a search whose request got no reply. `first` is the
    failed reply of the first try when the request that got none was the second."""
    if len(query) > 100:
        query = query[:100] + "..."
    search = f'{engine.capitalize()} search for "{query}" failed'
    if isinstance(error, requests.exceptions.InvalidHeader):
        # Raised while the request is built: nothing left this machine.
        return (
            f"{search}: a header of the request cannot be sent, so nothing was sent. Check "
            "the Bright Data API key."
        )
    attempts = f"after {tries} tries" if tries > 1 else "and was not retried"
    what = _network_failure(error, seconds=SEARCH_TIMEOUT)
    if first is not None:
        # The first reply says nothing about billing, so the words on billing are the
        # second try's.
        attempts += f" (Bright Data replied to the first: {_reply(first)})"
        what = f"on the second, {what}"
    if not _not_sent(error):
        cost = (
            "Bright Data may already have run the search and billed for it: searching again "
            "can bill a second time."
        )
    elif tries == 1:
        cost = (
            f"Nothing was sent, so nothing was billed: {_what_to_check(error)}, then search "
            "again."
        )
    else:
        cost = (
            "The last try was not sent, so it was not billed: "
            f"{_what_to_check(error)}, then search again."
        )
    return f"{search} {attempts}: {what}. {cost} [{type(error).__name__}]"


def _zone_request_broke(zone: Optional[str], error: requests.exceptions.RequestException) -> str:
    """The message for a request to create a search zone that got no reply. No search is
    sent after it while it is not known whether the zone exists. The one search sent got
    Bright Data's answer that the zone is missing, so it did not run."""
    what = _network_failure(error, seconds=ZONE_CREATE_TIMEOUT)
    if _not_sent(error):
        made = f"{what}, so the zone was not created"
        next_step = f"{_what_to_check(error)}, then try it again"
    else:
        made = f"{what}. The zone may have been created"
        next_step = "try it again in a minute"
    return (
        f'Bright Data did not find the search zone "{zone}", and the request to create it '
        f"failed: {made}. The search was sent once and Bright Data did not run it: "
        f"{next_step}. [{type(error).__name__}]"
    )


class BrightDataSERPAPIWrapper(BrightDataAPIWrapper):
    """Wrapper for Bright Data SERP API."""

    def get_search_results(
        self,
        query: str,
        zone: Optional[str] = "serp",
        search_engine: Optional[str] = "google",
        country: Optional[str] = "us",
        language: Optional[str] = "en",
        results_count: Optional[int] = None,
        search_type: Optional[str] = None,
        device_type: Optional[str] = None,
        parse_results: Optional[bool] = False,
        start: Optional[int] = None,
    ) -> Dict:
        """Get search results using Bright Data SERP API.
        
        Args:
            query: Search query
            search_engine: Search engine to use (default "google")
            country: Two-letter country code for geo-targeting (e.g., "us", "gb")
            language: Two-letter language code (e.g., "en", "es")
            results_count: Does nothing and will be removed in 0.4.0. Google and Bing
                no longer let a request choose the number of results.
            search_type: Google only. "isch" (images), "shop", "nws" (news) or "jobs"
            device_type: Device type to simulate ("desktop" (Deafult) or "mobile")
            parse_results: Whether to return parsed JSON results
            start: Where the page of results starts: the pagination.next_page_start
                value of the previous reply. Sent as "start" to Google, "first" to Bing

        Returns:
            Dictionary containing the search results
        """
        engine = search_engine.strip().lower() if isinstance(search_engine, str) else ""
        if engine not in SEARCH_ENGINES:
            raise ValueError(
                f'search_engine must be "google" or "bing". Got "{search_engine}".'
            )
        search_engine = engine
        asked = query
        query = urllib.parse.quote(query)
        url = f"https://www.{search_engine}.com/search?q={query}"
        
        params = []
        
        # Each engine has its own names for these two. Bright Data removes a name the
        # engine does not know, and the search then runs from a country of its choosing.
        country_name, language_name = _SEARCH_LOCALE[engine]
        if country:
            if not _COUNTRY.fullmatch(str(country)):
                raise ValueError(
                    'country must be a two-letter country code such as "us" or "de". '
                    f'Got "{country}".'
                )
            params.append(f"{country_name}={country}")

        if language:
            if not _LANGUAGE.fullmatch(str(language)):
                raise ValueError(
                    'language must be a language code such as "en", "de" or "pt-BR". '
                    f'Got "{language}".'
                )
            params.append(f"{language_name}={language}")

        if results_count is not None:
            warn_results_count(stacklevel=3)
        
        if parse_results:
            params.append("brd_json=1")

        if search_type:
            if engine != "google":
                raise ValueError(
                    f'search_type "{search_type}" works only with Google: Bing has no '
                    "setting for images, shopping, news or jobs. Leave search_type "
                    'empty, or set search_engine to "google".'
                )
            if search_type not in _GOOGLE_SEARCH_TYPES:
                raise ValueError(
                    'search_type must be "isch" (images), "shop" (shopping), "nws" (news) '
                    f'or "jobs", or empty for a web search. Got "{search_type}".'
                )
            params.append(_GOOGLE_SEARCH_TYPES[search_type])
        if device_type and device_type != "desktop":
            if device_type not in _DEVICES:
                raise ValueError(
                    'device_type must be "mobile", "ios" or "android", or empty for a '
                    f'desktop. Got "{device_type}".'
                )
            params.append(f"brd_mobile={_DEVICES[device_type]}")

        if start is not None:
            # Each engine counts pages its own way, so the value is never worked out
            # here: it is the next_page_start the engine gave in its last reply.
            params.append(f"{_SEARCH_START[engine]}={search_start(start)}")

        if params:
            url += "&" + "&".join(params)
        
        request_params = {
            "zone": zone,
            "url": url,
            "format": "raw",
        }
        # Bing takes the country from where the request comes from, more than from "cc".
        # Measured 2026-12-01: with "cc" alone 2 of 20 searches came from the asked
        # country, with the API's own "country" field 24 of 30. Google follows "gl".
        if engine == "bing" and country:
            request_params["country"] = country

        request_params = {k: v for k, v in request_params.items() if v is not None}

        response = self._send_search(request_params, search_engine, asked)
        if _zone_missing(response):
            # A new account has no SERP API zone. Create it, then search until it answers:
            # a zone made through the API can report "not found" for a couple of minutes.
            self._create_serp_zone(zone)
            deadline = time.monotonic() + ZONE_READY_TIMEOUT
            # The loop always ends: it stops at the first real reply, at a failure that
            # waiting cannot fix (bad key, rate limit), or at the deadline.
            sent = 1
            while True:
                response = self._send_search(request_params, search_engine, asked, sent + 1)
                sent += 1
                missing = _zone_missing(response)
                # A zone that is still warming up can also answer 200 with an empty body,
                # or with the 15-second block on the query that just failed.
                if not missing and not _search_failed(response):
                    return response.text
                if not missing and _final_for_a_new_zone(response):
                    raise ValueError(_search_error(response, search_engine, asked, sent))
                if time.monotonic() >= deadline:
                    raise ValueError(
                        f'The search zone "{zone}" did not return results within '
                        f"{ZONE_READY_TIMEOUT} seconds of the request to create it "
                        f"(Bright Data replied: {_reply(response)}). "
                        "Try the search again in a minute."
                    )
                time.sleep(ZONE_READY_POLL)

        tries = 1
        # A block longer than the wait would only reject the second try as well.
        if (
            _search_failed(response)
            and _search_can_retry(response)
            and _blocked_for(response) <= SEARCH_RETRY_WAIT
        ):
            time.sleep(SEARCH_RETRY_WAIT)
            tries = 2
            first = response
            # A second try that gets no reply raises: its message names the first reply too.
            response = self._send_search(request_params, search_engine, asked, tries, first)
            if _search_failed(response):
                raise ValueError(_search_error(response, search_engine, asked, tries, first))
        if _search_failed(response):
            raise ValueError(_search_error(response, search_engine, asked, tries))

        return response.text

    def _send_search(
        self,
        request_params: Dict[str, Any],
        engine: str,
        query: str,
        tries: int = 1,
        first: Optional[requests.Response] = None,
    ) -> requests.Response:
        """Send the search once. `tries` counts the searches sent for this call, this one
        included, and `first` is the failed reply of the first try when this is the second:
        a message about a request that got no reply says both."""
        try:
            return requests.post(
                f"{BRIGHTDATA_API_URL}/request",
                json=request_params,
                headers=self._get_headers(),
                timeout=SEARCH_TIMEOUT,
            )
        except requests.exceptions.Timeout as error:
            # A ConnectTimeout is a Timeout too: no connection was made, so nothing was sent.
            if first is not None or _no_connection(error):
                raise ValueError(_search_broke(error, engine, query, tries, first)) from None
            raise ValueError(
                f"The search got no reply from Bright Data in {SEARCH_TIMEOUT} seconds. "
                "Try the search again."
            ) from None
        except requests.exceptions.RequestException as error:
            raise ValueError(_search_broke(error, engine, query, tries, first)) from None

    def _create_serp_zone(self, zone: Optional[str]) -> None:
        """Create a SERP API zone in the account. The caller waits until it answers."""
        try:
            response = requests.post(
                f"{BRIGHTDATA_API_URL}/zone",
                json={
                    "zone": {"name": zone, "type": "unblocker"},
                    "plan": {"type": "unblocker", "serp": True},
                },
                headers=self._get_headers(),
                timeout=ZONE_CREATE_TIMEOUT,
            )
        except requests.exceptions.Timeout as error:
            if not _no_connection(error):
                # Bright Data goes on creating the zone after the client gives up.
                return
            # A ConnectTimeout: the request never left, so no zone is being created.
            raise ValueError(_zone_request_broke(zone, error)) from None
        except requests.exceptions.RequestException as error:
            raise ValueError(_zone_request_broke(zone, error)) from None
        if response.status_code not in (200, 201):
            reply = response.text.strip()
            if len(reply) > _SAID_LIMIT:
                reply = reply[:_SAID_LIMIT] + "..."
            said = f"HTTP {response.status_code}" + (
                f": {reply}" if reply else " with an empty reply"
            )
            raise ValueError(
                f'Bright Data did not find the search zone "{zone}", and creating it failed '
                f"(Bright Data replied: {said}). Check the zone at "
                f'https://brightdata.com/cp/zones: if it is missing, create a SERP API zone '
                f'named "{zone}" there. Creating zones through the API is limited to keys '
                "with the Admin or Ops role."
            )


class BrightDataWebScraperAPIWrapper(BrightDataAPIWrapper):
    """Wrapper for Bright Data Dataset API.
    
    This wrapper can be used to access Bright Data's structured datasets,
    including product data, social media profiles, and more.
    """

    def get_dataset_data(
        self,
        dataset_id: str,
        url: Optional[str] = None,
        zipcode: Optional[str] = None,
        additional_params: Optional[Dict[str, Any]] = None,
        max_poll_attempts: int = 60,
        poll_interval: int = 1,
    ) -> Dict:
        """Get structured data from a Bright Data Dataset.

        Args:
            dataset_id: The ID of the Bright Data Dataset to query
            url: URL to extract data from (required for most datasets)
            zipcode: Optional zipcode for location-specific data
            additional_params: Any additional parameters to include in the request
            max_poll_attempts: Maximum number of polling attempts (default: 60)
            poll_interval: Seconds to wait between polls (default: 10)

        Returns:
            Dictionary containing the extracted structured data
        """
        request_data = {}

        if url:
            request_data["url"] = url

        if zipcode:
            request_data["zipcode"] = zipcode

        if additional_params:
            filtered_params = {k: v for k, v in additional_params.items() if v is not None and v != ""}
            request_data.update(filtered_params)

        response = requests.post(
            f"{BRIGHTDATA_API_URL}/datasets/v3/scrape",
            params={"dataset_id": dataset_id, "include_errors": "true"},
            json=[request_data],
            headers=self._get_headers(),
            timeout=SCRAPER_TIMEOUT,
        )

        if response.status_code == 200:
            return response.text

        if response.status_code == 202:
            response_data = response.json()
            snapshot_id = response_data.get("snapshot_id")

            if not snapshot_id:
                raise ValueError(f"No snapshot_id in 202 response: {response.text}")

            for attempt in range(max_poll_attempts):
                time.sleep(poll_interval)

                snapshot_response = requests.get(
                    f"{BRIGHTDATA_API_URL}/datasets/v3/snapshot/{snapshot_id}",
                    params={"format": "json"},
                    headers=self._get_headers(),
                    timeout=SCRAPER_TIMEOUT,
                )

                if snapshot_response.status_code == 200:
                    return snapshot_response.text

                if snapshot_response.status_code == 202:
                    status_data = snapshot_response.json()
                    status = status_data.get("status", "")
                    if status in ["running", "building", "starting"]:
                        continue
                    continue

                raise ValueError(
                    f"Unexpected status {snapshot_response.status_code} while polling: {snapshot_response.text}"
                )

            raise ValueError(f"Timeout after {max_poll_attempts * poll_interval} seconds waiting for data")

        error_message = f"Error {response.status_code}: {response.text}"
        raise ValueError(error_message)
    
    async def get_dataset_data_async(
        self,
        dataset_id: str,
        url: Optional[str] = None,
        zipcode: Optional[str] = None,
        additional_params: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        """Get structured data from a Bright Data Dataset asynchronously.

        Args:
            dataset_id: The ID of the Bright Data Dataset to query
            url: URL to extract data from (required for most datasets)
            zipcode: Optional zipcode for location-specific data
            additional_params: Any additional parameters to include in the request

        Returns:
            Dictionary containing the extracted structured data
        """
        request_data = {}

        if url:
            request_data["url"] = url

        if zipcode:
            request_data["zipcode"] = zipcode

        if additional_params:
            filtered_params = {k: v for k, v in additional_params.items() if v is not None and v != ""}
            request_data.update(filtered_params)

        async with aiohttp.ClientSession() as session:
            async with session.post(
                f"{BRIGHTDATA_API_URL}/datasets/v3/trigger",
                params={"dataset_id": dataset_id, "include_errors": "true"},
                json=[request_data],
                headers=self._get_headers(),
                timeout=aiohttp.ClientTimeout(total=SCRAPER_TIMEOUT),
            ) as response:
                return response
