"""Tool that runs one of Bright Data's ready-made scrapers and returns its records."""

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Type

import requests
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, PrivateAttr

from ._utilities import (
    BRIGHTDATA_API_URL,
    BrightDataAPIWrapper,
    _certificate_refused,
    _fetch_said,
    _network_failure,
    _not_sent,
)
from .brightdata_search_scrapers import _loaded_fields, _loaded_inputs

SCRAPE_URL = f"{BRIGHTDATA_API_URL}/datasets/v3/scrape"
SNAPSHOT_URL = f"{BRIGHTDATA_API_URL}/datasets/v3/snapshot/{{job_id}}"
PROGRESS_URL = f"{BRIGHTDATA_API_URL}/datasets/v3/progress/{{job_id}}"
# Seconds. The request that starts a run is sent once and never again: a second one would
# be billed again. Bright Data holds it for up to a minute before it answers 202 with the
# job id (seen on 2026-12-02: a 202 after 26 s, a 200 after 51 s; on 2026-11-30 a 202
# after 61 s). The wait is longer than that minute, so the id of a paid job is not lost.
RUN_TIMEOUT = 90
# Seconds. Asking for the records of a job is free and can be repeated.
PICKUP_TIMEOUT = 60
# Seconds the agent is told to wait before it asks for a running job again, when the tool
# does not wait itself (wait_seconds=0). It is the Retry-After that Bright Data sends with
# its 202.
ASK_AGAIN_AFTER = 30
# Seconds between two looks at a job the tool waits for. Looking is free.
POLL_EVERY = 5
# Seconds. No request of the wait is given less than this, even at the end of the wait.
_SHORTEST_POLL_TIMEOUT = 10
# What the progress of a job says while there is nothing to download yet. Any other
# answer is settled by asking for the records.
_NOT_READY = ("starting", "running", "building")
SEARCH_TOOL = "brightdata_search_scrapers"
COLLECT = "collect_by_url"
DISCOVER = "discover_by_"
# Both go into the address of a request, so only plain ones are used.
_DATASET_ID = re.compile(r"[A-Za-z0-9_]+")
_METHOD = re.compile(r"collect_by_url|discover_by_[A-Za-z0-9_]+")
_JOB_ID = re.compile(r"[A-Za-z0-9_-]{1,100}")
# Bright Data's docs spell it "canceled"; its JS SDK checks "cancelled".
_ENDED = ("failed", "canceled", "cancelled")
# What Bright Data says to a discover method the scraper does not have (seen 2026-12-02):
# "Incorrect discovery collector id Available types: best_sellers_url, category_url".
_AVAILABLE_TYPES = re.compile(r"Available types:\s*(.+)")
# Bright Data's docs give 409 "Snapshot is not ready for download" for the records of a
# job. It is taken as a job that is still running.
_NOT_READY_STATUS = 409
# A pickup that gets one of these can ask again: Bright Data was busy or had a fault, and
# that says nothing about the job.
_ASK_AGAIN_STATUSES = (429, 500, 502, 503, 504)
# Words of a 400 to a pickup that is about the job itself: Bright Data's docs give
# "Snapshot is empty" and "Snapshot is expired". Any other 400 is not the job's failure.
_NO_RECORDS = ("empty", "expired", "does not exist", "not found")
# A row with this code is a page Bright Data stopped before it read it ("Crawl aborted on
# job cancel"). Seen in saved real replies of discover runs that returned the records
# asked for, so it is not counted as a failure when records came back.
_STOPPED = "aborted_page"
# What Bright Data adds to each record of a discover run: the input of the run. One call
# takes one input, so it is the same in every record, and it is left out unless fields
# names it. Without this, a picked-up job and a direct answer gave records of two shapes.
_DISCOVERY_INPUT = "discovery_input"
# How many started jobs a tool remembers, so that a pickup can name the scraper and the
# limit the job was started with.
_JOBS_KEPT = 1000
# Half of a UTF-16 pair with no other half. A JSON reply can carry one as an escape, and
# no UTF-8 encoder takes it.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
# How many field names a note lists.
_FIELD_NAMES_LIMIT = 150
_ECHO_LIMIT = 80
_NOT_LOST = "The job is not lost: asking again with the same job_id is free."
_PAID_AGAIN = (
    "The job may have started and may be billed, and its job_id is not known. The request "
    "was not sent again: calling again starts a new paid run."
)
_STARTED = (
    'The job was started: call this tool again with job_id "{job_id}" to ask for its '
    "records, which is free. Repeat limit and fields in that call if you set them."
)


class _AskAgain(ValueError):
    """A free request about a job that failed in a way asking again can fix: no reply in
    time, no connection, or Bright Data busy or at fault (429, 5xx)."""


def _echo(value: Any) -> str:
    """A value the caller sent, as a message repeats it: cut when it is long."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= _ECHO_LIMIT else text[:_ECHO_LIMIT] + "..."


def _records(count: int) -> str:
    return "1 record" if count == 1 else f"{count} records"


def _parse_scraper(scraper: Any) -> Tuple[str, str]:
    """ "<dataset_id>/<method>" -> (dataset id, method). A bare id means collect_by_url."""
    text = scraper.strip() if isinstance(scraper, str) else ""
    dataset_id, _, method = text.partition("/")
    method = method or COLLECT
    if not _DATASET_ID.fullmatch(dataset_id) or not _METHOD.fullmatch(method):
        raise ValueError(
            'scraper must look like "gd_l7q7dkf244hwjntr0/discover_by_keyword": a dataset id, '
            f'a slash and the method. Got "{_echo(scraper)}". Use {SEARCH_TOOL} first and '
            'copy the "scraper" of the option you want. Nothing was run.'
        )
    return dataset_id, method


def _clean_fields(fields: Any, known: Optional[List[str]] = None) -> List[str]:
    """The field names to keep, without repeats. [] when none was asked for.

    `known` is the field names that "returns" of a search shows for the scraper, when a
    search in this process loaded them. None when they are not known.
    """
    if fields is None:
        return []
    if isinstance(fields, str):
        fields = [fields]
    names: List[str] = []
    for name in fields:
        if not isinstance(name, str) or not name.strip() or "|" in name:
            raise ValueError(
                f"fields must be a list of field names. Got {_echo(name)}. Nothing was run."
            )
        name = name.strip()
        top = name.split(".")[0].strip()
        if "." in name and top:
            # Bright Data's docs write nested fields this way, but the tool keeps fields by
            # their top-level name, and no top-level name in the catalogue has a dot. The
            # top-level name is offered only when the scraper is known to return it.
            got = f'fields takes top-level field names only. Got "{_echo(name)}"'
            if known and top in known:
                raise ValueError(
                    f'{got}: ask for "{_echo(top)}" instead, and read the value inside it. '
                    "Nothing was run."
                )
            raise ValueError(
                f'{got}. Take the names for fields from "returns" of this scraper in the '
                f"{SEARCH_TOOL} result. Nothing was run."
            )
        if "." in name:
            raise ValueError(
                f"fields must be a list of field names. Got {_echo(name)}. Nothing was run."
            )
        if name not in names:
            names.append(name)
    return names


def _is_blank(value: Any) -> bool:
    """True for None, blank text, and a list or dict that holds nothing else."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, dict):
        return all(_is_blank(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_is_blank(item) for item in value)
    return False


def _holds_a_value(params: Any) -> bool:
    """True when params is a dict with at least one value that is not blank: not None,
    blank text, or a list or dict that holds only those."""
    return isinstance(params, dict) and not _is_blank(params)


def _unsendable(params: Dict[str, Any]) -> Optional[str]:
    """The name of an input whose value cannot be sent as JSON. None when all of them can."""
    try:
        json.dumps([params], allow_nan=False)
        return None
    except (TypeError, ValueError):
        pass
    for name, value in params.items():
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            return str(name)
    return ""


def _no_value(handle: str, dataset_id: str, method: str) -> str:
    """The refusal of params that hold no value, with the inputs the method takes when the
    catalogue that a search loaded names them."""
    start = "params holds no value."
    inputs = _loaded_inputs(dataset_id, method)
    if inputs is None:
        return (
            f'{start} Give a value for each name in "params" of the {handle} option of '
            f'{SEARCH_TOOL}, or, when "params" is [], for at least one name in its '
            '"optional". Nothing was run.'
        )
    if inputs["params"]:
        return f"{start} {handle} needs: {', '.join(inputs['params'])}. Nothing was run."
    if inputs["optional"]:
        return (
            f"{start} {handle} has no required input. Give a value for at least one of its "
            f"inputs: {', '.join(inputs['optional'])}. Nothing was run."
        )
    return (
        f"{start} The catalogue lists no input for {handle}, so this tool cannot run it. "
        f"Choose another option in {SEARCH_TOOL}. Nothing was run."
    )


def _json(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _rows(response: requests.Response, what: str) -> List[Any]:
    """The rows of a 200 reply: records and row-level errors."""
    body = _json(response)
    if isinstance(body, dict):
        return [body]
    if isinstance(body, list):
        return body
    raise ValueError(
        f"Could not read the records of {what}: the reply is not a JSON list "
        f"(Bright Data replied: {_fetch_said(response)})."
    )


def _refusal(
    response: requests.Response, handle: str, dataset_id: str, method: str, keep: List[str]
) -> str:
    """One sentence for a run that Bright Data refused. The reply itself is always in it."""
    said = _fetch_said(response)
    body = _json(response)
    text = (response.text or "").strip()
    lowered = text.lower()
    if isinstance(body, dict) and body.get("code") == "validation_error":
        errors = [
            (str(error[0]), str(error[1]))
            for error in body.get("errors") or []
            if isinstance(error, (list, tuple)) and len(error) == 2
        ]
        needs = [name for name, reason in errors if reason == "Required field"]
        other = [f"{name}: {reason}" for name, reason in errors if reason != "Required field"]
        parts = []
        if needs:
            parts.append(f"{method} needs: {', '.join(needs)}.")
        if other:
            parts.append(f"{method} refused the params ({'; '.join(other)}).")
        if parts:
            return (
                f"{' '.join(parts)} Nothing was run. {SEARCH_TOOL} lists the params of "
                f"{handle}."
            )
    if response.status_code == 404 and "dataset does not exist" in lowered:
        return (
            f'Bright Data has no scraper with the id "{dataset_id}" (Bright Data replied: '
            f"{said}). Use {SEARCH_TOOL} first and copy the \"scraper\" of an option. "
            "Nothing was run."
        )
    if "discovery collector" in lowered:
        found = _AVAILABLE_TYPES.search(text)
        names = [name.strip() for name in found.group(1).split(",")] if found else []
        has = ", ".join(DISCOVER + name for name in names if name)
        return (
            f'The scraper "{dataset_id}" has no method "{method}" (Bright Data replied: '
            f"{said})."
            + (f" Its discover methods are: {has}." if has else "")
            + f" Use {SEARCH_TOOL} to see its options. Nothing was run."
        )
    if "custom output fields" in lowered:
        refused = f"fields names a field that {handle} does not return (Bright Data replied: {said})."
        known = _loaded_fields(dataset_id, method)
        if not known:
            return (
                f'{refused} Take the names for fields from "returns" of this scraper in the '
                f"{SEARCH_TOOL} result. Nothing was run."
            )
        unknown = [name for name in keep if name not in known]
        if unknown:
            return (
                f"{refused} The fields it returns are: {', '.join(known)}. Not among them: "
                f"{', '.join(unknown)}. Nothing was run."
            )
        # Every name is in "returns", which shows the fields of collect_by_url when the
        # methods of a scraper list different ones. So a name can be refused for this
        # method only. Bright Data's text names the refused field in quotes.
        named = [name for name in keep if f'"{name}"' in text]
        drop = ", ".join(named) if named else "the field Bright Data names"
        return (
            f'{refused} Each name in fields is in "returns" of this scraper, but its methods '
            f"can return different fields, so they may not all apply to {method}. Call again "
            f"without {drop} in fields. Nothing was run."
        )
    if response.status_code >= 500:
        # Whether Bright Data can fail like this after it took the job is not known.
        return f"Could not run {handle} (Bright Data replied: {said}). {_PAID_AGAIN}"
    return f"Could not run {handle} (Bright Data replied: {said})."


def _is_error(row: Dict[str, Any]) -> bool:
    return bool(row.get("error") or row.get("error_code"))


def _error(row: Dict[str, Any], sent: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A row-level failure as the reply lists it: the input, Bright Data's code and text."""
    entry: Dict[str, Any] = {}
    # A reply trimmed to chosen fields has no "input", so the params that were sent stand in.
    given = row.get("input") or row.get("discovery_input") or sent
    if given:
        entry["input"] = given
    if row.get("error_code"):
        entry["code"] = row["error_code"]
    if row.get("error"):
        entry["message"] = row["error"]
    return entry


def _field_names(records: List[Dict[str, Any]]) -> List[str]:
    names: List[str] = []
    seen = set()
    for record in records:
        for name in record:
            if name not in seen:
                seen.add(name)
                names.append(name)
    return names


def _keep_fields(
    records: List[Dict[str, Any]], fields: List[str]
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Keep only `fields` of each record. The note names the fields that no record has."""
    if not fields or not records:
        return records, None
    names = _field_names(records)
    missing = [name for name in fields if name not in names]
    listed = ", ".join(names[:_FIELD_NAMES_LIMIT])
    if len(names) > _FIELD_NAMES_LIMIT:
        listed += f" and {len(names) - _FIELD_NAMES_LIMIT} more"
    if len(missing) == len(fields):
        return records, (
            f"No record has a field named {', '.join(missing)}, so fields was ignored. "
            f"The records have these fields: {listed}."
        )
    trimmed = [{name: record[name] for name in fields if name in record} for record in records]
    if missing:
        return trimmed, (
            f"No record has a field named {', '.join(missing)}. "
            f"The records have these fields: {listed}."
        )
    return trimmed, None


def _dump(value: Any) -> str:
    """The reply as compact JSON that any UTF-8 encoder takes: a lone surrogate becomes
    U+FFFD, one character for one, so the length stays the same."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)
    return _LONE_SURROGATE.sub("�", text)


class BrightDataRunScraperInput(BaseModel):
    """Input for BrightDataRunScraper."""

    scraper: Optional[str] = Field(
        default=None,
        description=(
            f'Which scraper to run, copied from {SEARCH_TOOL}: "<dataset_id>/<method>", for '
            'example "gd_l95fol7l1ru6rlo116/discover_by_keyword".'
        ),
    )

    params: Optional[Dict[str, Any]] = Field(
        default=None,
        description=(
            "The values that option needs, by name, for example "
            '{"keyword": "coca cola 12 pack", "domain": "https://www.walmart.com"}. One input '
            "per call."
        ),
    )

    limit: Optional[int] = Field(
        default=None,
        description=(
            "The most records to return. For a discover_by_ method it is also how many "
            "Bright Data collects, and each record is paid for. For collect_by_url it only "
            "trims the reply: Bright Data collects every record of the URL."
        ),
    )

    fields: Optional[List[str]] = Field(
        default=None, description="Keep only these fields of each record."
    )

    job_id: Optional[str] = Field(
        default=None,
        description=(
            "Pick up a job that was still running. Give it alone, without scraper and params."
        ),
    )


class BrightDataRunScraper(BaseTool):
    """Run one of Bright Data's ready-made scrapers and return its records.

    BrightDataSearchScrapers finds the scraper and names its inputs. This tool runs it
    through the Web Scraper API, which bills per record.

    Setup:
        Set the ``BRIGHT_DATA_API_KEY`` environment variable, or pass
        ``bright_data_api_key`` when creating the tool.

    Example:
        .. code-block:: python

            from langchain_brightdata import BrightDataRunScraper

            tool = BrightDataRunScraper()
            tool.invoke(
                {
                    "scraper": "gd_l95fol7l1ru6rlo116/discover_by_keyword",
                    "params": {
                        "keyword": "coca cola 12 pack",
                        "domain": "https://www.walmart.com",
                    },
                    "limit": 3,
                }
            )

    Successful answers are one JSON string; refusals and errors are a plain sentence. A
    successful answer has a ``status``: ``done`` with the records, ``running`` with a
    ``job_id`` to call the tool with again, or ``failed`` with the reason. The request that
    starts a run is sent once and never retried, because a second one would be billed
    again.

    Records keep the shape Bright Data gives them, except for ``discovery_input``: the
    input of a discover run, the same in every record, which is left out unless
    ``fields`` names it.

    A slow job is waited for, up to ``wait_seconds`` (120) in one call, before the answer
    is ``running``. Looking at a job is free. ``wait_seconds=0`` answers at once.

    ``limit`` caps what a ``discover_by_`` method collects. A ``collect_by_url`` run
    collects every record of the URL, and ``limit`` only trims the reply.

    To change how much one call may return:

        .. code-block:: python

            tool = BrightDataRunScraper(default_limit=5, max_limit=50)

    Strict tool calling: ``params`` is a free-form object, and LangChain's strict schema
    for it is an object that allows no keys, so the model cannot start a run. Do not bind
    this tool with ``strict=True``. ``create_agent(model, tools, response_format=Schema)``
    turns strict on by itself for OpenAI chat models: pass
    ``response_format=ToolStrategy(Schema)`` there instead
    (``from langchain.agents.structured_output import ToolStrategy``).
    """

    name: str = "brightdata_run_scraper"
    description: str = (
        "Run one of Bright Data's ready-made scrapers and get its records as JSON. "
        f'Use {SEARCH_TOOL} first: copy the "scraper" of the option you want, and give a '
        'value for each name in its "params" (when "params" is [], for at least one name '
        'in its "optional"). One input per call. Take the names for "fields" from the '
        '"returns" of the search result. Records are paid for, so ask for no more than you '
        "need. "
        "The tool waits for a slow job to finish. If the answer still has status "
        '"running" and a job_id, call again with that job_id: that call waits for the job '
        "again."
    )

    args_schema: Type[BaseModel] = BrightDataRunScraperInput
    handle_tool_error: bool = True

    default_limit: int = Field(default=10, ge=1)
    """The most records one call returns when the caller names no limit."""

    max_limit: int = Field(default=1000, ge=1)
    """The highest limit a caller may ask for. A higher one is refused before any request."""

    wait_seconds: float = Field(default=120, ge=0, allow_inf_nan=False)
    """How long one call waits for a slow job before it answers ``running``, in seconds.
    Looking at a job is free. 0 answers ``running`` at once."""

    api_wrapper: BrightDataAPIWrapper = Field(default_factory=BrightDataAPIWrapper)

    # Job id -> (the scraper, the limit) of each job this tool started, the last _JOBS_KEPT
    # of them, oldest first. A pickup of one of them names the scraper, and says when the
    # limit may have capped the records.
    _jobs: Dict[str, Tuple[str, int]] = PrivateAttr(default_factory=dict)

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the BrightDataRunScraper tool."""
        if "bright_data_api_key" in kwargs:
            kwargs["api_wrapper"] = BrightDataAPIWrapper(
                bright_data_api_key=kwargs["bright_data_api_key"]
            )

        super().__init__(**kwargs)

    def _run(
        self,
        scraper: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
        fields: Optional[List[str]] = None,
        job_id: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Run `scraper` on `params`, or pick up the job `job_id`."""
        try:
            if limit is None:
                limit = min(self.default_limit, self.max_limit)
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError(
                    f"limit must be a number from 1 to {self.max_limit}. Got {_echo(limit)}. "
                    "Nothing was run."
                )
            if limit > self.max_limit:
                raise ValueError(
                    f"limit can be {self.max_limit} at most. Got {limit}. Nothing was run."
                )
            job = str(job_id).strip() if job_id is not None else ""
            keep = _clean_fields(fields, self._known_fields(job, scraper))
            if job:
                # Empty values are what models often send for the inputs they do not use.
                if not _is_blank(scraper) or _holds_a_value(params):
                    raise ValueError(
                        "job_id picks up a job that was already started, so it comes alone: "
                        "this call has scraper or params too. Call again with job_id alone, "
                        "or leave job_id out to start a run. Nothing was run."
                    )
                return self._pick_up(job, limit, keep)
            return self._start(scraper, params, limit, keep)
        except Exception as e:
            # The key is taken out of the message, and out of the cause when it is there.
            error = self.api_wrapper._tool_error(str(e), e)
        # Raised after the except block, so Python does not attach `e` as its context.
        raise error

    def _known_fields(self, job_id: str, scraper: Any) -> Optional[List[str]]:
        """The field names "returns" shows for the scraper of this call, when a search in
        this process loaded them. None when they are not known."""
        handle = self._jobs.get(job_id, (None, 0))[0] if job_id else scraper
        try:
            dataset_id, method = _parse_scraper(handle)
        except ValueError:
            return None
        return _loaded_fields(dataset_id, method)

    def _remember(self, job_id: str, handle: str, limit: int) -> None:
        """Keep the scraper and the limit of a job this tool started, for its pickup."""
        self._jobs.pop(job_id, None)
        self._jobs[job_id] = (handle, limit)
        while len(self._jobs) > _JOBS_KEPT:
            del self._jobs[next(iter(self._jobs))]

    def _start(
        self, scraper: Optional[str], params: Optional[Dict[str, Any]], limit: int, keep: List[str]
    ) -> str:
        """Start a run with one request, and return what it brought."""
        if not scraper or not str(scraper).strip():
            raise ValueError(
                f'Give scraper and params to run a scraper ({SEARCH_TOOL} lists them), or '
                "job_id to pick up a job that was still running. Nothing was run."
            )
        dataset_id, method = _parse_scraper(scraper)
        handle = f"{dataset_id}/{method}"
        # A method with no required input accepts an input that holds nothing, and bills
        # for it.
        if not isinstance(params, dict) or not _holds_a_value(params):
            raise ValueError(_no_value(handle, dataset_id, method))
        bad = _unsendable(params)
        if bad is not None:
            where = f' "{_echo(bad)}"' if bad else ""
            raise ValueError(
                f"The value of{where} in params cannot be sent as JSON (NaN, infinity, a date "
                "or another value JSON has no form for). Nothing was sent, so nothing was run."
            )
        headers = self.api_wrapper._get_headers()
        query: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "format": "json",
            "include_errors": "true",
        }
        if method != COLLECT:
            query["type"] = "discover_new"
            query["discover_by"] = method[len(DISCOVER):]
            query["limit_per_input"] = limit
        # Bright Data adds discovery_input to the records of a discover run without being
        # asked (seen with custom_output_fields on 2026-12-02), and the catalogue lists no
        # such field. So it is never asked for: the tool keeps it when fields names it.
        asked = [name for name in keep if name != _DISCOVERY_INPUT]
        if asked:
            query["custom_output_fields"] = "|".join(asked)
        # Sent once. Any second request here would start, and bill, a second job.
        try:
            response = requests.post(
                SCRAPE_URL,
                params=query,
                json=[params],
                headers=headers,
                timeout=RUN_TIMEOUT,
            )
        except requests.exceptions.ConnectTimeout:
            # Also a Timeout, so it comes first: no connection was made, so the request
            # never left this machine.
            raise ValueError(
                f"Could not connect to Bright Data to run {handle} (ConnectTimeout). Nothing "
                "was sent, so nothing was run."
            ) from None
        except requests.exceptions.Timeout:
            raise ValueError(
                f"Bright Data sent no reply to {handle} in {RUN_TIMEOUT} seconds. The job may "
                "have started and may be billed, and its job_id is not known. The request "
                "was not sent again. Sending it again can bill a second time."
            ) from None
        # Raised while the request is built, before anything is sent. Both are
        # RequestExceptions, so they come before the network failures.
        except requests.exceptions.InvalidHeader:
            raise ValueError(
                "A header of the request cannot be sent, so nothing was sent and nothing was "
                "run. Check the Bright Data API key."
            ) from None
        except (requests.exceptions.InvalidJSONError, TypeError):
            raise ValueError(
                "params holds a value that cannot be sent as JSON. Nothing was sent, so "
                "nothing was run."
            ) from None
        except requests.exceptions.RequestException as e:
            if _not_sent(e):
                # The name did not resolve, or the connection was refused, here or at a
                # proxy, as with the ConnectTimeout above; or a certificate was refused in
                # the TLS handshake, which comes before the request is sent.
                why = f": {_network_failure(e)}" if _certificate_refused(e) else ""
                raise ValueError(
                    f"Could not connect to Bright Data to run {handle}{why} "
                    f"({type(e).__name__}). Nothing was sent, so nothing was run."
                ) from None
            # The connection broke, perhaps after Bright Data took the job: worded like a
            # 5xx to this request.
            raise ValueError(
                f"Could not run {handle}: {_network_failure(e)}. {_PAID_AGAIN} "
                f"[{type(e).__name__}]"
            ) from None

        if response.status_code == 202:
            body = _json(response)
            started = body.get("snapshot_id") if isinstance(body, dict) else None
            if not isinstance(started, str) or not _JOB_ID.fullmatch(started):
                raise ValueError(
                    f"{handle} is still running, but the reply holds no job id to pick it up "
                    f"with (Bright Data replied: {_fetch_said(response)}). The job may be "
                    "billed. Calling again starts a new paid run."
                )
            self._remember(started, handle, limit)
            if self.wait_seconds > 0:
                return self._wait(handle, started, limit, keep, headers, time.monotonic(), True)
            return self._reply(
                handle,
                "running",
                started,
                [
                    f"The job is still running. Call this tool again in about {ASK_AGAIN_AFTER} "
                    f'seconds with job_id "{started}" to get the records. Repeat limit and '
                    "fields in that call if you set them."
                ],
            )
        if response.status_code != 200:
            raise ValueError(_refusal(response, handle, dataset_id, method, keep))
        try:
            rows = _rows(response, handle)
        except ValueError as e:
            raise ValueError(
                f"{e} The run very likely finished and may be billed. Calling again starts a "
                "new paid run."
            ) from None
        return self._finish(handle, None, rows, limit, keep, params)

    def _pick_up(self, job_id: str, limit: int, keep: List[str]) -> str:
        """Ask for the records of a job that was still running. Free, and safe to repeat."""
        if not _JOB_ID.fullmatch(job_id):
            raise ValueError(
                'job_id must be the id that a "running" reply gave, such as '
                f'"sd_mx67ry2k1mzmx1ltf0". Got "{_echo(job_id)}".'
            )
        # Known when this tool started the job. Another process may have started it.
        about = self._jobs.get(job_id, (None, 0))[0]
        headers = self.api_wrapper._get_headers()
        began = time.monotonic()
        try:
            reply, state = self._ask(about, job_id, limit, keep, PICKUP_TIMEOUT, headers, None)
        except _AskAgain:
            if self.wait_seconds <= 0:
                raise
            # As in the wait: one ask that failed says nothing about the job.
            reply, state = None, ""
        if reply is not None:
            return reply
        if self.wait_seconds > 0:
            return self._wait(about, job_id, limit, keep, headers, began, False, state)
        now = f' (Bright Data says "{state}")' if state else ""
        return self._reply(
            about,
            "running",
            job_id,
            [
                f"The job is still running{now}. Call this tool again in about "
                f'{ASK_AGAIN_AFTER} seconds with job_id "{job_id}".'
            ],
        )

    def _wait(
        self,
        about: Optional[str],
        job_id: str,
        limit: int,
        keep: List[str],
        headers: Dict[str, str],
        began: float,
        just_started: bool,
        state: str = "",
    ) -> str:
        """Look at a running job every few seconds until it ends or wait_seconds are used.

        Every request here is a GET, which is free. A look that failed in a way asking
        again can fix (no reply, no connection, 429, 5xx) is followed by the next one. Any
        other failure ends the wait with an error that names the job_id: the job is paid
        for, so its id is never lost.
        """
        deadline = began + self.wait_seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(POLL_EVERY, left))
            timeout = max(min(PICKUP_TIMEOUT, deadline - time.monotonic()), _SHORTEST_POLL_TIMEOUT)
            try:
                seen = self._progress(job_id, timeout, headers)
                if seen in _NOT_READY:
                    state = seen
                    continue
                reply, state = self._ask(about, job_id, limit, keep, timeout, headers, seen)
            except _AskAgain:
                # One look that failed says nothing about the job. The next one may work.
                continue
            except ValueError as e:
                # Asking again cannot fix this. Every such message names the job; a caller
                # that only just started it is told how to pick it up.
                if not just_started:
                    raise
                raise ValueError(f"{e} {_STARTED.format(job_id=job_id)}") from None
            if reply is not None:
                return reply
        now = f' (Bright Data says "{state}")' if state else ""
        waited = f"{self.wait_seconds:g}"
        notes = [
            f"The job is still running{now} after this tool waited {waited} seconds for it. "
            f'Call this tool again with job_id "{job_id}": that call waits for the job again.'
        ]
        if just_started:
            notes.append("Repeat limit and fields in that call if you set them.")
        return self._reply(about, "running", job_id, notes)

    def _get(
        self,
        url: str,
        job_id: str,
        timeout: float,
        headers: Dict[str, str],
        params: Optional[Dict[str, str]] = None,
    ) -> requests.Response:
        """One free GET about a job. Raises _AskAgain when asking again can work, and
        ValueError when it cannot."""
        try:
            return requests.get(url, params=params, headers=headers, timeout=timeout)
        except requests.exceptions.Timeout:
            raise _AskAgain(
                f"Bright Data sent no reply about job {job_id} in {timeout:g} seconds. "
                f"{_NOT_LOST}"
            ) from None
        except requests.exceptions.InvalidHeader:
            # Raised while the request is built: nothing was sent, and asking again the
            # same way cannot work.
            raise ValueError(
                f"A header of the request about job {job_id} cannot be sent, so nothing was "
                "sent. Check the Bright Data API key."
            ) from None
        except requests.exceptions.RequestException as e:
            failure = _AskAgain if isinstance(e, requests.exceptions.ConnectionError) else ValueError
            raise failure(
                f"Could not reach Bright Data to ask about job {job_id} ({type(e).__name__}). "
                f"{_NOT_LOST}"
            ) from None

    def _progress(self, job_id: str, timeout: float, headers: Dict[str, str]) -> str:
        """What Bright Data says the job is doing, in lower case. "" when it does not say."""
        response = self._get(PROGRESS_URL.format(job_id=job_id), job_id, timeout, headers)
        body = _json(response) if response.status_code == 200 else None
        state = body.get("status") if isinstance(body, dict) else None
        return state.strip().lower() if isinstance(state, str) else ""

    def _ask(
        self,
        about: Optional[str],
        job_id: str,
        limit: int,
        keep: List[str],
        timeout: float,
        headers: Dict[str, str],
        progress: Optional[str],
    ) -> Tuple[Optional[str], str]:
        """Ask once for the records of a job: (the reply, "") when the job has ended, or
        (None, what Bright Data says it is doing) while it runs.

        `progress` is what the job's progress said just before, when the tool looked. None
        when it did not: a 400 then has the progress looked at before it is reported.
        Raises _AskAgain when asking again can work, and ValueError when it cannot.
        """
        response = self._get(
            SNAPSHOT_URL.format(job_id=job_id), job_id, timeout, headers, {"format": "json"}
        )
        said = _fetch_said(response)
        status = response.status_code
        if status == 200:
            rows = _rows(response, f"job {job_id}")
            return self._finish(about, job_id, rows, limit, keep), ""
        if status == 202:
            body = _json(response)
            state = body.get("status") if isinstance(body, dict) else None
            state = state.strip().lower() if isinstance(state, str) else ""
            if state in _ENDED:
                return self._reply(
                    about,
                    "failed",
                    job_id,
                    [f"The job ended without records (Bright Data replied: {said})."],
                ), ""
            return None, state
        if status == _NOT_READY_STATUS:
            return None, ""
        if status == 404:
            return self._reply(
                about,
                "failed",
                job_id,
                [
                    f"Bright Data knows no job with this job_id (Bright Data replied: {said}). "
                    "Check the id, or run the scraper again."
                ],
            ), ""
        if status in _ASK_AGAIN_STATUSES:
            raise _AskAgain(
                f"Could not get the records of job {job_id} (Bright Data replied: {said}). "
                f"{_NOT_LOST}"
            )
        if status == 400:
            about_the_job = any(word in (response.text or "").lower() for word in _NO_RECORDS)
            if progress is None and not about_the_job:
                # As the wait does: the progress of the job decides what a 400 means.
                progress = self._look(job_id, timeout, headers)
            if about_the_job or progress in _ENDED:
                # A job that has expired, holds nothing, or that its progress says has ended.
                ended = f' Its progress says "{progress}".' if progress in _ENDED else ""
                return self._reply(
                    about,
                    "failed",
                    job_id,
                    [
                        f"Bright Data has no records for this job (Bright Data replied: "
                        f"{said}).{ended}"
                    ],
                ), ""
            if progress in _NOT_READY:
                # The job is still running, so its records are not there yet.
                return None, progress
        raise ValueError(f"Could not get the records of job {job_id} (Bright Data replied: {said}).")

    def _look(self, job_id: str, timeout: float, headers: Dict[str, str]) -> str:
        """The progress of a job, or "" when it cannot be read. Never raises."""
        try:
            return self._progress(job_id, timeout, headers)
        except Exception:
            return ""

    def _finish(
        self,
        about: Optional[str],
        job_id: Optional[str],
        rows: List[Any],
        limit: int,
        keep: List[str],
        sent: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Sort the rows into records and failures, apply the limit and the fields."""
        rows = [row for row in rows if isinstance(row, dict)]
        found = [row for row in rows if not _is_error(row)]
        failed = [row for row in rows if _is_error(row)]
        stopped: List[Dict[str, Any]] = []
        if found:
            # Records came back, so a page Bright Data stopped is not a failure of the run.
            stopped = [row for row in failed if row.get("error_code") == _STOPPED]
            failed = [row for row in failed if row.get("error_code") != _STOPPED]
        errors = [_error(row, sent) for row in failed]
        if _DISCOVERY_INPUT not in keep:
            found = [
                {name: value for name, value in row.items() if name != _DISCOVERY_INPUT}
                for row in found
            ]
        records = found[:limit]
        notes: List[str] = []
        if not records and errors:
            # A failed row is never a success, even when it is the whole answer.
            return self._reply(
                about, "failed", job_id, ["No record was returned. See errors."], [], errors
            )
        if not records:
            notes.append("The scraper returned no records.")
        elif errors:
            # Pages Bright Data stopped are counted apart, in their own note.
            rows_counted = len(found) + len(errors)
            notes.append(f"{len(errors)} of {rows_counted} rows failed. See errors.")
        if stopped:
            pages = "1 page" if len(stopped) == 1 else f"{len(stopped)} pages"
            it = "it was" if len(stopped) == 1 else "they were"
            notes.append(f"Bright Data stopped {pages} before {it} read (code {_STOPPED}).")
        # A direct answer was started with this call's limit. A job was started with the
        # limit this tool remembers, or with one that is not known.
        started = limit if job_id is None else self._jobs.get(job_id, (None, None))[1]
        notes += self._limit_note(about, job_id, len(found), limit, started)
        records, unknown = _keep_fields(records, keep)
        if unknown:
            notes.append(unknown)
        return self._reply(about, "done", job_id, notes, records, errors)

    def _limit_note(
        self,
        about: Optional[str],
        job_id: Optional[str],
        found: int,
        limit: int,
        started: Optional[int],
    ) -> List[str]:
        """What the limit left out, and what getting it costs.

        A job's records can be asked for again for free, with its job_id. Without one,
        more records take a new run, which is billed again. ``started`` is the limit the
        run was started with. ``about`` and ``started`` are None at the pickup of a job
        this tool did not start: its method and its limit are not known.
        """
        method = about.partition("/")[2] if about else ""
        first = "the first record" if limit == 1 else f"the first {limit}"
        if found > limit:
            if job_id:
                held = f"Returned {limit} of the {found} records this job holds."
                if limit >= self.max_limit:
                    return [f"{held} {self.max_limit} is the most this tool returns in one call."]
                higher = min(found, self.max_limit)
                note = (
                    f'{held} Call again with job_id "{job_id}" and limit {higher} to get '
                    f"{'them all' if higher == found else 'more'}: asking for the records of a "
                    "job again is free."
                )
                if found > self.max_limit:
                    note += f" This tool returns {self.max_limit} at most."
                return [note]
            if method == COLLECT:
                return [
                    f"Bright Data collected {found} records for this input, and the reply holds "
                    f"{first}: for collect_by_url, limit only trims the reply. Getting the "
                    "others takes a new run, which is billed again."
                ]
            return [
                f"Bright Data returned {found} records, and the reply holds {first}, the "
                "limit. Getting the others takes a new run, which is billed again."
            ]
        if about is None or started is None:
            # Another process started the job, perhaps with this same limit.
            if found == limit:
                return [
                    f"Returned {_records(limit)}, the limit. If the job was started with the "
                    "same limit, more may exist: a new run that asks for more is billed again."
                ]
            return []
        if not method.startswith(DISCOVER) or found < started:
            return []
        if started == limit:
            if limit >= self.max_limit:
                return [f"Returned {_records(limit)}, the most this tool returns in one call."]
            return [
                f"Returned {_records(limit)}, the limit. More may exist. A new run that asks "
                "for more is billed again."
            ]
        return [
            f"Returned {_records(found)}. The run was started with limit {started}, so more "
            "may exist. A new run that asks for more is billed again."
        ]

    def _reply(
        self,
        about: Optional[str],
        status: str,
        job_id: Optional[str],
        notes: List[str],
        records: Optional[List[Dict[str, Any]]] = None,
        errors: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """The reply as one compact JSON string, with every record whole."""
        records = records or []
        output: Dict[str, Any] = {}
        if about:
            # The same "<dataset_id>/<method>" form the input "scraper" takes.
            output["scraper"] = about
        output["status"] = status
        if job_id:
            output["job_id"] = job_id
        if notes:
            output["note"] = " ".join(notes)
        output["count"] = len(records)
        output["records"] = records
        if errors:
            output["errors"] = errors
        return _dump(output)
