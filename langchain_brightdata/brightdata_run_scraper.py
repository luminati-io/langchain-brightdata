"""Tool that runs one of Bright Data's ready-made scrapers and returns its records."""

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Type

import requests
from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, ToolException
from pydantic import BaseModel, Field

from ._utilities import BRIGHTDATA_API_URL, BrightDataAPIWrapper, _fetch_said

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
# A value of the one record that is longer than the whole reply may be is shortened to
# this many characters at least.
_SHORTEST_VALUE = 20
# How many field names a note lists.
_FIELD_NAMES_LIMIT = 150
_ECHO_LIMIT = 80


def _echo(value: Any) -> str:
    """A value the caller sent, as a message repeats it: cut when it is long."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= _ECHO_LIMIT else text[:_ECHO_LIMIT] + "..."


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


def _clean_fields(fields: Any) -> List[str]:
    """The field names to keep, without repeats. [] when none was asked for."""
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
        if name.strip() not in names:
            names.append(name.strip())
    return names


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


def _refusal(response: requests.Response, handle: str, dataset_id: str, method: str) -> str:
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
        return (
            f"fields names a field that {handle} does not return (Bright Data replied: "
            f"{said}). Bright Data does not list the valid names: leave fields out to get "
            "every field. Nothing was run."
        )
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
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _longest_text(value: Any) -> int:
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return max([_longest_text(item) for item in value.values()] or [0])
    if isinstance(value, list):
        return max([_longest_text(item) for item in value] or [0])
    return 0


def _shorten(value: Any, cap: int) -> Any:
    """A copy of `value` with every text longer than `cap` cut to `cap` characters."""
    if isinstance(value, str):
        return value if len(value) <= cap else value[:cap] + "..."
    if isinstance(value, dict):
        return {key: _shorten(item, cap) for key, item in value.items()}
    if isinstance(value, list):
        return [_shorten(item, cap) for item in value]
    return value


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
            '{"keyword": "coca cola 12 pack", "domain": "walmart.com"}. One input per call.'
        ),
    )

    limit: Optional[int] = Field(
        default=None, description="The most records to return. Each record is paid for."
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
                    "params": {"keyword": "coca cola 12 pack", "domain": "walmart.com"},
                    "limit": 3,
                }
            )

    The answer is one JSON string with a ``status``: ``done`` with the records, ``running``
    with a ``job_id`` to call the tool with again, or ``failed`` with the reason. The
    request that starts a run is sent once and never retried, because a second one would
    be billed again.

    A slow job is waited for, up to ``wait_seconds`` (120) in one call, before the answer
    is ``running``. Looking at a job is free. ``wait_seconds=0`` answers at once.

    To change how much one call may return:

        .. code-block:: python

            tool = BrightDataRunScraper(default_limit=5, max_limit=50, max_output_chars=20_000)
    """

    name: str = "brightdata_run_scraper"
    description: str = (
        "Run one of Bright Data's ready-made scrapers and get its records as JSON. "
        f'Use {SEARCH_TOOL} first: copy the "scraper" of the option you want, and give a '
        'value for each name in its "params". One input per call. Records are paid for, so '
        "ask for no more than you need. "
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

    max_output_chars: Optional[int] = Field(default=50_000, ge=1)
    """The longest reply, in characters. Whole records are dropped from the end to fit,
    and the reply says how many. None never cuts."""

    wait_seconds: float = Field(default=120, ge=0, allow_inf_nan=False)
    """How long one call waits for a slow job before it answers ``running``, in seconds.
    Looking at a job is free. 0 answers ``running`` at once."""

    api_wrapper: BrightDataAPIWrapper = Field(default_factory=BrightDataAPIWrapper)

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
            keep = _clean_fields(fields)
            if job_id is not None and str(job_id).strip():
                return self._pick_up(str(job_id).strip(), scraper, limit, keep)
            return self._start(scraper, params, limit, keep)
        except Exception as e:
            raise ToolException(str(e)) from e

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
        # A method with no required input accepts an empty input, and bills for it.
        if not isinstance(params, dict) or not params:
            raise ValueError(
                f"params is empty. Give the values {handle} needs, by name, for example "
                f'{{"url": "https://..."}}. {SEARCH_TOOL} lists them. Nothing was run.'
            )
        query: Dict[str, Any] = {
            "dataset_id": dataset_id,
            "format": "json",
            "include_errors": "true",
        }
        if method != COLLECT:
            query["type"] = "discover_new"
            query["discover_by"] = method[len(DISCOVER):]
            query["limit_per_input"] = limit
        if keep:
            query["custom_output_fields"] = "|".join(keep)
        # Sent once. Any second request here would start, and bill, a second job.
        try:
            response = requests.post(
                SCRAPE_URL,
                params=query,
                json=[params],
                headers=self.api_wrapper._get_headers(),
                timeout=RUN_TIMEOUT,
            )
        except requests.exceptions.Timeout:
            raise ValueError(
                f"Bright Data sent no reply to {handle} in {RUN_TIMEOUT} seconds. The job may "
                "have started and may be billed, and its job_id is not known. The request "
                "was not sent again. Sending it again can bill a second time."
            ) from None
        except requests.exceptions.RequestException as e:
            raise ValueError(
                f"Could not reach Bright Data to run {handle} ({type(e).__name__}). If the "
                "request did arrive, the job runs and is billed, and its job_id is not "
                "known. The request was not sent again."
            ) from None

        about = {"id": dataset_id, "method": method}
        if response.status_code == 202:
            body = _json(response)
            started = body.get("snapshot_id") if isinstance(body, dict) else None
            if not isinstance(started, str) or not _JOB_ID.fullmatch(started):
                raise ValueError(
                    f"{handle} is still running, but the reply holds no job id to pick it up "
                    f"with (Bright Data replied: {_fetch_said(response)})."
                )
            if self.wait_seconds > 0:
                return self._wait(about, started, limit, keep, time.monotonic(), True)
            return self._reply(
                about,
                "running",
                started,
                [
                    f"The job is still running. Call this tool again in about {ASK_AGAIN_AFTER} "
                    f'seconds with job_id "{started}" to get the records. Repeat limit and '
                    "fields in that call if you set them."
                ],
            )
        if response.status_code != 200:
            raise ValueError(_refusal(response, handle, dataset_id, method))
        return self._finish(
            about, None, _rows(response, handle), limit, keep, params, method == COLLECT
        )

    def _pick_up(self, job_id: str, scraper: Optional[str], limit: int, keep: List[str]) -> str:
        """Ask for the records of a job that was still running. Free, and safe to repeat."""
        if not _JOB_ID.fullmatch(job_id):
            raise ValueError(
                'job_id must be the id that a "running" reply gave, such as '
                f'"sd_mx67ry2k1mzmx1ltf0". Got "{_echo(job_id)}".'
            )
        about = None
        if scraper and str(scraper).strip():
            try:
                about = dict(zip(("id", "method"), _parse_scraper(scraper)))
            except ValueError:
                # The job id is what matters here. A scraper that cannot be read is left out.
                about = None
        began = time.monotonic()
        reply, state = self._ask(about, job_id, limit, keep, PICKUP_TIMEOUT)
        if reply is not None:
            return reply
        if self.wait_seconds > 0:
            return self._wait(about, job_id, limit, keep, began, False, state)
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
        about: Optional[Dict[str, str]],
        job_id: str,
        limit: int,
        keep: List[str],
        began: float,
        just_started: bool,
        state: str = "",
    ) -> str:
        """Look at a running job every few seconds until it ends or wait_seconds are used.

        Every request here is a GET, which is free. Nothing here raises: the job is paid
        for, so the reply always carries its job_id.
        """
        deadline = began + self.wait_seconds
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            time.sleep(min(POLL_EVERY, left))
            timeout = max(min(PICKUP_TIMEOUT, deadline - time.monotonic()), _SHORTEST_POLL_TIMEOUT)
            try:
                seen = self._progress(job_id, timeout)
                if seen in _NOT_READY:
                    state = seen
                    continue
                reply, state = self._ask(about, job_id, limit, keep, timeout)
            except (ValueError, requests.exceptions.RequestException):
                # One look that failed says nothing about the job. The next one may work.
                continue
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

    def _progress(self, job_id: str, timeout: float) -> str:
        """What Bright Data says the job is doing, in lower case. "" when it does not say."""
        response = requests.get(
            PROGRESS_URL.format(job_id=job_id),
            headers=self.api_wrapper._get_headers(),
            timeout=timeout,
        )
        body = _json(response) if response.status_code == 200 else None
        state = body.get("status") if isinstance(body, dict) else None
        return state.strip().lower() if isinstance(state, str) else ""

    def _ask(
        self,
        about: Optional[Dict[str, str]],
        job_id: str,
        limit: int,
        keep: List[str],
        timeout: float,
    ) -> Tuple[Optional[str], str]:
        """Ask once for the records of a job: (the reply, "") when the job has ended, or
        (None, what Bright Data says it is doing) while it runs."""
        try:
            response = requests.get(
                SNAPSHOT_URL.format(job_id=job_id),
                params={"format": "json"},
                headers=self.api_wrapper._get_headers(),
                timeout=timeout,
            )
        except requests.exceptions.Timeout:
            raise ValueError(
                f"Bright Data sent no reply about job {job_id} in {timeout:g} seconds. "
                "The job is not lost: call again with the same job_id."
            ) from None
        except requests.exceptions.RequestException as e:
            raise ValueError(
                f"Could not reach Bright Data to ask about job {job_id} ({type(e).__name__}). "
                "The job is not lost: call again with the same job_id."
            ) from None

        said = _fetch_said(response)
        if response.status_code == 200:
            rows = _rows(response, f"job {job_id}")
            return self._finish(about, job_id, rows, limit, keep), ""
        if response.status_code == 202:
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
        if response.status_code == 404:
            return self._reply(
                about,
                "failed",
                job_id,
                [
                    f"Bright Data knows no job with this job_id (Bright Data replied: {said}). "
                    "Check the id, or run the scraper again."
                ],
            ), ""
        if response.status_code == 400:
            # A job that failed, was canceled, has expired or holds nothing.
            return self._reply(
                about,
                "failed",
                job_id,
                [f"Bright Data has no records for this job (Bright Data replied: {said})."],
            ), ""
        raise ValueError(f"Could not get the records of job {job_id} (Bright Data replied: {said}).")

    def _finish(
        self,
        about: Optional[Dict[str, str]],
        job_id: Optional[str],
        rows: List[Any],
        limit: int,
        keep: List[str],
        sent: Optional[Dict[str, Any]] = None,
        collect: bool = False,
    ) -> str:
        """Sort the rows into records and failures, apply the limit and the fields."""
        rows = [row for row in rows if isinstance(row, dict)]
        errors = [_error(row, sent) for row in rows if _is_error(row)]
        found = [row for row in rows if not _is_error(row)]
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
            notes.append(f"{len(errors)} of {len(rows)} rows failed. See errors.")
        if len(found) > limit and job_id:
            notes.append(
                f"Returned {limit} records, the limit. The job holds {len(found)}: call again "
                "with this job_id and a higher limit to get more."
            )
        elif len(found) > limit or (len(found) == limit and not collect):
            notes.append(
                f"Returned {limit} records, the limit. Ask for a higher limit to get more."
            )
        records, unknown = _keep_fields(records, keep)
        if unknown:
            notes.append(unknown)
        return self._reply(about, "done", job_id, notes, records, errors)

    def _reply(
        self,
        about: Optional[Dict[str, str]],
        status: str,
        job_id: Optional[str],
        notes: List[str],
        records: Optional[List[Dict[str, Any]]] = None,
        errors: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """The reply as one compact JSON string, no longer than max_output_chars."""
        records = records or []

        def build(kept: List[Dict[str, Any]], more: Optional[str] = None) -> str:
            output: Dict[str, Any] = {}
            if about:
                output["scraper"] = about
            output["status"] = status
            if job_id:
                output["job_id"] = job_id
            said = notes + ([more] if more else [])
            if said:
                output["note"] = " ".join(said)
            output["count"] = len(kept)
            output["records"] = kept
            if errors:
                output["errors"] = errors
            return _dump(output)

        most = self.max_output_chars
        text = build(records)
        # A reply with no records has nothing to drop. Its job id, note and errors stay whole.
        if most is None or len(text) <= most or not records:
            return text

        def dropped(kept: int) -> str:
            return (
                f"Dropped the last {len(records) - kept} of {len(records)} records to keep "
                f"the reply under {most} characters. Use fields or a lower limit to get "
                "them."
            )

        # Whole records go, from the end, until the reply fits. The sizes say how many can
        # stay; the loop after it settles the few characters the estimate can be off by.
        sizes = [len(_dump(record)) + 1 for record in records]
        room = most - len(build([], dropped(0)))
        kept = 0
        while kept < len(records) and sizes[kept] <= room:
            room -= sizes[kept]
            kept += 1
        while kept > 0 and len(build(records[:kept], dropped(kept))) > most:
            kept -= 1
        if kept > 0:
            return build(records[:kept], dropped(kept))

        # Not even the first record fits. It is returned alone, with its longest texts cut.
        first = records[0]

        def shortened(cap: int, still_long: bool = False) -> str:
            rest = len(records) - 1
            return build(
                [_shorten(first, cap)],
                f"The first record alone is longer than {most} characters, so its longest "
                'text values were cut (they end with "...").'
                + (" It is still longer than that." if still_long else "")
                + (f" The other {rest} records were dropped." if rest else "")
                + " Use fields to get whole values.",
            )

        low, high = _SHORTEST_VALUE, max(_longest_text(first), _SHORTEST_VALUE)
        while low < high:
            middle = (low + high + 1) // 2
            if len(shortened(middle)) <= most:
                low = middle
            else:
                high = middle - 1
        # A record of many short values can stay too long. It is not cut inside.
        return shortened(low, still_long=len(shortened(low)) > most)
