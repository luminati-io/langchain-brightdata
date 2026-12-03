"""A long page comes in parts, and the parts put together are the page.

The pages are real: tests/fixtures/fetch-long-pages.json holds bodies the Fetch API
returned (the long ones cut to their first characters, to keep the file small).

The rule under test: BrightDataWebFetch never changes a page. A page within
`max_chars` is returned as Bright Data sent it. A longer one is returned in slices,
each followed by one line that says where it ends and how to read on.
"""

import asyncio
import copy
import json
import pickle
import re
import sys
import threading
from pathlib import Path

import pytest
import responses
from pydantic import ValidationError

from langchain_brightdata import BrightDataWebFetch
from langchain_brightdata import brightdata_web_fetch as web_fetch
from tests.conftest import FAKE_API_KEY

SCRAPE_URL = "https://api.brightdata.com/datasets/v3/scrape"
KEY = FAKE_API_KEY  # the fake key every test gets, from tests/conftest.py
PAGES = json.loads(
    (Path(__file__).parent.parent / "fixtures" / "fetch-long-pages.json").read_text("utf-8")
)["pages"]
LONG = ["wiki", "one_long_line", "hebrew"]

# Every number is plain digits, so a model can pass on any of them as it is. A part cut
# from a page that had to be read again says so, in one sentence, inside the same line.
READ_AGAIN = "The page was read again, so this part may not line up exactly with the one before."
CHANGED = (
    "This page changed when it was last read from the top: a start from an earlier "
    "reply may not line up."
)
WARNING = "(?:(" + re.escape(READ_AGAIN) + "|" + re.escape(CHANGED) + ") )?"
CONTINUES = re.compile(
    r"\n\n\[Page continues: this is characters (\d+) to (\d+) of (\d+)\. "
    + WARNING
    + r"To read on, call again with the same url and start=(\d+)\.\]\Z"
)
ENDS = re.compile(
    r"\n\n\[End of page: this is characters (\d+) to (\d+) of (\d+)\. "
    + WARNING
    + r"The page is complete\.\]\Z"
)


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=False) as mock:
        yield mock


def serve(rsps, markdown, **fields):
    """Bright Data's next reply: one page record."""
    rsps.add(responses.POST, SCRAPE_URL, json=[dict(fields, markdown=markdown)])


def tool(**settings):
    return BrightDataWebFetch(bright_data_api_key=KEY, **settings)


def split(reply):
    """A reply that is one part of a page -> (page text, start, end, total, next start).

    The text is taken by the numbers the last line gives, not by looking for the line.
    """
    more, done = CONTINUES.search(reply), ENDS.search(reply)
    found = more or done
    assert found, f"the reply does not end with the line about parts: {reply[-200:]!r}"
    start, end, total = (int(found.group(n)) for n in (1, 2, 3))
    body = reply[: end - start]
    assert reply[end - start :] == found.group(0)
    return body, start, end, total, int(more.group(5)) if more else None


def warning(reply):
    """The sentence a part carries when it may not line up with the one before, or None."""
    return (CONTINUES.search(reply) or ENDS.search(reply)).group(4)


def read_all(fetch, url, **asked):
    """Read a page the way a model does: follow each `start` until the page is complete."""
    parts, start = [], None
    while True:
        reply = fetch.invoke(dict(asked, url=url, **({} if start is None else {"start": start})))
        if not parts and not (CONTINUES.search(reply) or ENDS.search(reply)):
            return [reply]
        body, begins, ends, total, start = split(reply)
        assert begins == sum(len(part) for part in parts)
        assert ends == begins + len(body)
        parts.append(body)
        if start is None:
            assert ends == total
            return parts
        assert start == ends
        assert len(parts) < 5000, "the parts do not end"


# ---- a page that fits is not touched ----


@pytest.mark.parametrize("name", ["short", "docs"])
def test_a_page_within_the_limit_is_returned_byte_for_byte(rsps, name):
    page = PAGES[name]
    serve(rsps, page["markdown"])

    reply = tool().invoke({"url": page["url"]})

    assert reply == page["markdown"]
    assert reply.encode("utf-8") == page["markdown"].encode("utf-8")
    assert len(rsps.calls) == 1


def test_a_page_of_exactly_the_limit_is_not_split(rsps):
    page = PAGES["docs"]["markdown"]
    serve(rsps, page)

    assert tool(max_chars=len(page)).invoke({"url": "https://example.com"}) == page


def test_no_limit_returns_the_whole_page(rsps):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    fetch = tool(max_chars=None)

    assert fetch.invoke({"url": page["url"]}) == page["markdown"]
    assert len(fetch._held) == 0


# ---- a longer page comes in parts ----


def test_a_long_page_is_cut_on_a_line_break_and_says_how_to_read_on(rsps):
    page = PAGES["wiki"]
    text = page["markdown"]
    serve(rsps, text)

    reply = tool().invoke({"url": page["url"]})

    body, start, end, total, next_start = split(reply)
    assert (start, total, next_start) == (0, len(text), end)
    assert body == text[:end]
    assert body.endswith("\n") and 0 < len(body) <= 40000
    # The cut is on the last line break that fits.
    assert "\n" not in text[end:40000]
    assert reply.endswith(
        f"\n\n[Page continues: this is characters 0 to {end} of 110000. "
        f"To read on, call again with the same url and start={end}.]"
    )


@pytest.mark.parametrize("name", LONG + ["docs"])
@pytest.mark.parametrize("max_chars", [997, 8000, 40000])
def test_the_parts_in_order_are_the_page(rsps, name, max_chars):
    page = PAGES[name]
    text = page["markdown"]
    serve(rsps, text)

    parts = read_all(tool(max_chars=max_chars), page["url"])

    assert "".join(parts) == text
    assert "".join(parts).encode("utf-8") == text.encode("utf-8")
    assert all(0 < len(part) <= max_chars for part in parts)
    assert len(parts) > 1 or len(text) <= max_chars
    # However many parts, the page was asked for once.
    assert len(rsps.calls) == 1


def test_one_line_longer_than_a_part_is_cut_at_the_limit(rsps):
    page = PAGES["one_long_line"]
    text = page["markdown"]
    assert "\n" not in text
    serve(rsps, text)

    parts = read_all(tool(max_chars=8000), page["url"])

    assert [len(part) for part in parts] == [8000] * 6 + [2000]
    assert "".join(parts) == text


def test_a_page_in_another_alphabet_is_cut_between_characters(rsps):
    page = PAGES["hebrew"]
    text = page["markdown"]
    assert len(text.encode("utf-8")) > len(text) * 1.2
    serve(rsps, text)

    parts = read_all(tool(max_chars=997), page["url"])

    assert "".join(parts) == text
    for part in parts:
        part.encode("utf-8")  # no half character


@pytest.mark.parametrize("max_chars", [1, 2, 3, 4, 7])
@pytest.mark.parametrize(
    "text", ["a\n\nb\r\nccc\n", "\n\n\n\nz", "no line break at all", "x\n" * 9 + "tail"]
)
def test_small_edges_still_rebuild_the_page(rsps, text, max_chars):
    serve(rsps, text)

    parts = read_all(tool(max_chars=max_chars), "https://example.com")

    assert "".join(parts) == text
    assert all(0 < len(part) <= max_chars for part in parts)


def test_the_last_part_says_the_page_is_complete(rsps):
    page = PAGES["wiki"]
    text = page["markdown"]
    serve(rsps, text)
    fetch = tool()

    replies = [fetch.invoke({"url": page["url"]})]
    while CONTINUES.search(replies[-1]):
        replies.append(fetch.invoke({"url": page["url"], "start": split(replies[-1])[4]}))

    assert len(replies) == 3
    body, start, end, total, next_start = split(replies[-1])
    assert (end, total, next_start) == (110000, 110000, None)
    assert replies[-1].endswith(
        f"\n\n[End of page: this is characters {start} to 110000 of 110000. "
        "The page is complete.]"
    )


def test_the_start_a_reply_gives_reads_the_next_part(rsps):
    page = PAGES["wiki"]
    text = page["markdown"]
    serve(rsps, text)
    fetch = tool()

    first = fetch.invoke({"url": page["url"]})
    second = fetch.invoke({"url": page["url"], "start": split(first)[4]})

    body, start, end, total, _ = split(second)
    assert start == split(first)[2]
    assert body == text[start:end] and body
    assert split(first)[0] + body == text[:end]


def test_a_start_inside_a_line_is_served_as_asked(rsps):
    text = PAGES["wiki"]["markdown"]
    serve(rsps, text)

    reply = tool().invoke({"url": "https://example.com", "start": 12345})

    body, start, end, _, _ = split(reply)
    assert start == 12345 and body == text[12345:end]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="asyncio needs a TCP socket pair on Windows, which the offline tests block",
)
def test_a_part_is_read_through_ainvoke(rsps):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    fetch = tool()

    first = asyncio.run(fetch.ainvoke({"url": page["url"]}))
    second = asyncio.run(fetch.ainvoke({"url": page["url"], "start": split(first)[4]}))

    assert split(first)[0] + split(second)[0] == page["markdown"][: split(second)[2]]
    assert len(rsps.calls) == 1


# ---- the next part comes from the page that was read, not from a new request ----


def test_the_next_part_sends_no_second_request(rsps):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    fetch = tool()

    first = fetch.invoke({"url": page["url"]})
    assert len(rsps.calls) == 1
    fetch.invoke({"url": page["url"], "start": split(first)[4]})

    assert len(rsps.calls) == 1


def test_the_next_part_does_not_shift_when_the_page_changes(rsps):
    page = PAGES["wiki"]
    text = page["markdown"]
    serve(rsps, text)
    serve(rsps, "A NEW FIRST LINE\n" + text)
    fetch = tool()

    parts = read_all(fetch, page["url"])

    assert "".join(parts) == text
    assert len(rsps.calls) == 1


def test_a_read_from_the_top_asks_bright_data_again(rsps):
    page = PAGES["wiki"]
    text = page["markdown"]
    serve(rsps, text)
    serve(rsps, "A NEW FIRST LINE\n" + text)
    fetch = tool()

    fetch.invoke({"url": page["url"]})
    again = fetch.invoke({"url": page["url"]})

    assert again.startswith("A NEW FIRST LINE\n")
    assert len(rsps.calls) == 2
    # The next part now comes from the newer page.
    body, start, end, total, _ = split(fetch.invoke({"url": page["url"], "start": split(again)[4]}))
    assert total == len(text) + 17 and body == ("A NEW FIRST LINE\n" + text)[start:end]
    assert len(rsps.calls) == 2


def test_a_page_held_too_long_is_fetched_again(rsps):
    page = PAGES["wiki"]
    text = page["markdown"]
    serve(rsps, text)
    serve(rsps, text)
    fetch = tool()
    now = [1000.0]
    fetch._held.clock = lambda: now[0]

    first = fetch.invoke({"url": page["url"]})
    # Each read of a part keeps the page: the age counts from the last read, so a page
    # that takes many calls to read is not lost on the way.
    for _ in range(5):
        now[0] += web_fetch.HELD_SECONDS - 1
        fetch.invoke({"url": page["url"], "start": split(first)[4]})
    assert len(rsps.calls) == 1

    now[0] += web_fetch.HELD_SECONDS + 1
    second = fetch.invoke({"url": page["url"], "start": split(first)[4]})

    assert len(rsps.calls) == 2
    assert split(first)[0] + split(second)[0] == text[: split(second)[2]]
    assert warning(first) is None and warning(second) == READ_AGAIN
    # The page is held again from the new read.
    fetch.invoke({"url": page["url"], "start": split(second)[4]})
    assert len(rsps.calls) == 2


def test_only_the_last_few_pages_are_held(rsps):
    text = PAGES["wiki"]["markdown"]
    for _ in range(web_fetch.HELD_PAGES + 2):
        serve(rsps, text)
    fetch = tool()
    urls = [f"https://example.com/{n}" for n in range(web_fetch.HELD_PAGES + 1)]

    firsts = [fetch.invoke({"url": url}) for url in urls]
    assert len(fetch._held) == web_fetch.HELD_PAGES
    sent = len(rsps.calls)

    # The newest pages are still held, the oldest is not.
    fetch.invoke({"url": urls[-1], "start": split(firsts[-1])[4]})
    assert len(rsps.calls) == sent
    second = fetch.invoke({"url": urls[0], "start": split(firsts[0])[4]})
    assert len(rsps.calls) == sent + 1
    assert split(second)[0] == text[split(second)[1] : split(second)[2]]
    assert len(fetch._held) == web_fetch.HELD_PAGES


def test_a_page_that_is_being_read_is_not_the_one_dropped(rsps):
    text = PAGES["wiki"]["markdown"]
    for _ in range(web_fetch.HELD_PAGES + 1):
        serve(rsps, text)
    fetch = tool()
    urls = [f"https://example.com/{n}" for n in range(web_fetch.HELD_PAGES + 1)]

    first = fetch.invoke({"url": urls[0]})
    for url in urls[1:-1]:
        fetch.invoke({"url": url})
    second = fetch.invoke({"url": urls[0], "start": split(first)[4]})
    fetch.invoke({"url": urls[-1]})  # one page too many: the second url goes, not the first
    sent = len(rsps.calls)

    fetch.invoke({"url": urls[0], "start": split(second)[4]})

    assert len(rsps.calls) == sent == web_fetch.HELD_PAGES + 1
    assert fetch._held.get((urls[1], "markdown")) is None


def test_each_format_of_a_page_is_held_on_its_own(rsps):
    page = PAGES["wiki"]
    text = page["markdown"]
    plain = "PLAIN TEXT\n" + text
    serve(rsps, text, html2text=plain)
    serve(rsps, text, html2text=plain)
    fetch = tool()

    fetch.invoke({"url": page["url"]})
    as_text = read_all(fetch, page["url"], format="text")

    assert "".join(as_text) == plain
    assert len(rsps.calls) == 2


def test_two_tools_share_no_pages(rsps):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    serve(rsps, page["markdown"])

    first = tool().invoke({"url": page["url"]})
    tool().invoke({"url": page["url"], "start": split(first)[4]})

    assert len(rsps.calls) == 2


def test_a_copied_tool_starts_with_no_pages(rsps):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    fetch = tool()
    fetch.invoke({"url": page["url"]})

    copied = copy.deepcopy(fetch)

    assert len(fetch._held) == 1 and len(copied._held) == 0


@pytest.mark.parametrize("settings", [{}, {"format": "markdown"}, {"format": "html"}])
def test_a_tool_can_be_pickled_and_starts_with_no_pages(rsps, settings):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"], page_html=page["markdown"])
    fetch = tool(**settings)
    fetch.invoke({"url": page["url"]})

    back = pickle.loads(pickle.dumps(fetch))

    assert len(fetch._held) == 1 and len(back._held) == 0
    assert back.args_schema is fetch.args_schema and back.format == fetch.format
    assert list(back.args) == list(fetch.args)


def test_a_short_page_is_not_held(rsps):
    serve(rsps, PAGES["short"]["markdown"])
    fetch = tool()

    fetch.invoke({"url": PAGES["short"]["url"]})

    assert len(fetch._held) == 0


# ---- a start that cannot be served ----


def test_a_negative_start_is_refused_before_any_request(rsps):
    reply = tool().invoke({"url": "https://example.com", "start": -5})

    assert reply == 'start must be 0 or more. Got "-5".'
    assert len(rsps.calls) == 0


def test_a_negative_start_names_the_length_of_a_page_that_is_held(rsps):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    fetch = tool()
    fetch.invoke({"url": page["url"]})

    reply = fetch.invoke({"url": page["url"], "start": -5})

    assert reply == (
        f"start must be 0 or more: {page['url']} is 110000 characters long. Got \"-5\"."
    )
    assert len(rsps.calls) == 1


@pytest.mark.parametrize("start", [110000, 110001, 9999999])
def test_a_start_past_the_end_is_refused_with_the_page_length(rsps, start):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    fetch = tool()
    fetch.invoke({"url": page["url"]})

    reply = fetch.invoke({"url": page["url"], "start": start})

    assert reply == (
        f"start must be a number from 0 to 109999: {page['url']} is 110000 characters "
        f'long. Got "{start}".'
    )
    assert len(rsps.calls) == 1


def test_a_start_past_the_end_of_a_short_page_is_refused(rsps):
    page = PAGES["short"]
    serve(rsps, page["markdown"])

    reply = tool().invoke({"url": page["url"], "start": 40000})

    # The page was not held, so it was read for this call, and the reply says so.
    assert reply == (
        "start must be a number from 0 to 155: the page was read again, and "
        'https://example.com is now 156 characters long. Got "40000".'
    )


def test_no_start_and_start_zero_read_from_the_top(rsps):
    text = PAGES["short"]["markdown"]
    for _ in range(3):
        serve(rsps, text)
    fetch = tool()

    assert fetch.invoke({"url": "https://example.com", "start": 0}) == text
    assert fetch.invoke({"url": "https://example.com", "start": None}) == text
    assert fetch.invoke({"url": "https://example.com"}) == text


# ---- the page source is a developer's choice ----


def test_the_model_is_offered_markdown_and_text_only():
    fetch = tool()
    schema = json.dumps(fetch.tool_call_schema.model_json_schema())

    assert list(fetch.get_input_schema().model_fields) == ["url", "format", "start"]
    assert '"markdown"' in schema and '"text"' in schema
    assert "html" not in schema.lower()
    assert "html" not in json.dumps(fetch.args).lower()
    assert "max_chars" not in schema and "timeout" not in schema


def test_html_asked_for_by_the_model_is_refused_before_any_request(rsps):
    with pytest.raises(ValidationError, match="markdown"):
        tool().invoke({"url": "https://example.com", "format": "html"})

    assert len(rsps.calls) == 0


def test_a_developer_can_still_set_html(rsps):
    page = PAGES["short"]
    serve(rsps, page["markdown"], page_html=page["page_html"])
    fetch = tool(format="html")

    assert fetch.invoke({"url": page["url"]}) == page["page_html"]


@pytest.mark.parametrize("format", ["markdown", "text", "html"])
def test_a_format_set_by_the_developer_leaves_the_model_no_choice(rsps, format):
    fetch = tool(format=format)
    schema = json.dumps(fetch.tool_call_schema.model_json_schema())

    assert list(fetch.get_input_schema().model_fields) == ["url", "start"]
    assert '"format"' not in schema and "html" not in schema.lower()


@pytest.mark.parametrize("asked", ["markdown", "html", "json", 5])
def test_another_format_in_the_input_is_refused_in_a_plain_sentence(rsps, asked):
    reply = tool(format="text").invoke({"url": "https://example.com", "format": asked})

    assert reply == (
        'This tool always returns "text": the format cannot be changed in the input. '
        f'Got "{asked}".'
    )
    assert len(rsps.calls) == 0


@pytest.mark.parametrize("format", ["markdown", "text", "html"])
def test_the_set_format_in_the_input_is_accepted(rsps, format):
    page = PAGES["short"]
    serve(rsps, page["markdown"], html2text=page["html2text"], page_html=page["page_html"])
    field = {"markdown": "markdown", "text": "html2text", "html": "page_html"}[format]

    fetch = tool(format=format)

    assert fetch.invoke({"url": page["url"], "format": format}) == page[field]
    assert fetch.invoke({"url": page["url"], "format": None}) == page[field]


def test_a_format_that_does_not_exist_is_refused_before_any_request(rsps):
    with pytest.raises(ValidationError, match="markdown"):
        tool().invoke({"url": "https://example.com", "format": "json"})

    assert len(rsps.calls) == 0


def test_a_subclass_that_sets_the_format_leaves_the_model_no_choice(rsps):
    class SourceFetch(BrightDataWebFetch):
        format: web_fetch.PageFormat = "html"

    page = PAGES["short"]
    serve(rsps, page["markdown"], page_html=page["page_html"])
    fetch = SourceFetch(bright_data_api_key=KEY)

    assert list(fetch.get_input_schema().model_fields) == ["url", "start"]
    assert fetch.invoke({"url": page["url"]}) == page["page_html"]
    assert fetch.invoke({"url": page["url"], "format": "text"}).startswith(
        'This tool always returns "html"'
    )
    assert len(rsps.calls) == 1


def test_a_format_assigned_after_creation_does_not_change_what_the_model_is_offered(rsps):
    # The documented limit: the input schema is chosen when the tool is created.
    page = PAGES["short"]
    serve(rsps, page["markdown"], html2text=page["html2text"], page_html=page["page_html"])
    fetch = tool()

    fetch.format = "html"

    assert list(fetch.get_input_schema().model_fields) == ["url", "format", "start"]
    assert fetch.invoke({"url": page["url"]}) == page["page_html"]
    assert fetch.invoke({"url": page["url"], "format": "text"}) == page["html2text"]


def test_html_set_by_the_developer_comes_in_parts_too(rsps):
    source = "<html>\n" + PAGES["wiki"]["markdown"] + "\n</html>"
    serve(rsps, "short", page_html=source)
    fetch = tool(format="html")

    parts = read_all(fetch, "https://example.com")

    assert "".join(parts) == source and len(parts) == 3
    assert len(rsps.calls) == 1


def test_max_chars_must_be_above_zero():
    for bad in (0, -1):
        with pytest.raises(ValidationError):
            tool(max_chars=bad)


@pytest.mark.parametrize("bad", [0, -5])
def test_a_max_chars_assigned_later_that_cannot_work_is_refused_not_looped(rsps, bad):
    serve(rsps, PAGES["wiki"]["markdown"])
    assigned = tool()
    assigned.max_chars = bad
    copied = tool().model_copy(update={"max_chars": bad})

    for fetch in (assigned, copied):
        with pytest.raises(ValueError, match="max_chars must be above 0"):
            fetch.invoke({"url": "https://example.com"})
    assert len(rsps.calls) == 0


# ---- the API key stays out of every reply ----


def test_the_api_key_is_in_no_reply_and_no_error(rsps):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    rsps.add(responses.POST, SCRAPE_URL, body="Invalid credentials", status=401)
    rsps.add(
        responses.POST,
        SCRAPE_URL,
        json=[{"input": {"url": "x"}, "error": "dead page", "error_code": "dead_page"}],
    )
    fetch = tool()

    replies = [fetch.invoke({"url": page["url"]})]
    assert rsps.calls[0].request.headers["Authorization"] == f"Bearer {KEY}"
    replies.append(fetch.invoke({"url": page["url"], "start": split(replies[0])[4]}))
    replies.append(fetch.invoke({"url": page["url"], "start": 999999}))
    replies.append(fetch.invoke({"url": page["url"], "start": -1}))
    replies.append(fetch.invoke({"url": "https://example.com/locked"}))
    replies.append(fetch.invoke({"url": "https://example.com/dead", "start": 5}))
    with pytest.raises(ValidationError) as refused:
        fetch.invoke({"url": page["url"], "format": "html"})
    replies.append(str(refused.value))

    assert "HTTP 401" in replies[4] and "dead_page" in replies[5]
    assert len(rsps.calls) == 3
    for reply in replies:
        assert KEY not in reply
    assert KEY not in repr(fetch) and KEY not in str(fetch.api_wrapper)


# ---- a part is never tiny because of one early line break ----


def test_a_short_first_line_before_a_very_long_one_does_not_make_a_tiny_part(rsps):
    text = "# Title\n" + "z" * 100000
    serve(rsps, text)

    parts = read_all(tool(), "https://example.com")

    assert [len(part) for part in parts] == [40000, 40000, 20008]
    assert "".join(parts) == text


def test_a_line_break_is_the_cut_only_in_the_later_half_of_a_part(rsps):
    early = "a" * 10 + "\n" + "b" * 200
    late = "a" * 30 + "\n" + "b" * 200
    serve(rsps, early)
    serve(rsps, late)

    first_of_early = split(tool(max_chars=50).invoke({"url": "https://example.com/early"}))[0]
    first_of_late = split(tool(max_chars=50).invoke({"url": "https://example.com/late"}))[0]

    assert first_of_early == early[:50]
    assert first_of_late == "a" * 30 + "\n"


# ---- a page that had to be read again says so ----

OLD = "".join(f"old {n:04d}\n" for n in range(200))
NEW = "BREAKING NEWS inserted paragraph at the top\n" + OLD
PAGE_URL = "https://example.com/p"


def test_a_part_of_a_page_that_expired_says_the_page_was_read_again(rsps):
    serve(rsps, OLD)
    serve(rsps, NEW)
    fetch = tool(max_chars=500)
    now = [0.0]
    fetch._held.clock = lambda: now[0]

    first = fetch.invoke({"url": PAGE_URL})
    now[0] = web_fetch.HELD_SECONDS + 1
    second = fetch.invoke({"url": PAGE_URL, "start": split(first)[4]})

    assert len(rsps.calls) == 2
    body, start, end, total, next_start = split(second)
    # The page changed, so the part is cut from the new page at the old place...
    assert total == len(NEW) and body == NEW[start:end]
    assert split(first)[0] + body != NEW[:end]
    # ...and the last line says so in plain words, and still gives the next start.
    assert warning(second) == READ_AGAIN
    assert second.endswith(
        f"[Page continues: this is characters {start} to {end} of {total}. {READ_AGAIN} "
        f"To read on, call again with the same url and start={end}.]"
    )
    # The next part comes from the page as it is held now, with no warning.
    third = fetch.invoke({"url": PAGE_URL, "start": next_start})
    assert warning(third) is None and len(rsps.calls) == 2


def test_a_part_of_a_page_that_was_pushed_out_says_the_page_was_read_again(rsps):
    for _ in range(web_fetch.HELD_PAGES + 2):
        serve(rsps, OLD)
    fetch = tool(max_chars=500)

    first = fetch.invoke({"url": PAGE_URL})
    for n in range(web_fetch.HELD_PAGES):
        fetch.invoke({"url": f"https://example.com/other/{n}"})
    second = fetch.invoke({"url": PAGE_URL, "start": split(first)[4]})

    assert warning(second) == READ_AGAIN
    assert len(rsps.calls) == web_fetch.HELD_PAGES + 2


def test_a_first_call_with_a_start_says_the_page_was_read_for_it(rsps):
    serve(rsps, OLD)

    reply = tool(max_chars=500).invoke({"url": PAGE_URL, "start": 900})

    assert warning(reply) == READ_AGAIN and split(reply)[0] == OLD[900:1395]


def test_the_last_part_of_a_page_read_again_says_so_too(rsps):
    serve(rsps, OLD)

    reply = tool(max_chars=500).invoke({"url": PAGE_URL, "start": len(OLD) - 9})

    assert reply == (
        f"old 0199\n\n\n[End of page: this is characters {len(OLD) - 9} to {len(OLD)} of "
        f"{len(OLD)}. {READ_AGAIN} The page is complete.]"
    )


def test_a_whole_page_with_no_limit_and_a_start_says_the_page_was_read_again(rsps):
    serve(rsps, OLD)
    serve(rsps, OLD)
    fetch = tool(max_chars=None)

    fetch.invoke({"url": PAGE_URL})
    reply = fetch.invoke({"url": PAGE_URL, "start": 900})

    assert warning(reply) == READ_AGAIN and split(reply)[0] == OLD[900:]
    assert len(rsps.calls) == 2


def test_a_start_past_the_end_after_a_new_read_says_so_and_gives_the_new_length(rsps):
    serve(rsps, OLD)
    serve(rsps, "short now")
    fetch = tool(max_chars=500)
    now = [0.0]
    fetch._held.clock = lambda: now[0]

    first = fetch.invoke({"url": PAGE_URL})
    now[0] = web_fetch.HELD_SECONDS + 1
    reply = fetch.invoke({"url": PAGE_URL, "start": split(first)[4]})

    assert reply == (
        "start must be a number from 0 to 8: the page was read again, and "
        f'{PAGE_URL} is now 9 characters long. Got "{split(first)[4]}".'
    )


def test_a_page_that_changed_on_a_read_from_the_top_warns_the_reader_of_the_old_one(rsps):
    serve(rsps, OLD)
    serve(rsps, NEW)
    fetch = tool(max_chars=500)

    first = fetch.invoke({"url": PAGE_URL})
    fetch.invoke({"url": PAGE_URL})  # someone reads the page from the top: it has changed
    second = fetch.invoke({"url": PAGE_URL, "start": split(first)[4]})

    assert len(rsps.calls) == 2
    assert warning(second) == CHANGED
    assert split(second)[0] == NEW[split(second)[1] : split(second)[2]]


def test_a_page_that_became_short_on_a_read_from_the_top_is_read_again(rsps):
    serve(rsps, OLD)
    serve(rsps, "short now")
    serve(rsps, "short now")
    fetch = tool(max_chars=500)

    first = fetch.invoke({"url": PAGE_URL})
    fetch.invoke({"url": PAGE_URL})
    reply = fetch.invoke({"url": PAGE_URL, "start": split(first)[4]})

    assert reply.startswith("start must be a number from 0 to 8: the page was read again, and ")
    assert len(rsps.calls) == 3


def test_the_same_page_read_from_the_top_again_gives_no_warning(rsps):
    serve(rsps, OLD)
    serve(rsps, OLD)
    fetch = tool(max_chars=500)

    first = fetch.invoke({"url": PAGE_URL})
    fetch.invoke({"url": PAGE_URL})
    second = fetch.invoke({"url": PAGE_URL, "start": split(first)[4]})

    assert warning(second) is None
    assert split(first)[0] + split(second)[0] == OLD[: split(second)[2]]


def test_a_failed_read_from_the_top_leaves_the_held_page(rsps):
    serve(rsps, OLD)
    rsps.add(responses.POST, SCRAPE_URL, body="nope", status=500)
    fetch = tool(max_chars=500)

    first = fetch.invoke({"url": PAGE_URL})
    assert "HTTP 500" in fetch.invoke({"url": PAGE_URL})
    second = fetch.invoke({"url": PAGE_URL, "start": split(first)[4]})

    assert warning(second) is None
    assert split(first)[0] + split(second)[0] == OLD[: split(second)[2]]


def test_the_url_fragment_does_not_make_another_page(rsps):
    serve(rsps, OLD)
    fetch = tool(max_chars=500)

    first = fetch.invoke({"url": PAGE_URL + "#history"})
    second = fetch.invoke({"url": PAGE_URL, "start": split(first)[4]})
    third = fetch.invoke({"url": PAGE_URL + "#other", "start": split(second)[4]})

    assert len(rsps.calls) == 1
    assert warning(second) is None and warning(third) is None
    assert "".join(split(reply)[0] for reply in (first, second, third)) == OLD[: split(third)[2]]
    # The url is sent to Bright Data as it was given.
    assert json.loads(rsps.calls[0].request.body)[0]["url"] == PAGE_URL + "#history"


@pytest.mark.parametrize("other", [PAGE_URL + "/", "https://EXAMPLE.com/p", PAGE_URL + "?a=1"])
def test_a_url_spelled_another_way_is_another_page_and_the_reply_says_it_was_read(rsps, other):
    # A trailing slash or a query can be a different page, so only the fragment is ignored.
    serve(rsps, OLD)
    serve(rsps, NEW)
    fetch = tool(max_chars=500)

    first = fetch.invoke({"url": PAGE_URL})
    second = fetch.invoke({"url": other, "start": split(first)[4]})

    assert len(rsps.calls) == 2
    assert warning(second) == READ_AGAIN


# ---- a page that holds a line like ours ----


def test_a_page_with_a_lookalike_line_still_ends_with_the_real_one(rsps):
    fake = (
        "[Page continues: this is characters 0 to 31 of 900. To read on, call again "
        "with the same url and start=700.]"
    )
    text = "x" * 30 + "\n\n" + fake + "\n" + "y\n" * 400
    serve(rsps, text)
    fetch = tool(max_chars=len("x" * 30 + "\n\n" + fake))  # the first part ends with the fake line

    reply = fetch.invoke({"url": "https://example.com"})

    body, start, end, total, next_start = split(reply)
    assert body == "x" * 30 + "\n\n" + fake
    last = reply.splitlines()[-1]
    assert last == (
        f"[Page continues: this is characters 0 to {end} of {len(text)}. To read on, "
        f"call again with the same url and start={end}.]"
    )
    assert next_start == end == len(body) != 700
    assert "".join(read_all(fetch, "https://example.com")) == text


def test_a_short_page_that_ends_with_a_lookalike_line_is_returned_as_it_is(rsps):
    fake = "[End of page: this is characters 0 to 10 of 10. The page is complete.]"
    text = "intro text\n" * 10 + "\n\n" + fake
    serve(rsps, text)

    assert tool().invoke({"url": "https://example.com"}) == text


# ---- characters outside the basic plane ----


@pytest.mark.parametrize("max_chars", [1, 2, 3, 7, 50])
@pytest.mark.parametrize(
    "text",
    [
        "\U0001f468\u200d\U0001f469\u200d\U0001f467 e\u0301 \U0001f1ee\U0001f1f1 \u05e9\u05dc\n"
        * 40,
        "\U0001f600e\u0301" * 200,
    ],
    ids=["emoji lines", "emoji with no line break"],
)
def test_emoji_and_combining_marks_across_a_cut_rebuild_the_page(rsps, text, max_chars):
    serve(rsps, text)

    parts = read_all(tool(max_chars=max_chars), "https://example.com")

    assert "".join(parts) == text
    assert b"".join(part.encode("utf-8") for part in parts) == text.encode("utf-8")
    assert all(0 < len(part) <= max_chars for part in parts)


# ---- the held pages: threads, copies, memory ----


def test_two_threads_read_the_parts_of_one_page(rsps):
    text = "".join(f"row {n:06d}\n" for n in range(3000))
    for _ in range(4):
        serve(rsps, text)
    fetch = tool(max_chars=700)
    results, errors = [], []

    def reader():
        try:
            results.append("".join(read_all(fetch, PAGE_URL)))
        except BaseException as error:  # an assert in a thread must fail the test
            errors.append(error)

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert results == [text] * 4
    # One request for each read from the top, none for the parts.
    assert len(rsps.calls) == 4
    assert len(fetch._held) == 1


def test_model_copy_gives_the_copy_its_own_pages(rsps):
    page = PAGES["wiki"]
    serve(rsps, page["markdown"])
    serve(rsps, page["markdown"])
    fetch = tool()
    first = fetch.invoke({"url": page["url"]})

    copies = [fetch.model_copy(), fetch.model_copy(update={"max_chars": 5000}), copy.copy(fetch)]

    for copied in copies:
        assert copied._held is not fetch._held and len(copied._held) == 0
    assert len(fetch._held) == 1
    # A page the copy reads is not seen by the first tool, and the other way round.
    copies[0].invoke({"url": "https://example.com/other"})
    assert len(fetch._held) == 1 and len(copies[0]._held) == 1
    assert fetch._held.get(("https://example.com/other", "markdown")) is None
    fetch.invoke({"url": page["url"], "start": split(first)[4]})
    assert len(rsps.calls) == 2


def test_a_page_held_too_long_is_dropped_when_any_page_is_read(rsps):
    serve(rsps, PAGES["wiki"]["markdown"])
    serve(rsps, PAGES["short"]["markdown"])
    fetch = tool()
    now = [0.0]
    fetch._held.clock = lambda: now[0]
    fetch.invoke({"url": PAGES["wiki"]["url"]})
    assert len(fetch._held) == 1

    now[0] = web_fetch.HELD_SECONDS + 1
    fetch.invoke({"url": "https://example.com/another-page"})

    assert len(fetch._held) == 0
