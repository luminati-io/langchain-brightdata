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
import re
import sys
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

CONTINUES = re.compile(
    r"\n\n\[Page continues: this is characters ([\d,]+) to ([\d,]+) of ([\d,]+)\. "
    r"To read on, call again with the same url and start=(\d+)\.\]\Z"
)
ENDS = re.compile(
    r"\n\n\[End of page: this is characters ([\d,]+) to ([\d,]+) of ([\d,]+)\. "
    r"The page is complete\.\]\Z"
)


def number(text):
    return int(text.replace(",", ""))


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
    start, end, total = (number(found.group(n)) for n in (1, 2, 3))
    body = reply[: end - start]
    assert reply[end - start :] == found.group(0)
    return body, start, end, total, int(more.group(4)) if more else None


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
        f"\n\n[Page continues: this is characters 0 to {end:,} of 110,000. "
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
        f"\n\n[End of page: this is characters {start:,} to 110,000 of 110,000. "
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
        f"start must be 0 or more: {page['url']} is 110,000 characters long. Got \"-5\"."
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
        f"start must be a number from 0 to 109,999: {page['url']} is 110,000 characters "
        f'long. Got "{start}".'
    )
    assert len(rsps.calls) == 1


def test_a_start_past_the_end_of_a_short_page_is_refused(rsps):
    page = PAGES["short"]
    serve(rsps, page["markdown"])

    reply = tool().invoke({"url": page["url"], "start": 40000})

    assert reply == (
        'start must be a number from 0 to 155: https://example.com is 156 characters long. '
        'Got "40000".'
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


def test_a_format_set_by_the_developer_is_not_changed_by_the_input(rsps):
    page = PAGES["short"]
    serve(rsps, page["markdown"], html2text=page["html2text"])

    reply = tool(format="text").invoke({"url": page["url"], "format": "markdown"})

    assert reply == page["html2text"]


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
