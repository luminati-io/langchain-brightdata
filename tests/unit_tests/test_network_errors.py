"""A connection that breaks reaches the agent as a plain sentence, never as Python's text.

Seen live on 2026-12-06: BrightDataWebFetch read https://example.com, and 13.4 seconds in
the connection was reset by the remote end (Windows error 10054). The agent got this as
the tool's reply:

    ('Connection aborted.', ConnectionResetError(10054, 'An existing connection was
    forcibly closed by the remote host', None, 10054, None))

Bright Data's job list showed that read ended "ready" with 1 record: the page was read
and billed, and the answer was lost on the way back.

A request that never left this machine is told apart: no connection was made, or a
certificate was refused in the TLS handshake. Nothing was sent, so nothing was billed.
requests and urllib3 make those errors themselves below, with only the call that opens a
connection and the TLS handshake replaced. The other errors are built the way requests and
urllib3 raise them. The text of each holds what must never reach the agent: Python's
words, the error code, a key or a customer id. No request leaves this machine.

For the request WebFetch sends again after a 502, requests, urllib3 and http.client run
whole, over stand-in connections that keep each request sent on them: the tests count the
requests really sent.
"""

import functools
import io
import socket
import ssl
from unittest import mock

import pytest
import requests
import responses
import urllib3.exceptions
from langchain_core.tools import ToolException
from urllib3.exceptions import (
    ConnectTimeoutError,
    MaxRetryError,
    NewConnectionError,
    ProtocolError,
    ReadTimeoutError,
)
from urllib3.exceptions import ProxyError as UrllibProxyError
from urllib3.exceptions import SSLError as TLSError

from langchain_brightdata import (
    BrightDataRunScraper,
    BrightDataSearchScrapers,
    BrightDataSERP,
    BrightDataWebFetch,
    _utilities,
)

SCRAPE = "https://api.brightdata.com/datasets/v3/scrape"
REQUEST = "https://api.brightdata.com/request"
ZONE = "https://api.brightdata.com/zone"
FULL_CATALOGUE = "https://docs.brightdata.com/scrapers-full.json"
SHORT_LIST = "https://docs.brightdata.com/scrapers.json"
PAGE = "https://example.com"
KEYWORD = "gd_l7q7dkf244hwjntr0/discover_by_keyword"
CABLE = {"keyword": "usb c cable"}
# The arguments of the error Windows raised live: errno, text, file name, Windows error.
RESET_BY_PEER = (
    10054,
    "An existing connection was forcibly closed by the remote host",
    None,
    10054,
    None,
)
# How urllib3 names the connection a request went out on, at the start of its errors.
POOL = "HTTPSConnectionPool(host='api.brightdata.com', port=443)"
# Words that are Python's, not the tool's. None may be in a reply.
PYTHON_TEXT = ("Connection aborted", "Error(", "Traceback", "(10054", "HTTPSConnectionPool")
# The fake key of tests/conftest.py, the word before it in a header, and a customer id.
SECRETS = ("test-key", "Bearer", "hl_0123abcd")


def reset():
    """The live failure: the connection was reset while the reply was awaited."""
    return requests.exceptions.ConnectionError(
        ProtocolError("Connection aborted.", ConnectionResetError(*RESET_BY_PEER))
    )


def cut_off():
    """The connection was reset while the reply was arriving."""
    return requests.exceptions.ChunkedEncodingError(
        ProtocolError(
            f"Connection broken: {ConnectionResetError(*RESET_BY_PEER)!r}",
            ConnectionResetError(*RESET_BY_PEER),
        )
    )


def tls_failed():
    """The secure connection failed. urllib3's text names the address it was sent to."""
    return requests.exceptions.SSLError(
        MaxRetryError(
            POOL,
            "/request?customer=hl_0123abcd",
            TLSError(ssl.SSLEOFError(8, "EOF occurred in violation of protocol (_ssl.c:1006)")),
        )
    )


def proxy_failed():
    """A proxy on the way failed. Its text holds a customer id and a key."""
    return requests.exceptions.ProxyError(
        MaxRetryError(
            POOL,
            "https://api.brightdata.com/request",
            OSError("Tunnel failed for brd-customer-hl_0123abcd, Authorization: Bearer test-key"),
        )
    )


def stalled():
    """The reply started, then stopped: requests raises a ConnectionError, not a Timeout."""
    return requests.exceptions.ConnectionError(
        ReadTimeoutError(POOL, "/request", "Read timed out. (read timeout=120)")
    )


def undecodable():
    """The reply arrived, but its gzip could not be unpacked."""
    return requests.exceptions.ContentDecodingError(
        ProtocolError(
            "Received response with content-encoding: gzip, but failed to decode it.",
            ValueError("Error -3 while decompressing data: incorrect header check"),
        )
    )


def timed_out():
    """No reply came in time, after the request was sent."""
    return requests.exceptions.ReadTimeout(
        ReadTimeoutError(POOL, "/request", "Read timed out. (read timeout=120)")
    )


# The failures every changed path is pinned with, and what the reply calls each. Each can
# come after the request was sent.
BROKE = {
    "reset": (reset, "the connection to Bright Data was closed before the reply arrived"),
    "cut off": (
        cut_off,
        "the connection to Bright Data was closed while the reply was arriving",
    ),
    "TLS failed": (tls_failed, "the secure connection to Bright Data failed"),
}
NAME = {
    "reset": "ConnectionError",
    "cut off": "ChunkedEncodingError",
    "TLS failed": "SSLError",
}


class Opened:
    """Stands in for a connection that was opened: it takes what is sent and answers
    `reply`. No socket is opened."""

    def __init__(self, reply=b""):
        self.reply = reply

    def sendall(self, data):
        pass

    def makefile(self, mode):
        return io.BytesIO(self.reply)

    def settimeout(self, value):
        pass

    def setsockopt(self, *args):
        pass

    def close(self):
        pass


def unverified():
    """What ssl raises in the TLS handshake for a certificate it cannot verify."""
    return ssl.SSLCertVerificationError(
        1,
        "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: unable to get local "
        "issuer certificate (_ssl.c:1006)",
    )


PROXY = "http://proxy.example:3128"
REFUSED = "No connection could be made because the target machine actively refused it"
# What the call that opens a connection does for each kind (raise, or open one), and the
# proxy the request goes through, if any. Every TLS handshake refuses the certificate.
OPENS = {
    "unresolved": (lambda: socket.gaierror(11001, "getaddrinfo failed"), None),
    "refused": (lambda: ConnectionRefusedError(10061, REFUSED), None),
    "timed out": (lambda: socket.timeout("timed out"), None),
    "proxy unreachable": (lambda: ConnectionRefusedError(10061, REFUSED), PROXY),
    "certificate refused": (Opened, None),
    # The proxy answers the CONNECT that would open the tunnel to Bright Data with a 403.
    "tunnel refused": (lambda: Opened(b"HTTP/1.1 403 Forbidden\r\n\r\n"), PROXY),
}
NETWORK = "check the network connection"
CERTIFICATES = "check the certificates this machine trusts"
# Each way the request is not sent, and what a reply calls it, with where the request went
# and without it, the class name of the error, and what to check before trying again.
UNSENT = {
    "unresolved": (
        "no connection to Bright Data could be made",
        "no connection could be made",
        "ConnectionError",
        NETWORK,
    ),
    "refused": (
        "no connection to Bright Data could be made",
        "no connection could be made",
        "ConnectionError",
        NETWORK,
    ),
    "timed out": (
        "no connection to Bright Data could be made in {seconds} seconds",
        "no connection could be made in {seconds} seconds",
        "ConnectTimeout",
        NETWORK,
    ),
    "proxy unreachable": (
        "no connection to the proxy between this machine and Bright Data could be made",
        "no connection to the proxy could be made",
        "ProxyError",
        NETWORK,
    ),
    "certificate refused": (
        "a certificate could not be verified",
        "a certificate could not be verified",
        "SSLError",
        CERTIFICATES,
    ),
}


def made_by_requests(kind):
    """The error requests raises, made by requests and urllib3 themselves. Only the call
    that opens a connection and the TLS handshake are replaced, so no socket is opened.
    Called before a RequestsMock starts: it would take the request instead."""
    opens, proxy = OPENS[kind]
    session = requests.Session()
    # A proxy set for this machine would turn each of these into a ProxyError.
    session.trust_env = False
    proxies = {"https": proxy} if proxy else None
    # A list: an error in it is raised, anything else is returned.
    with mock.patch("urllib3.util.connection.create_connection", side_effect=[opens()]):
        with mock.patch.object(ssl.SSLContext, "wrap_socket", side_effect=unverified()):
            try:
                session.post(REQUEST, timeout=120, proxies=proxies)
            except requests.exceptions.RequestException as error:
                return error
    raise AssertionError("requests raised no error")


def unsent(kind, seconds):
    """What a reply calls the request that was not sent, the class of the error, and what
    to check before trying again."""
    words, _, name, check = UNSENT[kind]
    return words.format(seconds=seconds), name, check


# Every failure that can come after the request was sent, but no timeout: a zone whose
# creation timed out is waited for, as Bright Data goes on making it.
AFTER_SENDING = {
    **{name: make for name, (make, _) in BROKE.items()},
    "proxy failed": proxy_failed,
    "stalled": stalled,
    "undecodable": undecodable,
}
# Every failure, for the test that no reply holds Python's text.
EVERY = {
    **AFTER_SENDING,
    **{kind: functools.partial(made_by_requests, kind) for kind in OPENS},
}


@pytest.fixture
def rsps():
    with responses.RequestsMock(assert_all_requests_are_fired=True) as mock_requests:
        yield mock_requests


@pytest.fixture
def waits(monkeypatch):
    """Records every wait instead of sleeping."""
    seen = []
    monkeypatch.setattr(_utilities.time, "sleep", seen.append)
    return seen


@pytest.mark.parametrize("failure", EVERY)
def test_the_errors_here_hold_what_must_not_reach_the_agent(failure):
    # Without this, a reply that repeats an error's text could pass the checks below.
    text = str(EVERY[failure]())

    assert [words for words in PYTHON_TEXT + SECRETS if words in text], text


def test_the_live_error_is_built_as_requests_raised_it():
    assert str(reset()).startswith("('Connection aborted.', ConnectionResetError(10054, ")


# urllib3 2 has its own error for a name that does not resolve. urllib3 1.26, which
# Python 3.9 can get, raises its parent, NewConnectionError, for it.
NOT_RESOLVED = getattr(urllib3.exceptions, "NameResolutionError", NewConnectionError)


@pytest.mark.parametrize(
    "kind, raised, reason",
    [
        ("unresolved", requests.exceptions.ConnectionError, NOT_RESOLVED),
        ("refused", requests.exceptions.ConnectionError, NewConnectionError),
        ("timed out", requests.exceptions.ConnectTimeout, ConnectTimeoutError),
        ("proxy unreachable", requests.exceptions.ProxyError, NewConnectionError),
        ("certificate refused", requests.exceptions.SSLError, ssl.SSLCertVerificationError),
    ],
)
def test_requests_raises_these_when_the_request_is_not_sent(kind, raised, reason):
    error = made_by_requests(kind)

    inside = error.args[0].reason
    if kind == "proxy unreachable":
        assert type(inside) is UrllibProxyError
        inside = inside.original_error
    if kind == "certificate refused":
        assert type(inside) is TLSError
        inside = inside.args[0]
    assert type(error) is raised and type(inside) is reason
    assert _utilities._not_sent(error)
    # A certificate is refused on a connection that was made.
    assert _utilities._no_connection(error) is (kind != "certificate refused")


@pytest.mark.parametrize("failure", [*AFTER_SENDING.values(), timed_out])
def test_an_error_that_can_come_after_the_request_was_sent_is_not_called_unsent(failure):
    assert not _utilities._not_sent(failure())


def test_a_proxy_that_refuses_the_tunnel_gets_the_words_of_a_proxy_that_failed():
    # Nothing reached Bright Data. Only the text of the error tells it from a proxy that
    # failed after the request was sent, so the words hold for both and billing keeps
    # "may". Never "the connection to Bright Data was closed": none was made.
    error = made_by_requests("tunnel refused")

    assert type(error) is requests.exceptions.ProxyError
    assert not _utilities._not_sent(error)
    assert _utilities._network_failure(error) == (
        "the proxy between this machine and Bright Data failed"
    )


def chain(error):
    """`error` and every error behind it: __cause__ and __context__, all the way down."""
    found, todo = [], [error]
    while todo:
        link = todo.pop()
        if link is not None and all(link is not seen for seen in found):
            found.append(link)
            todo += [link.__cause__, link.__context__]
    return found


# BrightDataWebFetch: the request that reads the page. No job id is known at that point:
# the Fetch API sends it in the reply that was lost.

FETCH_LOST = (
    "Could not read https://example.com: {what}. Bright Data may already have read the page "
    "and billed for it, and its job id is not known: reading the page again starts a new "
    "paid read. [{name}]"
)


def test_the_reset_seen_live_reaches_the_agent_as_a_plain_sentence(rsps):
    rsps.add(responses.POST, SCRAPE, body=reset())

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == (
        "Could not read https://example.com: the connection to Bright Data was closed before "
        "the reply arrived. Bright Data may already have read the page and billed for it, and "
        "its job id is not known: reading the page again starts a new paid read. "
        "[ConnectionError]"
    )


@pytest.mark.parametrize("broke", BROKE)
def test_web_fetch_says_what_broke_and_that_the_read_may_be_billed(rsps, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, SCRAPE, body=make())

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == FETCH_LOST.format(what=what, name=NAME[broke])
    # The read is not sent again: a second one would be billed again.
    assert len(rsps.calls) == 1


@pytest.mark.parametrize("kind", UNSENT)
def test_web_fetch_that_sent_nothing_says_nothing_was_billed(kind):
    error = made_by_requests(kind)
    what, name, check = unsent(kind, 70)

    with responses.RequestsMock() as mocked:
        mocked.add(responses.POST, SCRAPE, body=error)
        result = BrightDataWebFetch().invoke({"url": PAGE})
        assert len(mocked.calls) == 1

    assert result == (
        f"Could not read https://example.com: {what}. Nothing was sent, so nothing was "
        f"billed: {check}, then read the page again. [{name}]"
    )


def test_a_developer_gets_the_same_sentence_and_no_requests_error_behind_it(rsps):
    # The requests error carries the request, and so the key in its headers.
    rsps.add(responses.POST, SCRAPE, body=reset())

    with pytest.raises(ToolException) as error:
        BrightDataWebFetch(handle_tool_error=False).invoke({"url": PAGE})

    assert str(error.value) == FETCH_LOST.format(what=BROKE["reset"][1], name="ConnectionError")
    assert not [link for link in chain(error.value) if isinstance(link, requests.RequestException)]


# BrightDataWebFetch: the request sent once more after a 502. It can start a paid read, as
# the first can, so its failure is reported, not only the 502. Its time limit is what was
# left of the call, so no number of seconds is given.

RETRY_FAILED = (
    "Could not read https://example.com after 2 tries (Bright Data replied to the first: "
    "HTTP 502: Bad Gateway): on the second, {what}. "
)
RETRY_LOST = RETRY_FAILED + (
    "Bright Data may already have read the page and billed for it, and its job id is not "
    "known: reading the page again starts a new paid read. [{name}]"
)
RETRY_NOT_SENT = RETRY_FAILED + (
    "The second try was not sent, so it was not billed: {check}, then read the page again. "
    "[{name}]"
)
# No 502 has been captured from the Fetch API: this one is made up, as in
# test_web_fetch_retry.py. Only its status matters to the tool.
BAD_GATEWAY = (
    b"HTTP/1.1 502 Bad Gateway\r\nContent-Type: text/plain\r\nContent-Length: 11\r\n"
    b"Connection: close\r\n\r\nBad Gateway"
)
READ = b'[{"markdown": "The page.", "input": {"url": "https://example.com"}}]'
PAGE_READ = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
    b"Connection: close\r\n\r\n%s" % (len(READ), READ)
)
# A proxy's answer to the CONNECT that opens the tunnel to Bright Data.
TUNNEL_OPEN = b"HTTP/1.1 200 Connection established\r\n\r\n"


class Clock:
    """Stands in for the time module of the package: a wait takes no real time."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(_utilities, "time", Clock())


class Line:
    """A connection that was opened. It keeps what is sent on it, and answers `replies`
    in turn: the bytes of a reply, or an error raised when the reply is read. No socket
    is opened."""

    def __init__(self, *replies, certificate_refused=False):
        self.replies = list(replies)
        self.certificate_refused = certificate_refused
        self.sent = []

    def sendall(self, data):
        self.sent.append(bytes(data))

    def makefile(self, mode):
        reply = self.replies.pop(0)
        return io.BytesIO(reply) if isinstance(reply, bytes) else Unreadable(reply)

    def settimeout(self, value):
        pass

    def setsockopt(self, *args):
        pass

    def close(self):
        pass

    def getpeercert(self, binary_form=False):
        # urllib3 1.26 turns off the name check of ssl and makes its own with this.
        return {"subjectAltName": (("DNS", "api.brightdata.com"),)}

    def version(self):
        return "TLSv1.3"


class Unreadable(io.BytesIO):
    """A reply that raises `error` when it is read."""

    def __init__(self, error):
        super().__init__()
        self.error = error

    def readline(self, *args):
        raise self.error

    def read(self, *args):
        raise self.error


# Settings that would send a request another way: through a proxy, or with other
# certificates.
NETWORK_SETTINGS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)


def read_after_a_502(monkeypatch, second, proxy=None):
    """Reads PAGE with requests, urllib3 and http.client running as they do live. Only the
    call that opens a connection and TLS are replaced: the handshake, and the loading of
    the certificates it would check (a second per connection on Windows). The first
    connection answers a 502; `second` makes the next one: an error raised while it is
    opened, or a Line. Returns the reply, and each request for a page that was really
    sent."""
    for name in NETWORK_SETTINGS:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    if proxy:
        monkeypatch.setenv("HTTPS_PROXY", proxy)
    else:
        # With no proxy setting at all, Windows uses the proxy set for the whole machine.
        monkeypatch.setenv("NO_PROXY", "*")
    first = Line(TUNNEL_OPEN, BAD_GATEWAY) if proxy else Line(BAD_GATEWAY)
    makers = [lambda: first, second]
    opened = []

    def open_connection(*args, **kwargs):
        made = makers.pop(0)()
        if isinstance(made, BaseException):
            raise made
        opened.append(made)
        return made

    def handshake(line, **kwargs):
        if line.certificate_refused:
            raise unverified()
        return line

    with mock.patch("urllib3.util.connection.create_connection", side_effect=open_connection):
        with mock.patch.object(ssl.SSLContext, "wrap_socket", side_effect=handshake):
            with mock.patch.object(ssl.SSLContext, "load_verify_locations"):
                reply = BrightDataWebFetch().invoke({"url": PAGE})
    assert makers == []
    sent = [data for line in opened for data in line.sent if data.startswith(b"POST ")]
    return reply, sent


def test_the_wire_carries_a_real_exchange(monkeypatch, clock):
    # The second connection answers the page: what the tests below fake is enough for
    # requests and urllib3 to read a reply.
    reply, sent = read_after_a_502(monkeypatch, lambda: Line(PAGE_READ))

    assert reply == "The page."
    assert len(sent) == 2
    assert all(data.startswith(b"POST /datasets/v3/scrape?") for data in sent)


@pytest.mark.parametrize("kind", UNSENT)
def test_a_retried_read_that_was_not_sent_was_not_billed(monkeypatch, clock, kind):
    opens, proxy = OPENS[kind]
    if kind == "certificate refused":
        opens = functools.partial(Line, certificate_refused=True)
    words, _, name, check = UNSENT[kind]

    reply, sent = read_after_a_502(monkeypatch, opens, proxy)

    what = words.replace("{seconds} seconds", "time")
    assert reply == RETRY_NOT_SENT.format(what=what, check=check, name=name)
    # Only the first request was sent.
    assert len(sent) == 1


@pytest.mark.parametrize(
    "failure, what, name",
    [
        # The live failure.
        (
            ConnectionResetError(*RESET_BY_PEER),
            "the connection to Bright Data was closed before the reply arrived",
            "ConnectionError",
        ),
        (socket.timeout("timed out"), "Bright Data sent no reply in time", "ReadTimeout"),
    ],
)
def test_a_retried_read_that_was_sent_and_broke_may_be_billed(
    monkeypatch, clock, failure, what, name
):
    reply, sent = read_after_a_502(monkeypatch, lambda: Line(failure))

    assert reply == RETRY_LOST.format(what=what, name=name)
    # The second request was sent; no third one is.
    assert len(sent) == 2


# Failures that can come after the second request was sent. The mock takes both requests.
SECOND_BROKE = {
    "cut off": (cut_off, BROKE["cut off"][1], "ChunkedEncodingError"),
    "TLS failed": (tls_failed, BROKE["TLS failed"][1], "SSLError"),
    "proxy failed": (
        proxy_failed,
        "the proxy between this machine and Bright Data failed",
        "ProxyError",
    ),
    "stalled": (stalled, "the connection to Bright Data failed", "ConnectionError"),
    "undecodable": (
        undecodable,
        "the reply from Bright Data arrived but could not be decoded",
        "ContentDecodingError",
    ),
}


@pytest.mark.parametrize("broke", SECOND_BROKE)
def test_a_retried_read_that_broke_otherwise_may_be_billed(rsps, clock, broke):
    make, what, name = SECOND_BROKE[broke]
    rsps.add(responses.POST, SCRAPE, body="Bad Gateway", status=502)
    rsps.add(responses.POST, SCRAPE, body=make())

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == RETRY_LOST.format(what=what, name=name)
    assert len(rsps.calls) == 2


def test_a_developer_gets_the_retry_sentence_and_no_requests_error_behind_it(rsps, clock):
    # The text of this failure holds the key and a customer id.
    rsps.add(responses.POST, SCRAPE, body="Bad Gateway", status=502)
    rsps.add(responses.POST, SCRAPE, body=proxy_failed())

    with pytest.raises(ToolException) as error:
        BrightDataWebFetch(handle_tool_error=False).invoke({"url": PAGE})

    links = chain(error.value)
    assert str(error.value) == RETRY_LOST.format(
        what="the proxy between this machine and Bright Data failed", name="ProxyError"
    )
    assert not [link for link in links if isinstance(link, requests.RequestException)]
    assert not [words for words in SECRETS for link in links if words in repr(link)]


# BrightDataSERP. The tool does not send a search again after its connection broke.

SEARCH_LOST = (
    'Google search for "pizza" failed {tries}: {what}. Bright Data may already have run the '
    "search and billed for it: searching again can bill a second time. [{name}]"
)
SEARCH_NOT_SENT = (
    'Google search for "pizza" failed {tries}: {what}. {sent}: {check}, then search again. '
    "[{name}]"
)
NOTHING_SENT = "Nothing was sent, so nothing was billed"
LAST_NOT_SENT = "The last try was not sent, so it was not billed"


@pytest.mark.parametrize("broke", BROKE)
def test_a_search_that_breaks_is_not_retried_and_may_be_billed(rsps, waits, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, REQUEST, body=make())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == SEARCH_LOST.format(tries="and was not retried", what=what, name=NAME[broke])
    assert len(rsps.calls) == 1
    assert waits == []


@pytest.mark.parametrize("kind", UNSENT)
def test_a_search_that_sent_nothing_says_nothing_was_billed(waits, kind):
    error = made_by_requests(kind)
    what, name, check = unsent(kind, 120)

    with responses.RequestsMock() as mocked:
        mocked.add(responses.POST, REQUEST, body=error)
        result = BrightDataSERP().invoke({"query": "pizza"})
        assert len(mocked.calls) == 1

    assert result == SEARCH_NOT_SENT.format(
        tries="and was not retried", what=what, sent=NOTHING_SENT, check=check, name=name
    )
    assert waits == []


@pytest.mark.parametrize("broke", BROKE)
def test_a_search_that_breaks_while_a_new_zone_starts_counts_every_try(rsps, waits, broke):
    # The account had no zone: the first search said so, and the zone was created.
    make, what = BROKE[broke]
    rsps.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
    rsps.add(responses.POST, ZONE, json={"zone": {"created": "2026-11-26"}}, status=200)
    rsps.add(responses.POST, REQUEST, body=make())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == SEARCH_LOST.format(tries="after 2 tries", what=what, name=NAME[broke])
    assert len(rsps.calls) == 3


@pytest.mark.parametrize("kind", UNSENT)
def test_a_search_that_sent_nothing_while_a_new_zone_starts_says_the_last_was_unsent(
    waits, kind
):
    error = made_by_requests(kind)
    what, name, check = unsent(kind, 120)

    with responses.RequestsMock() as mocked:
        mocked.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
        mocked.add(responses.POST, ZONE, json={"zone": {"created": "2026-11-26"}}, status=200)
        mocked.add(responses.POST, REQUEST, body=error)
        result = BrightDataSERP().invoke({"query": "pizza"})
        assert len(mocked.calls) == 3

    assert result == SEARCH_NOT_SENT.format(
        tries="after 2 tries", what=what, sent=LAST_NOT_SENT, check=check, name=name
    )


# The second try of a search whose first reply waiting can fix. Its message names that
# reply, then says what happened to the second try and what it costs.

CAPTCHA = {"status": 200, "body": "", "headers": {"x-brd-error": "google_captcha detected"}}
SECOND_TRY = (
    'Google search for "pizza" failed after 2 tries (Bright Data replied to the first: '
    "HTTP 200: google_captcha detected): on the second, {what}. {cost} [{name}]"
)
MAY_BILL = (
    "Bright Data may already have run the search and billed for it: searching again can "
    "bill a second time."
)


@pytest.mark.parametrize("broke", BROKE)
def test_a_second_try_that_breaks_names_the_first_reply_and_may_be_billed(rsps, waits, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, REQUEST, **CAPTCHA)
    rsps.add(responses.POST, REQUEST, body=make())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == SECOND_TRY.format(what=what, cost=MAY_BILL, name=NAME[broke])
    assert len(rsps.calls) == 2
    assert waits == [15]


def test_a_second_try_with_no_reply_in_time_may_be_billed_too(rsps, waits):
    rsps.add(responses.POST, REQUEST, **CAPTCHA)
    rsps.add(responses.POST, REQUEST, body=timed_out())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == SECOND_TRY.format(
        what="Bright Data sent no reply in 120 seconds", cost=MAY_BILL, name="ReadTimeout"
    )


def test_a_second_try_with_no_reply_is_not_said_to_have_got_the_first_reply(rsps, waits):
    # Before, the first reply was shown twice, the second time as the second try's reply.
    blocked = (
        "This query recently failed and cannot be attempted at this time. Please try again "
        "later, after a minimum of 15 seconds."
    )
    headers = {"x-brd-error": blocked, "x-brd-error-code": "failed_query_rejected"}
    rsps.add(responses.POST, REQUEST, body=blocked, status=200, headers=headers)
    rsps.add(responses.POST, REQUEST, body=timed_out())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == (
        'Google search for "pizza" failed after 2 tries (Bright Data replied to the first: '
        f"HTTP 200: {blocked} [failed_query_rejected]): on the second, Bright Data sent no "
        f"reply in 120 seconds. {MAY_BILL} [ReadTimeout]"
    )
    assert waits == [15]


@pytest.mark.parametrize("kind", UNSENT)
def test_a_second_try_that_was_not_sent_was_not_billed(waits, kind):
    error = made_by_requests(kind)
    what, name, check = unsent(kind, 120)

    with responses.RequestsMock() as mocked:
        mocked.add(responses.POST, REQUEST, **CAPTCHA)
        mocked.add(responses.POST, REQUEST, body=error)
        result = BrightDataSERP().invoke({"query": "pizza"})
        assert len(mocked.calls) == 2

    assert result == SECOND_TRY.format(
        what=what, cost=f"{LAST_NOT_SENT}: {check}, then search again.", name=name
    )
    assert waits == [15]


# The request that creates a missing search zone. No search is sent after it while it is
# not known whether the zone exists.


@pytest.mark.parametrize("broke", BROKE)
def test_a_zone_creation_that_breaks_says_the_search_did_not_run(rsps, waits, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
    rsps.add(responses.POST, ZONE, body=make())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == (
        'Bright Data did not find the search zone "serp", and the request to create it '
        f"failed: {what}. The zone may have been created. The search was sent once and "
        f"Bright Data did not run it: try it again in a minute. [{NAME[broke]}]"
    )
    # No search is sent after it: the zone may not exist.
    assert len(rsps.calls) == 2
    assert waits == []


@pytest.mark.parametrize("kind", UNSENT)
def test_a_zone_creation_that_was_not_sent_says_no_zone_was_made(waits, kind):
    # A connect timeout too: before, it was taken as a zone that Bright Data goes on making.
    error = made_by_requests(kind)
    what, name, check = unsent(kind, 120)

    with responses.RequestsMock() as mocked:
        mocked.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
        mocked.add(responses.POST, ZONE, body=error)
        result = BrightDataSERP().invoke({"query": "pizza"})
        assert len(mocked.calls) == 2

    assert result == (
        'Bright Data did not find the search zone "serp", and the request to create it '
        f"failed: {what}, so the zone was not created. The search was sent once and Bright "
        f"Data did not run it: {check}, then try it again. [{name}]"
    )
    assert waits == []


# BrightDataSearchScrapers reads public files on docs.brightdata.com, which are free.


@pytest.mark.parametrize("broke", BROKE)
def test_the_scraper_catalogue_says_what_broke(rsps, broke):
    make, what = BROKE[broke]
    rsps.add(responses.GET, FULL_CATALOGUE, body=make())
    rsps.add(responses.GET, SHORT_LIST, body=make())

    result = BrightDataSearchScrapers().invoke({"query": "amazon"})

    said = f"{what.replace(' to Bright Data', '')} [{NAME[broke]}]"
    assert result == (
        f"Could not load the Bright Data scraper catalogue from {FULL_CATALOGUE} ({said}) or "
        f"from {SHORT_LIST} ({said}). Try again in a moment."
    )


@pytest.mark.parametrize("kind", UNSENT)
def test_the_scraper_catalogue_says_why_nothing_was_sent(kind):
    errors = [made_by_requests(kind), made_by_requests(kind)]
    _, words, name, _ = UNSENT[kind]
    said = f"{words.format(seconds=30)} [{name}]"

    with responses.RequestsMock() as mocked:
        mocked.add(responses.GET, FULL_CATALOGUE, body=errors[0])
        mocked.add(responses.GET, SHORT_LIST, body=errors[1])
        result = BrightDataSearchScrapers().invoke({"query": "amazon"})

    assert result == (
        f"Could not load the Bright Data scraper catalogue from {FULL_CATALOGUE} ({said}) or "
        f"from {SHORT_LIST} ({said}). Try again in a moment."
    )


# BrightDataRunScraper: the request that starts a run, which is billed per record.


@pytest.mark.parametrize("broke", BROKE)
def test_a_run_that_breaks_may_be_billed_and_is_not_sent_again(rsps, broke):
    make, what = BROKE[broke]
    rsps.add(responses.POST, SCRAPE, body=make())

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})

    assert result == (
        f"Could not run {KEYWORD}: {what}. The job may have started and may be billed, and its "
        "job_id is not known. The request was not sent again: calling again starts a new paid "
        f"run. [{NAME[broke]}]"
    )
    assert len(rsps.calls) == 1


@pytest.mark.parametrize("kind", UNSENT)
def test_a_run_that_was_not_sent_ran_nothing(kind):
    # One sentence for every connection not made, which names the certificate when that
    # was refused. The class name comes last, as in every other reply here.
    error = made_by_requests(kind)
    words, _, name, _ = UNSENT[kind]
    why = f": {words}" if kind == "certificate refused" else ""

    with responses.RequestsMock() as mocked:
        mocked.add(responses.POST, SCRAPE, body=error)
        result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})
        assert len(mocked.calls) == 1

    assert result == (
        f"Could not connect to Bright Data to run {KEYWORD}{why}. Nothing was sent, so nothing "
        f"was run. [{name}]"
    )


# A first request that got no reply in time was sent: Bright Data may have taken it, and
# a new call may be billed again. Worded as every other request that may have been sent.


def test_a_read_with_no_reply_in_time_may_be_billed(rsps):
    rsps.add(responses.POST, SCRAPE, body=timed_out())

    result = BrightDataWebFetch().invoke({"url": PAGE})

    assert result == FETCH_LOST.format(
        what="Bright Data sent no reply in 70 seconds", name="ReadTimeout"
    )
    assert len(rsps.calls) == 1


def test_a_first_search_with_no_reply_in_time_may_be_billed(rsps, waits):
    rsps.add(responses.POST, REQUEST, body=timed_out())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == SEARCH_LOST.format(
        tries="and was not retried",
        what="Bright Data sent no reply in 120 seconds",
        name="ReadTimeout",
    )
    assert len(rsps.calls) == 1
    assert waits == []


def test_a_search_with_no_reply_in_time_while_a_new_zone_starts_may_be_billed(rsps, waits):
    rsps.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
    rsps.add(responses.POST, ZONE, json={"zone": {"created": "2026-11-26"}}, status=200)
    rsps.add(responses.POST, REQUEST, body=timed_out())

    result = BrightDataSERP().invoke({"query": "pizza"})

    assert result == SEARCH_LOST.format(
        tries="after 2 tries", what="Bright Data sent no reply in 120 seconds", name="ReadTimeout"
    )
    assert len(rsps.calls) == 3


def test_a_run_with_no_reply_in_time_may_be_billed(rsps):
    rsps.add(responses.POST, SCRAPE, body=timed_out())

    result = BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})

    assert result == (
        f"Could not run {KEYWORD}: Bright Data sent no reply in 90 seconds. The job may have "
        "started and may be billed, and its job_id is not known. The request was not sent "
        "again: calling again starts a new paid run. [ReadTimeout]"
    )
    assert len(rsps.calls) == 1


# A header that cannot be sent is refused while the request is built: nothing left, so
# nothing can be billed.


@pytest.mark.parametrize(
    "tool, args, url, said",
    [
        (
            BrightDataWebFetch,
            {"url": PAGE},
            SCRAPE,
            "Could not read https://example.com: a header of the request cannot be sent, so "
            "nothing was sent. Check the Bright Data API key.",
        ),
        (
            BrightDataSERP,
            {"query": "pizza"},
            REQUEST,
            'Google search for "pizza" failed: a header of the request cannot be sent, so '
            "nothing was sent. Check the Bright Data API key.",
        ),
    ],
)
def test_a_header_that_cannot_be_sent_is_not_called_a_broken_connection(
    rsps, tool, args, url, said
):
    rsps.add(responses.POST, url, body=requests.exceptions.InvalidHeader("Bearer test-key\n"))

    assert tool().invoke(args) == said


# Every path, with every kind of failure.


def fetch(mocked, errors):
    mocked.add(responses.POST, SCRAPE, body=errors[0])
    return BrightDataWebFetch().invoke({"url": PAGE})


def fetch_again(mocked, errors):
    mocked.add(responses.POST, SCRAPE, body="Bad Gateway", status=502)
    mocked.add(responses.POST, SCRAPE, body=errors[0])
    return BrightDataWebFetch().invoke({"url": PAGE})


def search(mocked, errors):
    mocked.add(responses.POST, REQUEST, body=errors[0])
    return BrightDataSERP().invoke({"query": "pizza"})


def search_again(mocked, errors):
    mocked.add(responses.POST, REQUEST, **CAPTCHA)
    mocked.add(responses.POST, REQUEST, body=errors[0])
    return BrightDataSERP().invoke({"query": "pizza"})


def create_zone(mocked, errors):
    mocked.add(responses.POST, REQUEST, body='zone "serp" not found', status=400)
    mocked.add(responses.POST, ZONE, body=errors[0])
    return BrightDataSERP().invoke({"query": "pizza"})


def find_scrapers(mocked, errors):
    mocked.add(responses.GET, FULL_CATALOGUE, body=errors[0])
    mocked.add(responses.GET, SHORT_LIST, body=errors[1])
    return BrightDataSearchScrapers().invoke({"query": "amazon"})


def run_scraper(mocked, errors):
    mocked.add(responses.POST, SCRAPE, body=errors[0])
    return BrightDataRunScraper().invoke({"scraper": KEYWORD, "params": CABLE})


PATHS = {
    "web fetch": fetch,
    "web fetch, second try": fetch_again,
    "search": search,
    "search, second try": search_again,
    "search, zone creation": create_zone,
    "search scrapers": find_scrapers,
    "run scraper": run_scraper,
}


@pytest.mark.parametrize("failure", EVERY)
@pytest.mark.parametrize("path", PATHS)
def test_no_reply_holds_pythons_text_or_a_secret(waits, path, failure):
    # Made before the mock starts: requests itself makes some of them.
    errors = [EVERY[failure](), EVERY[failure]()]

    with responses.RequestsMock(assert_all_requests_are_fired=False) as mocked:
        result = PATHS[path](mocked, errors)

    assert isinstance(result, str) and result.strip()
    assert not [words for words in PYTHON_TEXT + SECRETS if words in result], result


@pytest.mark.parametrize(
    "failure, words",
    [
        (reset, "the connection to Bright Data was closed before the reply arrived"),
        (cut_off, "the connection to Bright Data was closed while the reply was arriving"),
        (tls_failed, "the secure connection to Bright Data failed"),
        (proxy_failed, "the proxy between this machine and Bright Data failed"),
        (stalled, "the connection to Bright Data failed"),
        (undecodable, "the reply from Bright Data arrived but could not be decoded"),
        (
            lambda: requests.exceptions.ConnectTimeout("x"),
            "no connection to Bright Data could be made in time",
        ),
        (lambda: requests.exceptions.ReadTimeout("x"), "Bright Data sent no reply in time"),
        (lambda: requests.exceptions.TooManyRedirects("x"), "the request to Bright Data failed"),
    ],
)
def test_each_kind_of_failure_gets_words_that_hold_for_it(failure, words):
    assert _utilities._network_failure(failure()) == words


@pytest.mark.parametrize("kind", UNSENT)
def test_a_request_not_sent_is_never_called_broken(kind):
    words, without, _, _ = UNSENT[kind]
    error = made_by_requests(kind)

    assert _utilities._network_failure(error, seconds=120) == words.format(seconds=120)
    assert _utilities._network_failure(error, to=None, seconds=9) == without.format(seconds=9)


@pytest.mark.parametrize(
    "failure, words",
    [
        (reset, "the connection was closed before the reply arrived"),
        (proxy_failed, "the proxy failed"),
        (undecodable, "the reply arrived but could not be decoded"),
        (
            lambda: requests.exceptions.ConnectTimeout("x"),
            "no connection could be made in 30 seconds",
        ),
        (lambda: requests.exceptions.ReadTimeout("x"), "no reply came in 30 seconds"),
    ],
)
def test_the_words_can_leave_out_where_the_request_went(failure, words):
    assert _utilities._network_failure(failure(), to=None, seconds=30) == words
