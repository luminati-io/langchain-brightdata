"""results_count does nothing any more, so it is not sent and the model does not see it.

Bright Data's SERP API documentation (read 2026-11-26):
- Google: "Deprecated by Google on September 11, 2025. The `num` parameter no longer
  sets how many Google results are returned."
- Bing: `count` "was deprecated by bing and is no longer supported."
Measured live the same day: asking Bing for 5 or for 30 results returned 10.

Old code that still passes results_count must keep working and be told.
"""

import json
import warnings

import pytest
import responses
from langchain_core._api import LangChainDeprecationWarning

from langchain_brightdata import BrightDataSERP
from langchain_brightdata._utilities import BrightDataSERPAPIWrapper

REQUEST_URL = "https://api.brightdata.com/request"
RESULTS = json.dumps({"organic": [{"link": "https://brightdata.com/", "title": "Bright Data"}]})
# What the tool returns for that reply: the results, and the names of the parts left out,
# as compact JSON.
RETURNED = json.dumps(
    {"organic": [{"link": "https://brightdata.com/", "title": "Bright Data"}], "omitted": []},
    separators=(",", ":"),
)


@pytest.fixture
def rsps():
    with responses.RequestsMock() as mock:
        mock.add(responses.POST, REQUEST_URL, body=RESULTS, status=200)
        yield mock


def sent_url(rsps):
    return json.loads(rsps.calls[0].request.body)["url"]


@pytest.mark.parametrize("engine", ["google", "bing"])
def test_no_result_count_is_sent(rsps, engine):
    BrightDataSERP().invoke({"query": "pizza", "search_engine": engine})

    assert "num=" not in sent_url(rsps)
    assert "count=" not in sent_url(rsps)


def test_the_model_is_not_offered_a_result_count():
    assert "results_count" not in BrightDataSERP().args


def test_a_tool_created_the_old_way_still_works_and_is_told(rsps):
    with pytest.warns(LangChainDeprecationWarning, match="results_count no longer does"):
        tool = BrightDataSERP(results_count=20)

    assert tool.invoke({"query": "pizza"}) == RETURNED
    assert "num=" not in sent_url(rsps)


def test_a_call_the_old_way_still_works_and_is_told(rsps):
    with pytest.warns(LangChainDeprecationWarning, match="results_count no longer does") as caught:
        result = BrightDataSERP().invoke({"query": "pizza", "results_count": 20})

    assert result == RETURNED
    assert "num=" not in sent_url(rsps)
    assert len(caught) == 1
    # The warning names the line that made the call, not a line inside a library.
    assert caught[0].filename == __file__


def test_a_tool_call_the_old_way_is_told_too(rsps):
    call = {
        "name": "brightdata_serp",
        "args": {"query": "pizza", "results_count": 20},
        "id": "call_1",
        "type": "tool_call",
    }

    with pytest.warns(LangChainDeprecationWarning, match="results_count no longer does"):
        message = BrightDataSERP().invoke(call)

    assert message.content == RETURNED
    assert message.status == "success"


@pytest.mark.parametrize("value", [0, "", False, "20", -1])
def test_any_results_count_value_is_told(rsps, value):
    with pytest.warns(LangChainDeprecationWarning, match="results_count no longer does"):
        result = BrightDataSERP().invoke({"query": "pizza", "results_count": value})

    assert result == RETURNED


def test_a_refused_call_is_not_also_warned():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reply = BrightDataSERP().invoke({"query": "pizza", "zone": "x", "results_count": 20})

    assert reply.startswith("zone cannot be set in a search call")


def test_a_call_with_no_results_count_value_gets_no_warning(rsps):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BrightDataSERP().invoke({"query": "pizza", "results_count": None})


def test_the_wrapper_called_the_old_way_still_works_and_is_told(rsps):
    with pytest.warns(LangChainDeprecationWarning, match="removed in langchain-brightdata 0.4.0"):
        result = BrightDataSERPAPIWrapper().get_search_results("pizza", results_count=20)

    assert result == RESULTS
    assert "num=" not in sent_url(rsps)


def test_normal_use_gets_no_warning(rsps):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BrightDataSERP().invoke({"query": "pizza"})


def test_the_warning_points_at_the_callers_line():
    with pytest.warns(LangChainDeprecationWarning) as caught:
        BrightDataSERP(results_count=20)

    assert caught[0].filename == __file__
