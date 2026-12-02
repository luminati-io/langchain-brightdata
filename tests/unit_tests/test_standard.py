"""LangChain standard unit tests (langchain-tests ToolsUnitTests) for each tool.

The key lives on tool.api_wrapper, so init_from_env_params compares the whole
wrapper (pydantic compares SecretStr by its value). The env value differs from
the autouse fixture's "test-key", so test_init_from_env proves the tool reads it.
"""

from typing import Any, Dict, Tuple, Type

from langchain_tests.unit_tests import ToolsUnitTests

from langchain_brightdata import (
    BrightDataAPIWrapper,
    BrightDataRunScraper,
    BrightDataSearchScrapers,
    BrightDataSERP,
    BrightDataSERPAPIWrapper,
    BrightDataWebFetch,
    BrightDataWebFetchAPIWrapper,
    BrightDataWebScraperAPI,
    BrightDataWebScraperAPIWrapper,
)

API_KEY = "test-key"
ENV_KEY = "env-key"
ENV = {"BRIGHT_DATA_API_KEY": ENV_KEY}


class TestBrightDataSERPStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[BrightDataSERP]:
        return BrightDataSERP

    @property
    def tool_constructor_params(self) -> Dict[str, Any]:
        return {"bright_data_api_key": API_KEY}

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"query": "python programming language"}

    @property
    def init_from_env_params(self) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
        return ENV, {}, {"api_wrapper": BrightDataSERPAPIWrapper(bright_data_api_key=ENV_KEY)}


class TestBrightDataWebFetchStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[BrightDataWebFetch]:
        return BrightDataWebFetch

    @property
    def tool_constructor_params(self) -> Dict[str, Any]:
        return {"bright_data_api_key": API_KEY}

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"url": "https://example.com"}

    @property
    def init_from_env_params(self) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
        return ENV, {}, {"api_wrapper": BrightDataWebFetchAPIWrapper(bright_data_api_key=ENV_KEY)}


class TestBrightDataWebScraperAPIStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[BrightDataWebScraperAPI]:
        return BrightDataWebScraperAPI

    @property
    def tool_constructor_params(self) -> Dict[str, Any]:
        return {"bright_data_api_key": API_KEY}

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"dataset_type": "amazon_product", "url": "https://www.amazon.com/dp/B0863TXGM3"}

    @property
    def init_from_env_params(self) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
        return (
            ENV,
            {},
            {"api_wrapper": BrightDataWebScraperAPIWrapper(bright_data_api_key=ENV_KEY)},
        )


class TestBrightDataSearchScrapersStandard(ToolsUnitTests):
    # No API key: the tool reads public files, so there is nothing to take from the environment.
    @property
    def tool_constructor(self) -> Type[BrightDataSearchScrapers]:
        return BrightDataSearchScrapers

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {"query": "amazon reviews"}


class TestBrightDataRunScraperStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[BrightDataRunScraper]:
        return BrightDataRunScraper

    @property
    def tool_constructor_params(self) -> Dict[str, Any]:
        return {"bright_data_api_key": API_KEY}

    @property
    def tool_invoke_params_example(self) -> Dict[str, Any]:
        return {
            "scraper": "gd_l95fol7l1ru6rlo116/discover_by_keyword",
            "params": {"keyword": "coca cola 12 pack", "domain": "https://www.walmart.com"},
            "limit": 3,
        }

    @property
    def init_from_env_params(self) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, Any]]:
        return ENV, {}, {"api_wrapper": BrightDataAPIWrapper(bright_data_api_key=ENV_KEY)}
