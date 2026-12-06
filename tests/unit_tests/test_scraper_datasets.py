"""The dataset list of BrightDataWebScraperAPI names one real scraper per dataset type.

In 0.2.0 youtube_videos carried the dataset id of Booking Hotel Listings, so a YouTube URL
went to the Booking scraper and the call never finished. reuter_news carried an id that is
not in Bright Data's catalogue, which has no Reuters scraper. And the tool said "45+ websites"
for a list of 23.

The catalogue here is the recorded one, tests/fixtures/search_scrapers/catalogue_snapshot.json:
Bright Data's public list of scrapers (scrapers.json) of 2026-12-02, 1,304 scrapers.
"""

import json
import re
from pathlib import Path
from typing import get_args

import pytest
import responses
from pydantic import ValidationError

from langchain_brightdata import BrightDataWebScraperAPI
from langchain_brightdata.brightdata_scraper import DATASETS, BrightDataDatasetInput

CATALOGUE = Path(__file__).parents[1] / "fixtures" / "search_scrapers" / "catalogue_snapshot.json"


def site(dataset):
    """The site a dataset type is for: the first word of its name."""
    return dataset["id"].split("_")[0]


def test_no_two_dataset_types_share_a_dataset_id():
    types_of = {}
    for dataset in DATASETS:
        types_of.setdefault(dataset["dataset_id"], []).append(dataset["id"])

    shared = {dataset_id: types for dataset_id, types in types_of.items() if len(types) > 1}

    assert shared == {}


def test_the_types_a_caller_can_pick_are_the_types_in_the_list():
    listed = [dataset["id"] for dataset in DATASETS]
    offered = get_args(BrightDataDatasetInput.model_fields["dataset_type"].annotation)

    assert len(listed) == len(set(listed))
    assert set(offered) == set(listed)


def test_every_dataset_id_is_a_scraper_of_the_site_its_type_names():
    recorded = json.loads(CATALOGUE.read_text("utf-8"))["scrapers"]
    domain_of = {scraper["dataset_id"]: scraper["domain"] for scraper in recorded}

    # amazon_product must be a scraper of amazon.com, apple_app_store one of apps.apple.com.
    wrong = {
        dataset["id"]: domain_of.get(dataset["dataset_id"], "not in the catalogue")
        for dataset in DATASETS
        if site(dataset) not in domain_of.get(dataset["dataset_id"], "").split(".")
    }

    assert wrong == {}


def test_a_removed_dataset_type_is_refused_before_any_request():
    with responses.RequestsMock() as rsps:
        with pytest.raises(ValidationError, match="dataset_type"):
            BrightDataWebScraperAPI().invoke(
                {"dataset_type": "reuter_news", "url": "https://www.reuters.com/world/"}
            )

        assert len(rsps.calls) == 0


def test_the_tool_names_no_more_websites_than_the_list_has():
    sites = {site(dataset) for dataset in DATASETS}

    for text in (BrightDataWebScraperAPI().description, BrightDataWebScraperAPI.__doc__):
        said = re.search(r"(\d+)\+ websites", text)
        assert said is not None, f'no "<number>+ websites" in: {text}'
        assert int(said.group(1)) <= len(sites), text
