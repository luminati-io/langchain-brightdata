"""The dataset list of BrightDataWebScraperAPI names one real scraper per dataset type.

In 0.2.0 youtube_videos carried the dataset id of Booking Hotel Listings, so a YouTube URL
went to the Booking scraper and the call never finished.
"""

from typing import get_args

from langchain_brightdata.brightdata_scraper import DATASETS, BrightDataDatasetInput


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
