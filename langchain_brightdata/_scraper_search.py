"""Search the Bright Data scraper catalogue. Pure functions: no network, no state.

A catalogue entry is a dict with "dataset_id", "name", "domain" and "collection_methods".
The ranking lives in `_score` alone, so it can be swapped without touching the rest.
"""

from typing import Any, Dict, List


def _words(query: str) -> List[str]:
    """The query split on whitespace, lowercased."""
    return query.lower().split()


def _matches(scraper: Dict[str, Any], word: str) -> bool:
    """True when the word is in the scraper's name or domain.

    A word that starts with "gd_" is a dataset id, so it is looked for in the id instead.
    """
    if word.startswith("gd_"):
        return word in str(scraper.get("dataset_id", "")).lower()
    return word in f'{scraper.get("name", "")} {scraper.get("domain", "")}'.lower()


def _score(scraper: Dict[str, Any], words: List[str]) -> float:
    """How well a scraper fits the query words. 0 means no match. Higher is better.

    Round 0 baseline: the number of query words found in the scraper.
    """
    return sum(1 for word in words if _matches(scraper, word))


def search_catalogue(scrapers: list, query: str, limit: int = 5) -> dict:
    """Return the scrapers that best fit `query`, best first, at most `limit`.

    "unmatched_words" lists the query words found in no scraper at all.
    """
    words = _words(query)
    entries = [scraper for scraper in scrapers if isinstance(scraper, dict)]
    scored = [(_score(scraper, words), scraper) for scraper in entries]
    hits = [(score, scraper) for score, scraper in scored if score > 0]
    # Ties go by name. The sort is stable, so equal names keep the catalogue's order.
    hits.sort(key=lambda hit: (-hit[0], str(hit[1].get("name", "")).lower()))
    unmatched = []
    for word in words:
        if word not in unmatched and not any(_matches(scraper, word) for scraper in entries):
            unmatched.append(word)
    return {
        "results": [scraper for _, scraper in hits[: max(limit, 0)]],
        "unmatched_words": unmatched,
    }
