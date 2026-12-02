"""Search the Bright Data scraper catalogue. Pure functions: no network, no state.

A catalogue entry is a dict with "dataset_id", "name", "domain" and "collection_methods".

How a search works:
1. The query is cleaned: lowercased, punctuation stripped, filler words dropped.
2. Each query word is matched against whole words of a scraper's name and domain.
   Singular and plural count as the same word. A word that looks like a domain
   or a URL is matched by its site label ("example.co.uk" and "uk.example.com"
   both look for "example").
3. Scrapers are ranked with BM25, so a rare word (a site name) counts for more
   than a common one ("products"). The ranking lives in `_score` alone.
4. A word of 5+ letters found in no scraper may be a misspelled site name
   ("linkedn"). It is swapped for the closest site name in the catalogue, if one
   is very close, and the swap is reported in "corrections".
"""

import math
import re
import string
from typing import Any, Dict, List, Set

_K1 = 1.2
_B = 0.75
_TOKEN = re.compile(r"[a-z0-9]+")
# Spelling repair is only tried on words this long: short words have too many near neighbours.
_FUZZY_MIN_LENGTH = 5
# One wrong letter is allowed up to this length; longer words may have two.
_FUZZY_TWO_EDITS_FROM = 12

# General English filler and tool-talk. These words say nothing about which scraper is wanted.
_FILLER = frozenset(
    """
    a an the this that these those it its
    of on in at to for from by with about into as per via
    and or but
    i me my we us our you your
    is are was be can could would will do does did
    need needs want wants looking look like please help
    get gets give gives show shows find finds fetch fetches pull pulls grab grabs
    collect collects extract extracts scrape scrapes scraping scraper scrapers
    crawl crawls crawler crawlers tool tools api apis
    data dataset datasets
    all any some every each
    which what where how there
    """.split()
)

_EDGE_PUNCTUATION = string.punctuation.replace("_", "") + "‘’“”"
_DOMAIN_LIKE = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}$")
# Labels that stand before a country ending and name no site: "example.co.uk", "example.com.au".
_SECOND_LEVEL = frozenset("co com org net gov ac edu".split())
# A dataset id is "gd_" and about 17 more characters. A shorter word is not looked up as an id:
# "gd_" alone is inside every id.
_ID_MIN_LENGTH = 7


def _words(query: str) -> List[str]:
    """The query split on whitespace, lowercased, punctuation stripped, filler dropped."""
    cleaned = []
    for raw in query.lower().split():
        word = raw.strip(_EDGE_PUNCTUATION)
        if word.endswith(("'s", "’s")):
            word = word[:-2]
        if word:
            cleaned.append(word)
    kept = [word for word in cleaned if word not in _FILLER]
    # A query made of filler only is searched as written, so it still returns something.
    return kept or cleaned


def _fold(token: str) -> str:
    """One shared form for the singular and the plural of a word ("prices" and "price").

    The rule is rough: it can also merge two different words ("cars" and "care").
    """
    if len(token) < 4 or not token.isalpha():
        return token
    if token.endswith("ies"):
        token = token[:-3] + "y"
    elif token.endswith("es"):
        token = token[:-2]
    elif token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    # "house" and "houses", "company" and "companies" must end up the same.
    if token.endswith("e"):
        return token[:-1]
    if token.endswith("y"):
        return token[:-1] + "i"
    return token


def _tokens(text: str) -> List[str]:
    """The whole words of a text, lowercased and folded. Dots, dashes and the like split words."""
    return [_fold(token) for token in _TOKEN.findall(text.lower())]


def _is_id(word: str) -> bool:
    """True when a query word is looked for in the dataset ids, not in names and domains."""
    return word.startswith("gd_") and len(word) >= _ID_MIN_LENGTH


def _host(word: str) -> str:
    """The host of a pasted URL ("https://www.example.com/a?b" gives "www.example.com").

    A word that is not a URL comes back as it is.
    """
    host = word.split("://", 1)[1] if "://" in word else word
    for mark in "/?#":
        host = host.split(mark, 1)[0]
    host = host.rsplit("@", 1)[-1].split(":", 1)[0]
    return host if _DOMAIN_LIKE.match(host) else word


def _site_label(host: str) -> str:
    """The label that names the site: "uk.example.com" and "www.example.co.uk" give "example".

    "www", the ending (com, uk) and a second-level label before it (co, com, org) are
    ignored. The site is the last label left.
    """
    labels = host.split(".")
    if labels[0] == "www" and len(labels) > 2:
        labels = labels[1:]
    labels = labels[:-1]
    if len(labels) > 1 and labels[-1] in _SECOND_LEVEL:
        labels = labels[:-1]
    return labels[-1]


def _terms(word: str) -> List[str]:
    """The catalogue words a query word stands for. All of them must be in a scraper to match."""
    host = _host(word)
    if _DOMAIN_LIKE.match(host):
        return _tokens(_site_label(host))
    return _tokens(word)


def _site_names(entries: List[Dict[str, Any]]) -> Set[str]:
    """The words that name a site: every domain label but "www" and the last one (com, uk).

    Only these can replace a misspelled word. People misspell site names, and a data word
    ("invoices") should not turn into another data word. A few labels are ordinary words
    ("shop", "store"), so this is a strong limit, not a perfect one.
    """
    names: Set[str] = set()
    for scraper in entries:
        labels = str(scraper.get("domain", "")).lower().split(".")[:-1]
        names.update(token for label in labels if label != "www" for token in _tokens(label))
    return {name for name in names if len(name) >= _FUZZY_MIN_LENGTH - 1}


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein distance between a and b, or limit + 1 once it is known to exceed limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        if min(current) > limit:
            return limit + 1
        previous = current
    return previous[-1]


def _closest(word: str, site_names: Set[str]) -> List[str]:
    """The site names nearest to a misspelled word. Empty when the word is short or none is close."""
    terms = _terms(word)
    if not word.isalnum() or len(terms) != 1:
        return []
    term = terms[0]
    if len(term) < _FUZZY_MIN_LENGTH:
        return []  # the length is checked without the plural ending: "boots" counts as 4 letters
    limit = 2 if len(word) >= _FUZZY_TWO_EDITS_FROM else 1
    best: List[str] = []
    best_distance = limit + 1
    for name in sorted(site_names):
        if name[0] != term[0]:
            continue  # typos rarely hit the first letter; this keeps unrelated words apart
        distance = _edit_distance(term, name, limit)
        if distance < best_distance:
            best, best_distance = [name], distance
        elif distance == best_distance and distance <= limit:
            best.append(name)
    return best


def _searchable(scraper: Dict[str, Any]) -> str:
    """The text of a scraper that a query is matched against: its name and its domain.

    The ending of the domain (com, uk, de) is left out. It names no site, and "com" is
    in nearly every domain.
    """
    labels = str(scraper.get("domain", "")).split(".")
    domain = " ".join(labels[:-1] if len(labels) > 1 else labels)
    return f'{scraper.get("name", "")} {domain}'


def _index(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """What BM25 needs from the catalogue: word counts per scraper and how many scrapers hold each word."""
    counts = []
    doc_freq: Dict[str, int] = {}
    total = 0
    for scraper in entries:
        count: Dict[str, int] = {}
        for token in _tokens(_searchable(scraper)):
            count[token] = count.get(token, 0) + 1
        counts.append(count)
        total += sum(count.values())
        for token in count:
            doc_freq[token] = doc_freq.get(token, 0) + 1
    return {
        "counts": counts,
        "doc_freq": doc_freq,
        "id_freq": {},
        "spellings": {},
        "size": len(entries),
        "average_length": total / len(entries) if entries else 0.0,
    }


def _matches(scraper: Dict[str, Any], word: str, count: Dict[str, int]) -> bool:
    """True when the word is a whole word of the scraper's name or domain.

    A word that starts with "gd_" is a dataset id, so it is looked for in the id instead.
    """
    if _is_id(word):
        return word in str(scraper.get("dataset_id", "")).lower()
    terms = _terms(word)
    return bool(terms) and all(term in count for term in terms)


def _spelled(name: str, entries: List[Dict[str, Any]]) -> str:
    """A site name as the catalogue's domains spell it ("googl" is shown as "google")."""
    spellings = set()
    for scraper in entries:
        for token in _TOKEN.findall(str(scraper.get("domain", "")).lower()):
            if _fold(token) == name:
                spellings.add(token)
    return min(spellings) if spellings else name


def _repaired(count: Dict[str, int], spellings: List[str]) -> List[str]:
    """The close spellings of a misspelled word that this scraper holds."""
    return [name for name in spellings if name in count]


def _idf(doc_count: int, doc_freq: int) -> float:
    """BM25 inverse document frequency (the never-negative form): rare words score high."""
    return math.log(1 + (doc_count - doc_freq + 0.5) / (doc_freq + 0.5))


def _score(scraper: Dict[str, Any], words: List[str], index: Dict[str, Any], position: int) -> float:
    """How well a scraper fits the query words. 0 means no match. Higher is better.

    BM25 over the words of name and domain. A "gd_" word is matched against the dataset id
    and weighted by how rare that id match is. A misspelled word scores as the site name
    it was swapped for.
    """
    count = index["counts"][position]
    length = sum(count.values())
    norm = _K1 * (1 - _B + _B * length / (index["average_length"] or 1.0))
    score = 0.0
    for word in words:
        if word in index["spellings"]:
            terms = _repaired(count, index["spellings"][word])[:1]
        elif not _matches(scraper, word, count):
            continue
        elif _is_id(word):
            score += _idf(index["size"], index["id_freq"][word])
            continue
        else:
            terms = _terms(word)
        for term in terms:
            frequency = count[term]
            score += _idf(index["size"], index["doc_freq"][term]) * frequency * (_K1 + 1) / (frequency + norm)
    return score


def search_catalogue(scrapers: list, query: str, limit: int = 5) -> dict:
    """Return the scrapers that best fit `query`, best first, at most `limit`.

    "unmatched_words" lists the query words found in no scraper at all, not even
    through a close spelling of a site name. "corrections" maps each misspelled word to
    the site name it was read as. When two site names are equally close, the first in
    alphabetical order is named.
    """
    words = _words(query)
    entries = [scraper for scraper in scrapers if isinstance(scraper, dict)]
    index = _index(entries)
    unmatched = []
    corrections = {}
    site_names = None
    for word in dict.fromkeys(words):
        found = sum(1 for scraper, count in zip(entries, index["counts"]) if _matches(scraper, word, count))
        if _is_id(word):
            index["id_freq"][word] = found
        if found:
            continue
        if site_names is None:
            site_names = _site_names(entries)
        close = _closest(word, site_names)
        if close:
            index["spellings"][word] = close
            corrections[word] = _spelled(close[0], entries)
        else:
            unmatched.append(word)
    scored = [(_score(scraper, words, index, position), scraper) for position, scraper in enumerate(entries)]
    hits = [(score, scraper) for score, scraper in scored if score > 0]
    # Ties go by name. The sort is stable, so equal names keep the catalogue's order.
    hits.sort(key=lambda hit: (-hit[0], str(hit[1].get("name", "")).lower()))
    return {
        "results": [scraper for _, scraper in hits[: max(limit, 0)]],
        "unmatched_words": unmatched,
        "corrections": corrections,
    }
