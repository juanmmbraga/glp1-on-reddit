# Name in the author's project: RQ1 - Literature review/1_search.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
1_search.py - step 1: search the databases.

Three parts, run together or one at a time:

  search       downloads, for every search in 1_search.yaml, all matching papers from six
               databases (OpenAlex, PubMed, Scopus, Semantic Scholar, Europe PMC and DOAJ) within the
               period searched (end_date, and each search's start_date), removes duplicates and
               completes the records with OpenAlex data (citations, abstract, open access,
               reference list, first publication date). Fast. Enough for step 2.
  abstracts    looks for the abstracts still missing, as exhaustively as it can: the other
               search files, OpenAlex again, Europe PMC, Semantic Scholar, Crossref, DataCite,
               bioRxiv/medRxiv/arXiv, Elsevier's Scopus abstracts and Springer Nature (all by
               DOI or PubMed id); then, for every paper still without one, by title in Europe
               PMC, Crossref, OpenAlex, Semantic Scholar and Scopus (this also covers the papers
               with no DOI); last, the paper's own web page. Very slow (hours); answers are
               kept in 1_search/cache/abstract_lookup_cache.jsonl, so a stopped run resumes. Abstracts
               found by title or on a web page are listed in 1_search/logs/abstract_lookup_report.csv
               for checking. Needed before step 3. The version before this one is kept in
               old/1_search_before_exhaustive_abstracts.py.
  references   looks for the reference lists still missing (Crossref, Semantic Scholar, Scopus).
               Slow. Needed before step 5.

Without options, only the search runs; --all runs the three. --abstracts and --references run
their part alone, on the papers already saved, so they can be run later, when a step needs
them. Every part checks every record against the period and saves the result to
1_search/<search>.csv. Records outside the period go to 1_search/outside_period.csv,
with the search and the reason. Every run is logged in 1_search/search_record.csv (date, database, full query,
counts). Running a search again adds new papers and fills gaps; nothing saved is lost.

Before searching, it shows the period and which keys are set (never their values).

At the end it prints a RUN SUMMARY: for every place asked for abstracts, how many papers it answered
of how many; for a place that did not finish, why and whether running again can help (a quota used
up, a busy server, a refused key); and one RESULT line. The exit code is 3 when running the same
command again can add something, and 0 otherwise. Nothing is lost by running again: answers already
found are kept (1_search/cache/), so only what is missing is asked.
Keys come from the environment: OPENALEX_API_KEY, NCBI_API_KEY, SEMANTIC_SCHOLAR_API_KEY,
ELSEVIER_API_KEY (Scopus; needs the university network or ELSEVIER_INST_TOKEN),
SPRINGER_API_KEY, CONTACT_EMAIL.

Usage:
  python 1_search.py                                   # the search only (the minimum, for step 2)
  python 1_search.py --all                             # search, abstracts and references
  python 1_search.py --abstracts                       # only look for missing abstracts (before step 3)
  python 1_search.py --references                      # only look for missing reference lists (before step 5)
  python 1_search.py --clean-abstracts                 # only remove texts that are not abstracts; no network
  python 1_search.py --search --abstracts              # any combination of the three parts
  python 1_search.py --only glp1_on_social_media       # one search
  python 1_search.py --databases openalex pubmed       # only these databases
  python 1_search.py --references --reference-sources elsevier         # on the university VPN
  python 1_search.py --abstracts --abstract-sources elsevier springer title_scopus   # on the university VPN
  python 1_search.py --abstracts --abstract-sources local openalex datacite   # only the quick new places
  python 1_search.py --dry-run                         # show the queries, search nothing

--fill-abstracts and --fill-references, the earlier names of --abstracts and --references, still work.
"""

import argparse
import collections
import concurrent.futures
import csv
import datetime
import glob
import hashlib
import html.parser
import http.cookiejar
import itertools
import json
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
import urllib.parse
import xml.etree.ElementTree as ET

import requests
import urllib3
import yaml

TERMS_FILE = "1_search.yaml"
PAPERS_DIR = "1_search"
LOG_FILE = os.path.join(PAPERS_DIR, "search_record.csv")

OPENALEX_URL = "https://api.openalex.org/works"
PUBMED_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
SCOPUS_URL = "https://api.elsevier.com/content/search/scopus"
SEMANTIC_SCHOLAR_URL = "https://api.semanticscholar.org/graph/v1/paper/"
EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/"
DOAJ_URL = "https://doaj.org/api/search/articles/"
WOS_URL = "https://api.clarivate.com/apis/wos-starter/v1/documents"   # Web of Science Starter API (Free Trial plan: 1 request a second, 50 a day)
CORE_URL = "https://api.core.ac.uk/v3/search/works"   # POST, no trailing slash (GET needs one; POST answers 405 with it)   # open access journals; no key; 2 requests a second
CROSSREF_URL = "https://api.crossref.org/works/"
ELSEVIER_ARTICLE_URL = "https://api.elsevier.com/content/article/doi/"     # ScienceDirect (Elsevier's own papers)
ELSEVIER_ABSTRACT_URL = "https://api.elsevier.com/content/abstract/doi/"   # Scopus (any publisher Scopus indexes)
SPRINGER_URL = "https://api.springernature.com/meta/v2/json"

OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY", "")
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")
NCBI_TOOL = "glp1-literature-review"   # the name to register with NCBI together with the contact email
ELSEVIER_API_KEY = os.environ.get("ELSEVIER_API_KEY", "")
ELSEVIER_INST_TOKEN = os.environ.get("ELSEVIER_INST_TOKEN", "")
SEMANTIC_SCHOLAR_API_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
SPRINGER_API_KEY = os.environ.get("SPRINGER_API_KEY", "")
CORE_API_KEY = os.environ.get("CORE_API_KEY", "")
WOS_API_KEY = os.environ.get("WOS_API_KEY", "")
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "")

PUBMED_LIMIT = 9999   # PubMed returns at most this many results per search
SCOPUS_LIMIT = 5000   # Scopus returns at most this many results per search
OUTSIDE_FILE = os.path.join(PAPERS_DIR, "outside_period.csv")   # records the final period check left out, all searches in one file

COLUMNS = [
    "short_citation", "title", "authors", "year", "publication_date", "venue", "doi", "url",
    "citations", "citations_per_year", "access", "open_pdf_url", "abstract", "abstract_source",
    "publication_type", "language", "pmid", "openalex_id", "found_by", "referenced_works", "reference_source",
]

LANGUAGE_NAMES = {"en": "english", "pt": "portuguese", "es": "spanish"}
LANGUAGE_CODES = {"en": "eng", "pt": "por", "es": "spa"}   # as PubMed and Europe PMC write them

# Where missing abstracts are looked for, in this order (see fill_missing_abstracts).
ABSTRACT_SOURCES = ["local", "openalex", "europe_pmc", "semantic_scholar", "crossref", "datacite", "preprint_servers",
                    "elsevier", "springer", "title_europe_pmc", "title_crossref", "title_openalex",
                    "title_semantic_scholar", "title_scopus", "web_page"]
SPRINGER_PREFIXES = ("10.1007/", "10.1186/", "10.1038/")   # DOIs published by Springer Nature

# The databases a search uses when 1_search.yaml doesn't list its own.
DEFAULT_DATABASES = ["openalex", "pubmed", "scopus", "semantic_scholar", "europe_pmc", "doaj"]

session = requests.Session()
session.headers["User-Agent"] = f"literature-review (mailto:{CONTACT_EMAIL})"
# No database needs cookies. Scopus sets some on the first page, and sending them back
# with a long query makes the request too big for its server (HTTP 400 from page 2 on).
session.cookies.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))


# ---------------------------------------------------------------------------
# Talking to the databases
# ---------------------------------------------------------------------------

class Progress:
    """Shows how far a long lookup has gone, at the start and then about every 30 seconds:
        Crossref: 2,000 of 6,107..."""

    def __init__(self, label, total, unit="papers"):
        self.label, self.total, self.done = label, total, 0
        self.last = time.time()
        print(f"    {label}: {total:,} {unit} to look up...", flush=True)

    def add(self, number=1):
        self.done += number
        if time.time() - self.last >= 30 and self.done < self.total:
            self.last = time.time()
            print(f"    {self.label}: {self.done:,} of {self.total:,}...", flush=True)


elsevier_denial_shown = []    # the first Elsevier 401/403 of a run prints what Elsevier says


rate_seen = {}   # last quota figure each server told us (X-RateLimit-Remaining), printed at the end of the abstract search


def note_rate(url, response):
    left_over = response.headers.get("X-RateLimit-Remaining")
    if left_over is not None:
        rate_seen[urllib.parse.urlparse(url).netloc] = left_over


def openalex_budget_spent(url, response):
    """True when OpenAlex refused (HTTP 429) because the day's budget is spent: its header
    X-RateLimit-Remaining-USD then says 0. A 429 with budget left means the requests came too fast
    (a short wait is enough); without the header we cannot tell, and treat it as too fast."""
    if response.status_code != 429 or "api.openalex.org" not in url:
        return False
    try:
        return float(response.headers.get("X-RateLimit-Remaining-USD", "1")) <= 0
    except ValueError:
        return False


problem_of = {}      # place -> the kind of its last problem: rate_limit, busy, network, denied, quota or other
quota_reset = {}     # place -> when its quota resets, when the server says so (Elsevier)
# The places that fetch() asks by address, under the name the rest of the code uses for them.
PLACE_OF_HOST = {"api.openalex.org": "openalex", "www.ebi.ac.uk": "europe_pmc",
                 "api.semanticscholar.org": "semantic_scholar", "api.springernature.com": "springer"}


def note_problem(place, status):
    """Remember what went wrong with a place (an HTTP status, or "network"), for the summary at the end."""
    if status == "network":
        problem_of[place] = "network"
    elif status == 429:
        problem_of[place] = "rate_limit"
    elif status in (401, 403):
        problem_of[place] = "denied"
    elif isinstance(status, int) and status >= 500:
        problem_of[place] = "busy"
    else:
        problem_of[place] = "other"


def fetch(url, params=None, data=None, headers=None, json=None, quiet=False, tries=9):
    """Send a request (POST when data or json is given), retrying when the connection fails
    or the server is busy. Returns the response, or None if every attempt failed.
    With quiet=True, a paper the database doesn't have (HTTP 404) is skipped silently."""
    host = urllib.parse.urlparse(url).netloc
    place = PLACE_OF_HOST.get(host, host)
    for attempt in range(tries):   # waits grow to a minute: Semantic Scholar without a key is often busy
        try:
            if data is not None or json is not None:
                response = session.post(url, params=params, data=data, json=json, headers=headers, timeout=90)
            else:
                response = session.get(url, params=params, headers=headers, timeout=90)
        except requests.RequestException as error:
            note_problem(place, "network")
            print(f"    connection problem ({type(error).__name__}), retrying...", flush=True)
        else:
            note_rate(url, response)
            if response.status_code == 200:
                return response
            if openalex_budget_spent(url, response):
                problem_of[place] = "quota"
                print("    OpenAlex: the day's budget is spent (X-RateLimit-Remaining-USD is 0); not retried", flush=True)
                return None
            if not (response.status_code == 404 and quiet):
                note_problem(place, response.status_code)
            if response.status_code in (401, 403):
                if "api.elsevier.com" in url and attempt < 2 and "AUTHENTICATION_ERROR" not in response.text:
                    # AUTHENTICATION_ERROR ("Requestor configuration settings insufficient") is Elsevier's fixed refusal
                    # of this key for that resource (7 Nov 2026 run): asking again does not change it
                    # a short loss of the VPN or a burst limit also answers 403: wait and ask again (twice)
                    if not elsevier_denial_shown:
                        elsevier_denial_shown.append(1)
                        print(f"    Elsevier answered HTTP {response.status_code}; Elsevier says: "
                              f"{response.text[:300].replace(chr(10), ' ')}  (asking again after a pause)", flush=True)
                    time.sleep((3, 10)[attempt])
                    continue
                print(f"    access denied (HTTP {response.status_code}): check the API key"
                      " (Scopus also needs the university network or an institutional token)")
                return None
            if response.status_code == 404 and quiet:
                return None
            if response.status_code not in (429, 500, 502, 503, 504):
                print(f"    request refused (HTTP {response.status_code}): {response.text[:300]}")
                return None
            print(f"    server busy (HTTP {response.status_code}), waiting {min(60, 2 ** attempt)} s"
                  f" (try {attempt + 1} of {tries})...", flush=True)
        time.sleep(min(60, 2 ** attempt))
    return None


def call_api(url, params=None, data=None, headers=None, json=None, quiet=False, tries=9):
    """Like fetch, but returns the answer as JSON (or None)."""
    response = fetch(url, params, data, headers, json, quiet, tries)
    if response is None:
        return None
    try:
        return response.json()
    except ValueError:
        print("    the server sent an unreadable answer")
        return None


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def clean_doi(doi):
    """'https://doi.org/10.1000/ABC' -> '10.1000/abc'"""
    doi = (doi or "").strip().lower()
    return re.sub(r"^(https?://)?(dx\.)?doi\.org/|^doi:", "", doi)


def paper_key(paper):
    """Two records are the same paper if they share a DOI, or (without DOI) title and year."""
    if paper.get("doi"):
        return paper["doi"]
    title = re.sub(r"[^a-z0-9]", "", str(paper.get("title", "")).lower())
    return f"{title}-{paper.get('year')}"


def short_citation(authors, year):
    """'Ana Fong; B Lee; C Diaz' and 2024 -> 'Fong et al. 2024'"""
    surnames = [name.split()[-1] for name in str(authors).split("; ") if name.strip()]
    if not surnames:
        return f"Unknown {year}"
    if len(surnames) == 1:
        return f"{surnames[0]} {year}"
    if len(surnames) == 2:
        return f"{surnames[0]} & {surnames[1]} {year}"
    return f"{surnames[0]} et al. {year}"


def as_date(value):
    """A date from 1_search.yaml (YAML reads 2026-10-13 as a date) or from text."""
    return value if isinstance(value, datetime.date) else datetime.date.fromisoformat(str(value))


def end_date():
    """The last day of the period every search covers (end_date in 1_search.yaml)."""
    if not hasattr(end_date, "value"):
        with open(TERMS_FILE, encoding="utf-8") as file:
            end_date.value = as_date(yaml.safe_load(file)["end_date"])
    return end_date.value


def period(search):
    """(first day or None, last day) of the period a search covers."""
    start = search.get("start_date")
    return (as_date(start) if start else None), end_date()


MONTHS = {name: number for number, name in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def iso_date(year, month="", day=""):
    """'2024', 'Mar' or '3', '5' -> '2024-03-05'. A missing month or day counts as the first,
    so a record dated only by year is never pushed past the end of the period."""
    try:
        year = int(str(year)[:4])
    except ValueError:
        return ""
    month = str(month or "").strip().lower()
    month = MONTHS.get(month[:3], month)
    try:
        return datetime.date(year, int(month or 1), int(day or 1)).isoformat()
    except ValueError:
        return datetime.date(year, 1, 1).isoformat()


def earliest(*dates):
    """The earliest of the dates given (empty ones ignored): a paper's first publication,
    online or in print, whichever database records it."""
    dates = [str(d)[:10] for d in dates if d]
    return min(dates) if dates else ""


def citations_per_year(citations, year):
    """Citations divided by the years from publication to the end of the search period
    (the last year counts as one), so the value doesn't change when the search is run again."""
    try:
        return round(int(citations) / (end_date().year - int(year) + 1), 2)
    except (TypeError, ValueError, ZeroDivisionError):
        return ""


def merge_sources(*values):
    """Join 'found_by' values without repeating any search."""
    sources = [s for value in values for s in str(value).split("; ") if s]
    return "; ".join(dict.fromkeys(sources))


def terms_regex(terms):
    """A pattern matching any of the terms, ignoring case. A term must start at the
    beginning of a word; '*' allows any ending."""
    parts = []
    for term in dict.fromkeys(terms):
        regex = re.escape(term).replace(r"\*", r"\w*")
        # A word boundary after a term that ends in a symbol, as in "X (formerly Twitter)",
        # would never match, so it's only added after a letter or digit.
        parts.append(r"\b" + regex + (r"\b" if re.search(r"\w$", term) else ""))
    return re.compile("|".join(parts), re.IGNORECASE)


def without_tags(text):
    """Abstracts from some databases come with HTML or XML tags; keep only the text."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def excluded_by_title(paper, search):
    title = paper.get("title", "").lower()
    return any(word.lower() in title for word in search.get("exclude_if_title_has", []))


# ---------------------------------------------------------------------------
# Building the queries from 1_search.yaml
# ---------------------------------------------------------------------------

def terms_for(line, blocks, use_extra):
    """All terms of the blocks on one 'combine' line, without repeats."""
    terms = []
    for name in line:
        terms += blocks[name].get("core", [])
        if use_extra:
            terms += blocks[name].get("extra", [])
    return list(dict.fromkeys(terms))


def mesh_for(line, blocks, use_extra):
    headings = []
    for name in line:
        headings += blocks[name].get("mesh", [])
        if use_extra:
            headings += blocks[name].get("mesh_extra", [])
    return headings


def quoted(term):
    """Multi-word terms are searched as exact phrases."""
    return term if re.fullmatch(r"[\w*]+", term) else f'"{term}"'


def title_only(search, line_number):
    return line_number == 0 and search.get("first_line_in_title_only")


def openalex_filter(search, blocks, use_extra):
    filters = []
    for i, line in enumerate(search["combine"]):
        field = "title.search" if title_only(search, i) else "title_and_abstract.search"
        words = dict.fromkeys(quoted(t.replace("*", "")) for t in terms_for(line, blocks, use_extra))
        filters.append(f"{field}:(" + " OR ".join(words) + ")")
    start, end = period(search)
    if start:
        filters.append(f"from_publication_date:{start}")
    filters.append(f"to_publication_date:{end}")
    if search.get("reviews_only"):
        filters.append("type:review")
    if "languages" in search:
        filters.append("language:" + "|".join(search["languages"]))
    return ",".join(filters)


def pubmed_query(search, blocks, use_extra):
    parts = []
    for i, line in enumerate(search["combine"]):
        tag = "ti" if title_only(search, i) else "tiab"
        words = [f"{quoted(t)}[{tag}]" for t in terms_for(line, blocks, use_extra)]
        words += [f'"{m}"[Mesh]' for m in mesh_for(line, blocks, use_extra)]
        parts.append("(" + " OR ".join(words) + ")")
    query = " AND ".join(parts)
    if search.get("exclude_if_title_has"):
        query += " NOT (" + " OR ".join(f"{quoted(w)}[ti]" for w in search["exclude_if_title_has"]) + ")"
    # [dp] is the publication date (print or online); [crdt], the day the record was added.
    start, end = period(search)
    first = f"{start:%Y/%m/%d}" if start else "1800/01/01"
    query += f' AND ("{first}"[dp] : "{end:%Y/%m/%d}"[dp]) AND ("1800/01/01"[crdt] : "{end:%Y/%m/%d}"[crdt])'
    if search.get("reviews_only"):
        query += " AND (Review[pt] OR Systematic Review[pt])"
    if "languages" in search:
        query += " AND (" + " OR ".join(f"{LANGUAGE_NAMES[c]}[la]" for c in search["languages"]) + ")"
    return query


def scopus_query(search, blocks, use_extra):
    parts = []
    for i, line in enumerate(search["combine"]):
        field = "TITLE" if title_only(search, i) else "TITLE-ABS-KEY"
        words = dict.fromkeys(quoted(t) for t in terms_for(line, blocks, use_extra))
        parts.append(f"{field}(" + " OR ".join(words) + ")")
    query = " AND ".join(parts)
    if search.get("exclude_if_title_has"):
        query += " AND NOT (" + " OR ".join(f"TITLE({quoted(w)})" for w in search["exclude_if_title_has"]) + ")"
    # Scopus filters publication dates by year only; the day the record was first loaded
    # into Scopus gives the end day (the final period check does the rest).
    start, end = period(search)
    if start:
        query += f" AND PUBYEAR > {start.year - 1}"
    query += f" AND PUBYEAR < {end.year + 1}"
    if not search.get("scopus_without_load_date"):
        query += f" AND ORIG-LOAD-DATE BEF {end + datetime.timedelta(days=1):%Y%m%d}"
    if search.get("reviews_only"):
        query += " AND DOCTYPE(re)"
    if "languages" in search:
        query += " AND (" + " OR ".join(f"LANGUAGE({LANGUAGE_NAMES[c]})" for c in search["languages"]) + ")"
    return query


def semantic_scholar_period(search):
    """('2024-01-01' or '', '2026-10-13'): Semantic Scholar's publicationDateOrYear range."""
    start, end = period(search)
    return (start.isoformat() if start else ""), end.isoformat()


def semantic_scholar_query(search, blocks, use_extra):
    """Semantic Scholar looks in titles and abstracts, with | for OR and + for AND.
    The period and reviews are separate parameters, shown here for the search log."""
    parts = []
    for line in search["combine"]:
        words = dict.fromkeys(quoted(re.sub(r"[()]", "", t)) for t in terms_for(line, blocks, use_extra))
        parts.append("(" + " | ".join(words) + ")")
    query = " + ".join(parts)
    query += " [published {}:{}]".format(*semantic_scholar_period(search))
    if search.get("reviews_only"):
        query += " [reviews only]"
    return query


def europe_pmc_query(search, blocks, use_extra):
    parts = []
    for i, line in enumerate(search["combine"]):
        field = "TITLE" if title_only(search, i) else "TITLE_ABS"
        words = dict.fromkeys(f"{field}:{quoted(t)}" for t in terms_for(line, blocks, use_extra))
        parts.append("(" + " OR ".join(words) + ")")
    query = " AND ".join(parts)
    if search.get("exclude_if_title_has"):
        query += " NOT (" + " OR ".join(f"TITLE:{quoted(w)}" for w in search["exclude_if_title_has"]) + ")"
    # FIRST_PDATE is the first publication date (print or online); FIRST_IDATE, the day the
    # record was added to Europe PMC.
    start, end = period(search)
    query += f" AND FIRST_PDATE:[{start or '1800-01-01'} TO {end}] AND FIRST_IDATE:[1800-01-01 TO {end}]"
    if search.get("reviews_only"):
        query += ' AND PUB_TYPE:"review"'
    if "languages" in search:
        query += " AND (" + " OR ".join(f"LANG:{LANGUAGE_CODES[c]}" for c in search["languages"]) + ")"
    return query


# ---------------------------------------------------------------------------
# OpenAlex
# ---------------------------------------------------------------------------

DOAJ_URL_BUDGET = 1800   # characters of address per query: DOAJ refuses over 4,094, and answered "502" to long queries at 3,300


def doaj_queries(search, blocks, use_extra):
    """DOAJ queries (Elasticsearch query string). Each line of the search becomes
    (title:(a OR b) OR abstract:(a OR b)), lines joined by AND, title only for the first line when the
    search says so. DOAJ has no wildcards, so a term with * is searched without it. A line with too many
    terms for one address is cut into several; a paper is in the search when any combination finds it.
    The period and language are filters in every query."""
    start, end = period(search)
    tail = f" AND bibjson.year:[{start.year if start else 1800} TO {end.year}]"
    if "languages" in search:
        tail += " AND bibjson.journal.language:(" + " OR ".join(c.upper() for c in search["languages"]) + ")"
    if search.get("exclude_if_title_has"):
        tail += " NOT title:(" + " OR ".join(quoted(w) for w in search["exclude_if_title_has"]) + ")"
    n = len(search["combine"])
    per_line = (DOAJ_URL_BUDGET - len(urllib.parse.quote(tail, safe=""))) // n

    def clause(words, i):
        joined = " OR ".join(words)
        return f"(title:({joined}))" if title_only(search, i) else f"(title:({joined}) OR abstract:({joined}))"

    options = []   # per line, the clauses that together cover its terms
    for i, line in enumerate(search["combine"]):
        terms = list(dict.fromkeys(quoted(t.replace("*", "")) for t in terms_for(line, blocks, use_extra)))
        chunks, current = [], []
        for term in terms:
            if current and len(urllib.parse.quote(clause(current + [term], i), safe="")) > per_line:
                chunks.append(current)
                current = []
            current.append(term)
        chunks.append(current)
        options.append([clause(c, i) for c in chunks])
    return [" AND ".join(combo) + tail for combo in itertools.product(*options)]


def doaj_query(search, blocks, use_extra):
    """The queries for the search log, one after another."""
    if search.get("reviews_only"):
        return "[reviews only: DOAJ can't filter them, so this database is skipped]"
    return "  ||  ".join(doaj_queries(search, blocks, use_extra))


def openalex_params(**params):
    params["select"] = ("id,doi,display_name,publication_year,publication_date,authorships,primary_location,"
                        "cited_by_count,open_access,best_oa_location,abstract_inverted_index,"
                        "ids,type,language,referenced_works")
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    if CONTACT_EMAIL:
        params["mailto"] = CONTACT_EMAIL
    return params


def openalex_budget():
    """Shows what is left of the day's OpenAlex budget (it resets at midnight UTC). Only fields whose
    names do not mention 'key' are printed. Costs nothing and is skipped without a key."""
    if not OPENALEX_API_KEY:
        return
    try:
        answer = session.get("https://api.openalex.org/rate-limit", params={"api_key": OPENALEX_API_KEY}, timeout=30)
        data = answer.json() if answer.status_code == 200 else {}
        shown = {k: v for k, v in data.items() if "key" not in k.lower() and not isinstance(v, (dict, list))}
        if shown:
            print("    OpenAlex budget: " + ", ".join(f"{k} {v}" for k, v in shown.items()))
    except (requests.RequestException, ValueError, AttributeError):
        pass


def search_openalex(search, blocks, use_extra):
    """Returns (number found, papers, problem or None)."""
    papers, cursor, found = [], "*", 0
    openalex_budget()
    while cursor:
        pace("openalex", 0.12)   # OpenAlex allows 10 requests a second without a key, 30 with one
        data = call_api(OPENALEX_URL, openalex_params(
            filter=openalex_filter(search, blocks, use_extra), cursor=cursor, **{"per-page": 100}))
        if data is None:
            return found, papers, "OpenAlex stopped answering before the download finished"
        found = data["meta"]["count"]
        papers += [paper_from_openalex(work) for work in data["results"]]
        cursor = data["meta"].get("next_cursor") if data["results"] else None
        if len(papers) % 2000 == 0 and cursor:
            print(f"    {len(papers)} of {found}...")
    return found, papers, None


def paper_from_openalex(work):
    open_access = work.get("open_access") or {}
    if not open_access.get("is_oa"):
        access = "closed"
    elif open_access.get("oa_status") == "green":
        access = "open_in_repository"
    else:
        access = "open"
    doi = clean_doi(work.get("doi"))
    source = (work.get("primary_location") or {}).get("source") or {}
    authors = ((a.get("author") or {}).get("display_name") for a in work.get("authorships") or [])
    return {
        "title": work.get("display_name") or "",
        "authors": "; ".join(filter(None, authors)),
        "year": work.get("publication_year") or "",
        "publication_date": work.get("publication_date") or "",
        "venue": source.get("display_name") or "",
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else work.get("id", ""),
        "citations": work.get("cited_by_count", 0),
        "access": access,
        "open_pdf_url": (work.get("best_oa_location") or {}).get("pdf_url") or open_access.get("oa_url") or "",
        "abstract": abstract_from_openalex(work.get("abstract_inverted_index")),
        "publication_type": work.get("type") or "",
        "language": work.get("language") or "",
        "pmid": ((work.get("ids") or {}).get("pmid") or "").rstrip("/").split("/")[-1],
        "openalex_id": (work.get("id") or "").split("/")[-1],
        "referenced_works": "; ".join(w.split("/")[-1] for w in work.get("referenced_works") or []),
    }


def abstract_from_openalex(word_positions):
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not word_positions:
        return ""
    by_position = {pos: word for word, positions in word_positions.items() for pos in positions}
    return " ".join(by_position[pos] for pos in sorted(by_position))


completion_gaps = []   # records OpenAlex could not complete in this run, for the summary at the end
openalex_gave_up = []  # filled when one batch fails every retry: OpenAlex is then skipped for the rest of the run


def complete_with_openalex(papers, name=""):
    """Records from the other databases lack some fields (citations, Scopus abstracts,
    reference lists, the online publication date). Find the same papers on OpenAlex by DOI
    and copy whatever is missing; the publication date kept is the earlier of the two."""
    missing = [p for p in papers.values()
               if p.get("doi") and not (p.get("openalex_id") and p.get("publication_date"))]
    if not missing:
        return
    if openalex_gave_up:
        print(f"  OpenAlex skipped ({len(missing)} records not completed): it did not answer earlier in this run")
        completion_gaps.append(f"{name}: {len(missing)} records not completed with OpenAlex data (dates, citations)")
        return
    print(f"  completing {len(missing)} records with OpenAlex data...")
    matched, progress, failed = 0, Progress("OpenAlex", len(missing)), 0
    for start in range(0, len(missing), 50):
        group = {p["doi"]: p for p in missing[start:start + 50]}
        progress.add(len(group))
        if openalex_gave_up:   # an earlier batch failed every retry (daily budget spent): do not wait again
            failed += len(group)
            continue
        data = call_api(OPENALEX_URL, openalex_params(filter="doi:" + "|".join(group), **{"per-page": 50}), tries=5)
        if data is None:
            failed += len(group)
            openalex_gave_up.append(1)
            print("    OpenAlex did not answer after several tries (usually its daily budget is spent, reset at "
                  "21:00 Brasilia): skipping it for the rest of this run; --complete adds the data later")
        for work in (data or {}).get("results", []):
            extra = paper_from_openalex(work)
            paper = group.get(extra["doi"])
            if paper:
                matched += 1
                paper["publication_date"] = earliest(paper.get("publication_date"), extra["publication_date"])
                for field, value in extra.items():
                    if value and not paper.get(field):
                        paper[field] = value
    print(f"    {matched} matched on OpenAlex")
    if failed:
        print(f"    OpenAlex did not answer for {failed} of {len(missing)} records: run the same command again later")
        completion_gaps.append(f"{name}: {failed} records not completed with OpenAlex data (dates, citations)")


# ---------------------------------------------------------------------------
# PubMed
# ---------------------------------------------------------------------------

def pubmed_params(**fields):
    fields["db"] = "pubmed"
    if NCBI_API_KEY:
        fields["api_key"] = NCBI_API_KEY
    if CONTACT_EMAIL:
        fields["email"] = CONTACT_EMAIL
    fields["tool"] = NCBI_TOOL   # NCBI asks that tool and email be registered with it (see the Search APIs Playbook)
    return fields


def search_pubmed(search, blocks, use_extra):
    """Returns (number found, papers, problem or None)."""
    data = call_api(PUBMED_URL + "esearch.fcgi", data=pubmed_params(
        term=pubmed_query(search, blocks, use_extra), retmax=PUBMED_LIMIT, retmode="json"))
    if data is None:
        return 0, [], "PubMed did not answer the search"
    found = int(data["esearchresult"]["count"])
    ids = data["esearchresult"]["idlist"]
    if found > PUBMED_LIMIT:
        print(f"    PubMed found {found}; only the first {PUBMED_LIMIT} can be downloaded")

    papers, problem = [], None
    for start in range(0, len(ids), 200):
        response = fetch(PUBMED_URL + "efetch.fcgi",
                         data=pubmed_params(id=",".join(ids[start:start + 200]), retmode="xml"))
        if response is None:
            problem = "some PubMed records could not be downloaded"
            continue
        try:
            articles = ET.fromstring(response.content).findall(".//PubmedArticle")
        except ET.ParseError:
            problem = "some PubMed records could not be read"
            continue
        papers += [paper_from_pubmed(article) for article in articles]
        time.sleep(0.12 if NCBI_API_KEY else 0.4)   # PubMed's request-rate limits
    return found, papers, problem


def paper_from_pubmed(article):
    def text(path):
        node = article.find(path)
        return "".join(node.itertext()).strip() if node is not None else ""

    authors = [" ".join(filter(None, [a.findtext("ForeName"), a.findtext("LastName")]))
               or a.findtext("CollectiveName") or ""
               for a in article.findall(".//AuthorList/Author")]
    ids = {i.get("IdType"): i.text for i in article.findall(".//PubmedData/ArticleIdList/ArticleId")}
    doi = clean_doi(ids.get("doi"))
    pmc = ids.get("pmc") or ""
    pmid = text(".//MedlineCitation/PMID")
    return {
        "title": text(".//ArticleTitle"),
        "authors": "; ".join(authors),
        "year": text(".//JournalIssue/PubDate/Year") or text(".//JournalIssue/PubDate/MedlineDate")[:4],
        # The earlier of the issue date and the online (electronic) date.
        "publication_date": earliest(
            iso_date(text(".//JournalIssue/PubDate/Year") or text(".//JournalIssue/PubDate/MedlineDate")[:4],
                     text(".//JournalIssue/PubDate/Month"), text(".//JournalIssue/PubDate/Day")),
            iso_date(text(".//ArticleDate/Year"), text(".//ArticleDate/Month"), text(".//ArticleDate/Day"))),
        "venue": text(".//Journal/Title"),
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        "access": "open_in_repository" if pmc else "",
        "open_pdf_url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/" if pmc else "",
        "abstract": " ".join("".join(p.itertext()) for p in article.findall(".//Abstract/AbstractText")),
        "publication_type": "; ".join(t.text or "" for t in article.findall(".//PublicationType")),
        "language": text(".//Language"),
        "pmid": pmid,
    }


# ---------------------------------------------------------------------------
# Scopus
# ---------------------------------------------------------------------------

def search_scopus(search, blocks, use_extra):
    """Returns (number found, papers, problem or None)."""
    if not ELSEVIER_API_KEY:
        return 0, [], "skipped: ELSEVIER_API_KEY is not set"
    headers = {"X-ELS-APIKey": ELSEVIER_API_KEY, "Accept": "application/json"}
    if ELSEVIER_INST_TOKEN:
        headers["X-ELS-Insttoken"] = ELSEVIER_INST_TOKEN

    # If Scopus rejects the load-date limit as malformed, search by publication year only:
    # the final period check still applies the end day, and the log shows the query used.
    try:
        probe = session.get(SCOPUS_URL, params={"query": scopus_query(search, blocks, use_extra), "count": 1},
                            headers=headers, timeout=90)
        if probe.status_code == 400:
            print("    Scopus refused the load-date limit; searching by publication year only")
            search["scopus_without_load_date"] = True
    except requests.RequestException:
        pass

    # The STANDARD view allows up to 200 results a request (the COMPLETE view, 25): one test request
    # decides, so a search needs 8 times fewer requests of the weekly quota. Refused: back to 25.
    size = 25
    try:
        test = session.get(SCOPUS_URL, params={"query": scopus_query(search, blocks, use_extra), "count": 200,
                                               "field": "dc:title"}, headers=headers, timeout=90)
        if test.status_code == 200:
            size = 200
        else:
            print(f"    Scopus refused 200 results a request (HTTP {test.status_code}); using 25")
    except requests.RequestException:
        pass

    papers, found, start = [], 0, 0
    while start < SCOPUS_LIMIT:
        pace("scopus", 0.2)   # Scopus allows 9 requests a second
        data = call_api(SCOPUS_URL, params={
            "query": scopus_query(search, blocks, use_extra),
            "start": start,
            "count": size,
            "field": "dc:title,dc:creator,prism:publicationName,prism:coverDate,prism:doi,"
                     "citedby-count,subtype,openaccess",
        }, headers=headers)
        if data is None:
            return found, papers, "Scopus stopped answering before the download finished"
        results = data.get("search-results", {})
        found = int(results.get("opensearch:totalResults", 0))
        entries = [e for e in results.get("entry", []) if "error" not in e]
        papers += [paper_from_scopus(e) for e in entries]
        if len(entries) < size:
            break
        start += size
    if found > SCOPUS_LIMIT:
        print(f"    Scopus found {found}; only the first {SCOPUS_LIMIT} can be downloaded")
    return found, papers, None


def paper_from_scopus(entry):
    doi = clean_doi(entry.get("prism:doi"))
    return {
        "title": entry.get("dc:title") or "",
        "authors": entry.get("dc:creator") or "",
        "year": (entry.get("prism:coverDate") or "")[:4],
        "publication_date": (entry.get("prism:coverDate") or "")[:10],   # the issue date
        "venue": entry.get("prism:publicationName") or "",
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else "",
        "citations": entry.get("citedby-count") or "",
        "access": "open" if entry.get("openaccess") == "1" else "",
        "publication_type": entry.get("subtype") or "",
    }


# ---------------------------------------------------------------------------
# Semantic Scholar
# ---------------------------------------------------------------------------

def semantic_scholar_headers():
    return {"x-api-key": SEMANTIC_SCHOLAR_API_KEY} if SEMANTIC_SCHOLAR_API_KEY else {}


def search_semantic_scholar(search, blocks, use_extra):
    """Returns (number found, papers, problem or None)."""
    query = semantic_scholar_query(search, blocks, use_extra).split(" [")[0]
    params = {"query": query, "fields": "title,abstract,authors,year,publicationDate,venue,externalIds,"
                                         "citationCount,openAccessPdf,isOpenAccess",
              "publicationDateOrYear": "{}:{}".format(*semantic_scholar_period(search))}
    if search.get("reviews_only"):
        params["publicationTypes"] = "Review"
    if "languages" in search:
        print("    note: Semantic Scholar can't filter by language")

    papers, found = [], 0
    while True:
        data = call_api(SEMANTIC_SCHOLAR_URL + "search/bulk", params=params, headers=semantic_scholar_headers())
        if data is None:
            return found, papers, "Semantic Scholar stopped answering before the download finished"
        found = data.get("total", 0)
        papers += [paper_from_semantic_scholar(p) for p in data.get("data") or []]
        if not data.get("token"):
            break
        params["token"] = data["token"]
        time.sleep(1)   # Semantic Scholar allows about one request per second

    # Semantic Scholar can't search titles only, so that rule is checked here.
    for i, line in enumerate(search["combine"]):
        if title_only(search, i):
            pattern = terms_regex(terms_for(line, blocks, use_extra))
            papers = [p for p in papers if pattern.search(p["title"])]
    return found, papers, None


def paper_from_semantic_scholar(paper):
    ids = paper.get("externalIds") or {}
    doi = clean_doi(ids.get("DOI"))
    pdf = (paper.get("openAccessPdf") or {}).get("url") or ""
    return {
        "title": paper.get("title") or "",
        "authors": "; ".join(a.get("name", "") for a in paper.get("authors") or []),
        "year": paper.get("year") or "",
        "publication_date": paper.get("publicationDate") or iso_date(paper.get("year") or ""),
        "venue": paper.get("venue") or "",
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else f"https://www.semanticscholar.org/paper/{paper.get('paperId', '')}",
        "citations": paper.get("citationCount") or "",
        "access": "open" if paper.get("isOpenAccess") else "",
        "open_pdf_url": pdf,
        "abstract": paper.get("abstract") or "",
        # No publication type: Semantic Scholar often labels research articles as
        # editorials or comments, and the not-papers rule would then drop them.
        "pmid": ids.get("PubMed") or "",
    }


# ---------------------------------------------------------------------------
# Europe PMC
# ---------------------------------------------------------------------------

def search_europe_pmc(search, blocks, use_extra):
    """Returns (number found, papers, problem or None)."""
    papers, found, cursor = [], 0, "*"
    while True:
        pace("europe_pmc", 0.2)   # no official limit found; about 10 a second is quoted: stay far below
        data = call_api(EUROPE_PMC_URL + "searchPOST", data={
            "query": europe_pmc_query(search, blocks, use_extra), "format": "json",
            "resultType": "core", "pageSize": 1000, "cursorMark": cursor})
        if data is None:
            return found, papers, "Europe PMC stopped answering before the download finished"
        found = data.get("hitCount", 0)
        results = data.get("resultList", {}).get("result", [])
        papers += [paper_from_europe_pmc(r) for r in results]
        next_cursor = data.get("nextCursorMark")
        if not results or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return found, papers, None


def paper_from_europe_pmc(record):
    doi = clean_doi(record.get("doi"))
    journal = ((record.get("journalInfo") or {}).get("journal") or {}).get("title") or ""
    if not journal and record.get("source") == "PPR":
        journal = ((record.get("bookOrReportDetails") or {}).get("publisher") or "") + " (preprint)"
    authors = (record.get("authorString") or "").rstrip(".").split(", ")
    pmcid = record.get("pmcid") or ""
    return {
        "title": without_tags(record.get("title")).rstrip("."),
        "authors": "; ".join(a for a in authors if a),
        "year": record.get("pubYear") or "",
        "publication_date": record.get("firstPublicationDate") or iso_date(record.get("pubYear") or ""),
        "venue": journal,
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else f"https://europepmc.org/article/{record.get('source')}/{record.get('id')}",
        "citations": record.get("citedByCount") or "",
        "access": "open" if record.get("isOpenAccess") == "Y" else "",
        "open_pdf_url": f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else "",
        "abstract": without_tags(record.get("abstractText")),
        "publication_type": "; ".join((record.get("pubTypeList") or {}).get("pubType") or []),
        "language": record.get("language") or "",
        "pmid": record.get("pmid") or "",
    }


# ---------------------------------------------------------------------------
# DOAJ
# ---------------------------------------------------------------------------

def doaj_page(address, page, size):
    """One page of DOAJ results, or None. DOAJ answers HTTP 502 for a few pages (a record it cannot
    serialise), and always for the same page, so waiting does not help: two tries, then None."""
    for attempt in range(2):
        try:
            response = session.get(address, params={"page": page, "pageSize": size}, timeout=90)
            if response.status_code == 200:
                return response.json()
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2)
    return None


def search_doaj(search, blocks, use_extra):
    """Returns (number found, papers, problem or None). DOAJ metadata is CC0, needs no key and allows
    two requests a second; it covers open access journals only. When a page of 100 fails, its records
    are asked for one at a time, and the few DOAJ cannot return are counted in the problem."""
    if search.get("reviews_only"):
        print("    note: DOAJ can't filter by article type, so it is skipped for this search")
        return 0, [], None
    papers, seen, lost = [], set(), 0

    def keep(data):
        for record in (data or {}).get("results") or []:
            if record.get("id") not in seen:
                seen.add(record.get("id"))
                papers.append(paper_from_doaj(record))

    for query in doaj_queries(search, blocks, use_extra):
        address = DOAJ_URL + urllib.parse.quote(query, safe="")
        page, total = 1, None
        while total is None or (page - 1) * 100 < total:
            data = doaj_page(address, page, 100)
            time.sleep(0.6)
            if data is not None:
                total = data.get("total", 0)
                keep(data)
            elif total is None:   # the very first page failed: ask for the count alone
                first = doaj_page(address, 1, 1)
                if first is None:
                    return len(seen), papers, "DOAJ stopped answering before the download finished"
                total = first.get("total", 0)
                for number in range((page - 1) * 100 + 1, min(page * 100, total) + 1):
                    one = doaj_page(address, number, 1)
                    lost += one is None
                    keep(one)
                    time.sleep(0.6)
            else:
                for number in range((page - 1) * 100 + 1, min(page * 100, total) + 1):
                    one = doaj_page(address, number, 1)
                    lost += one is None
                    keep(one)
                    time.sleep(0.6)
            page += 1
    problem = f"DOAJ could not return {lost} records it lists (its server answers 502 for them)" if lost else None
    return len(seen), papers, problem


def paper_from_doaj(record):
    b = record.get("bibjson") or {}
    ids = {i.get("type"): i.get("id") for i in b.get("identifier") or []}
    doi = clean_doi(ids.get("doi"))
    journal = b.get("journal") or {}
    links = [l.get("url") for l in b.get("link") or [] if l.get("url")]
    return {
        "title": without_tags(b.get("title")).rstrip("."),
        "authors": "; ".join(a.get("name", "") for a in b.get("author") or [] if a.get("name")),
        "year": b.get("year") or "",
        "publication_date": iso_date(b.get("year") or "", b.get("month") or ""),
        "venue": journal.get("title") or "",
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else (links[0] if links else ""),
        "access": "open",
        "abstract": without_tags(b.get("abstract")),
        "publication_type": "",
        "language": "; ".join(journal.get("language") or []),
    }


# ---------------------------------------------------------------------------
# CORE (api.core.ac.uk, v3): searched on request only (--databases core), not one of the default databases
# ---------------------------------------------------------------------------

CORE_MIN_GAP = 3.0        # seconds between requests: slower than any tier's per-minute limit (10 to 25)
CORE_PAGE = 100           # CORE returns at most 100 records per request
CORE_OFFSET_LIMIT = 9900  # a simple search cannot page past 10,000 hits: a bigger one is split by year
core_last_call = [0.0]


def core_term(term):
    """A term as CORE accepts it. A word may end in * (title:semag* works). A phrase goes in quotes, and inside
    quotes CORE does not expand * and reads / as the start of a regular expression (HTTP 500 in tests), so in
    phrases * is dropped (a phrase such as "weight loss drug*" then finds only the singular: a limit of this
    database) and / and brackets become spaces."""
    if re.fullmatch(r"[\w*]+", term):
        return term
    phrase = re.sub(r"\s+", " ", re.sub(r"[*/()]", " ", term)).strip()
    return f'"{phrase}"'


def core_query(search, blocks, use_extra, years=None):
    """CORE query. CORE needs the flat form: title:a OR abstract:a OR ... for every term, lines joined by AND,
    then yearPublished>=X AND yearPublished<=Y. Groups such as title:(a OR b), or brackets around the year
    filter, gave wrong counts in tests. Multi-word terms are exact phrases. CORE has no filter for the
    language of a paper, so a search's language list is not applied here (and reviews_only is not either:
    CORE is only used for searches that have neither)."""
    start, end = period(search)
    first = start.year if start else None
    last = end.year
    if years:
        first, last = years
    lines = []
    for i, line in enumerate(search["combine"]):
        terms = list(dict.fromkeys(core_term(t) for t in terms_for(line, blocks, use_extra)))
        fields = ["title"] if title_only(search, i) else ["title", "abstract"]
        lines.append("(" + " OR ".join(f"{f}:{t}" for t in terms for f in fields) + ")")
    query = " AND ".join(lines)
    if first:
        query += f" AND yearPublished>={first}"
    return query + f" AND yearPublished<={last}"


def core_query_log(search, blocks, use_extra):
    return core_query(search, blocks, use_extra)


def core_wait_until(stamp, default=60):
    """Seconds to wait until the time CORE gives in X-RateLimit-Retry-After (ISO time), plus a margin."""
    try:
        when = datetime.datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S%z")
        return max(1, (when - datetime.datetime.now(datetime.timezone.utc)).total_seconds() + 2)
    except (TypeError, ValueError):
        return default


def core_page(query, offset):
    """One page (up to 100 works) or None. Spaced by CORE_MIN_GAP; follows the rate-limit headers: when
    few tokens remain it waits for the reset time CORE states; on HTTP 429 it waits as told."""
    headers = {"Authorization": f"Bearer {CORE_API_KEY}"} if CORE_API_KEY else {}
    for attempt in range(4):
        wait = CORE_MIN_GAP - (time.time() - core_last_call[0])
        if wait > 0:
            time.sleep(wait)
        try:
            response = session.post(CORE_URL, json={"q": query, "limit": CORE_PAGE, "offset": offset},
                                    headers=headers, timeout=120)
        except requests.RequestException:
            core_last_call[0] = time.time()
            time.sleep(20)
            continue
        core_last_call[0] = time.time()
        remaining = response.headers.get("X-RateLimit-Remaining")
        reset = response.headers.get("X-RateLimit-Retry-After")
        if response.status_code == 200:
            if remaining is not None and remaining.isdigit() and int(remaining) <= 3:
                time.sleep(min(core_wait_until(reset), 300))
            try:
                return response.json()
            except ValueError:
                return None
        if response.status_code == 429:
            time.sleep(min(core_wait_until(reset), 600))
        elif response.status_code >= 500:
            time.sleep(20)
        else:
            print(f"    CORE answered HTTP {response.status_code}: {response.text[:200]}")
            return None
    return None


def search_core(search, blocks, use_extra):
    """Returns (number found, papers, problem or None). Needs CORE_API_KEY (works without, with a much
    lower daily limit). A search that CORE says has more than 9,900 hits is split by year."""
    if search.get("reviews_only"):
        print("    note: CORE can't filter by article type, so it is skipped for this search")
        return 0, [], None
    start, end = period(search)
    papers, seen = [], set()
    ranges = [None]
    probe = core_page(core_query(search, blocks, use_extra), 0)
    if probe is None:
        return 0, [], "CORE did not answer"
    if probe.get("totalHits", 0) > CORE_OFFSET_LIMIT:
        first = start.year if start else 1900
        ranges = [(y, y) for y in range(first, end.year + 1)]
    for years in ranges:
        query = core_query(search, blocks, use_extra, years)
        data, offset, total = (probe if years is None else None), 0, None
        while total is None or offset < total:
            if data is None:
                data = core_page(query, offset)
                if data is None:
                    return len(seen), papers, "CORE stopped answering before the download finished"
            total = data.get("totalHits", 0)
            if total > CORE_OFFSET_LIMIT and years is not None:
                return len(seen), papers, f"CORE lists {total} works for {years[0]} alone: more than one search can page through"
            for record in data.get("results") or []:
                if record.get("id") not in seen:
                    seen.add(record.get("id"))
                    papers.append(paper_from_core(record))
            offset += CORE_PAGE
            data = None
    return len(seen), papers, None


def paper_from_core(record):
    journals = [j.get("title") for j in record.get("journals") or [] if j.get("title")]
    language = record.get("language")
    doi = clean_doi(record.get("doi"))
    links = [l.get("url") for l in record.get("links") or [] if l.get("url")]
    year = record.get("yearPublished") or ""
    return {
        "title": without_tags(record.get("title")).rstrip("."),
        "authors": "; ".join(a.get("name", "") for a in record.get("authors") or [] if a.get("name")),
        "year": year,
        "publication_date": (record.get("publishedDate") or "")[:10],
        "venue": journals[0] if journals else (record.get("publisher") or ""),
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else (record.get("downloadUrl") or (links[0] if links else "")),
        "access": "open" if record.get("downloadUrl") else "",
        "abstract": without_tags(record.get("abstract")),
        "publication_type": record.get("documentType") or "",
        "language": language.get("code", "") if isinstance(language, dict) else (language or ""),
    }


# ---------------------------------------------------------------------------
# Web of Science Starter API: searched on request only (--databases wos). It returns no abstracts (the
# abstract is filled later by --abstracts, from DOI or title) and, on the Free Trial plan, no times-cited.
# ---------------------------------------------------------------------------

WOS_PAGE = 50            # most records a request returns
WOS_MIN_GAP = 1.2        # seconds between requests: the Free Trial plan allows 1 a second
wos_last_call = [0.0]


def wos_query(search, blocks, use_extra):
    """Web of Science query: TS= (topic: title, abstract and keywords) for every line, or TI= (title) for a line the
    search limits to the title; lines joined by AND; PY= the years; LA= the languages; DT=Review for reviews-only
    searches. Multi-word terms are exact phrases; * stays (Web of Science expands it)."""
    start, end = period(search)
    lines = []
    for i, line in enumerate(search["combine"]):
        terms = list(dict.fromkeys(quoted(t) for t in terms_for(line, blocks, use_extra)))
        lines.append(("TI" if title_only(search, i) else "TS") + "=(" + " OR ".join(terms) + ")")
    query = " AND ".join(lines)
    query += f" AND PY=({start.year if start else 1900}-{end.year})"
    if "languages" in search:
        query += " AND LA=(" + " OR ".join(LANGUAGE_NAMES[c] for c in search["languages"]) + ")"
    if search.get("reviews_only"):
        query += " AND DT=(Review)"
    if search.get("exclude_if_title_has"):
        query += " NOT TI=(" + " OR ".join(quoted(w) for w in search["exclude_if_title_has"]) + ")"
    return query


def wos_page(query, page, size):
    """One page (up to 50 records) or (None, remaining requests today). Spaced by WOS_MIN_GAP; on HTTP 512 or 5xx it
    waits and asks again (twice); on 429 it stops: the day's quota or the per-second limit is used up."""
    headers = {"X-ApiKey": WOS_API_KEY, "Accept": "application/json"}
    remaining = None
    for attempt in range(3):
        wait = WOS_MIN_GAP - (time.time() - wos_last_call[0])
        if wait > 0:
            time.sleep(wait)
        try:
            response = session.get(WOS_URL, params={"q": query, "db": "WOS", "limit": size, "page": page},
                                   headers=headers, timeout=90)
        except requests.RequestException:
            wos_last_call[0] = time.time()
            time.sleep(10)
            continue
        wos_last_call[0] = time.time()
        left = response.headers.get("x-ratelimit-remaining-day")
        remaining = int(left) if left and left.isdigit() else remaining
        if response.status_code == 200:
            try:
                return response.json(), remaining
            except ValueError:
                return None, remaining
        if response.status_code == 429:
            print("    Web of Science: limit reached (429); the daily quota is 50 requests")
            return None, remaining
        if response.status_code in (401, 403):
            print(f"    Web of Science refused the key (HTTP {response.status_code}): is the application subscribed and approved?")
            return None, remaining
        if response.status_code == 512 or response.status_code >= 500:
            time.sleep(5)
            continue
        print(f"    Web of Science answered HTTP {response.status_code}: {response.text[:200]}")
        return None, remaining
    return None, remaining


def search_wos(search, blocks, use_extra):
    """Returns (number found, papers, problem or None). Needs WOS_API_KEY. The Free Trial plan allows 50 requests a
    day: a search of more than 50 pages cannot finish in one day (the problem says how many were downloaded)."""
    if not WOS_API_KEY:
        return 0, [], "skipped: WOS_API_KEY is not set"
    query = wos_query(search, blocks, use_extra)
    papers, page, total, remaining = [], 1, None, None
    while total is None or (page - 1) * WOS_PAGE < total:
        if remaining is not None and remaining <= 1:
            return total or 0, papers, f"Web of Science: the day's quota is used up after {page - 1} pages; run again tomorrow"
        data, remaining = wos_page(query, page, WOS_PAGE)
        if data is None:
            return total or 0, papers, f"Web of Science stopped answering after {page - 1} pages"
        total = (data.get("metadata") or {}).get("total", 0)
        papers += [paper_from_wos(h) for h in data.get("hits") or []]
        page += 1
    return total, papers, None


def paper_from_wos(hit):
    source = hit.get("source") or {}
    ids = hit.get("identifiers") or {}
    doi = clean_doi(ids.get("doi"))
    authors = (hit.get("names") or {}).get("authors") or []
    links = hit.get("links") or {}
    return {
        "title": without_tags(hit.get("title")).rstrip("."),
        "authors": "; ".join(a.get("displayName") or a.get("wosStandard") or "" for a in authors if isinstance(a, dict)),
        "year": source.get("publishYear") or "",
        "publication_date": "",
        "venue": source.get("sourceTitle") or "",
        "doi": doi,
        "url": f"https://doi.org/{doi}" if doi else (links.get("record") or ""),
        "access": "",
        "abstract": "",
        "publication_type": "; ".join(hit.get("types") or []),
        "language": "",
    }


# ---------------------------------------------------------------------------
# Filling in missing abstracts
# ---------------------------------------------------------------------------

# Answers of Elsevier and Springer by DOI, kept for the whole run: the same paper often
# appears in several searches, and both services count every request against a quota.
looked_up = {}
elsevier_access_cache = {}
elsevier_notes = []         # why an Elsevier service said no, when it says so (for example, quota used up)

CACHE_FILE = os.path.join(PAPERS_DIR, "cache", "abstract_lookup_cache.jsonl")    # every lookup answer, so a stopped run resumes
REPORT_FILE = os.path.join(PAPERS_DIR, "logs", "abstract_lookup_report.csv")    # abstracts found by title or on a web page, to audit
cache_lock = threading.Lock()
lookup_cache = {}          # "source|identifier" -> abstract found there ('' = the source has none)
unavailable = set()        # sources that stopped answering during this run
# Semantic Scholar by title answers 429 in short bursts even at a gentle pace (test of 10 Nov 2026: 2 of 10 at one
# request every 2 s, with no Retry-After header). So it waits longer between tries and is dropped only after several
# papers in a row fail every try, not after one.
PATIENT_SOURCES = {"title_semantic_scholar": {"waits": (5, 15, 30, 60), "drop_after": 5},
                   # OpenAlex answers 429 also when requests come too fast, with budget left (11 Nov 2026):
                   # wait and go on, and drop it only after 5 papers in a row fail every try
                   "title_openalex": {"waits": (2, 5, 15, 30), "drop_after": 5}}
failed_in_a_row = {}       # patient source -> papers in a row that failed every try
failed_papers = set()      # patient sources that left some paper unanswered (not dropped): no 'not_found' for them
failed_lookups = collections.Counter()   # first part of the cache key (the place) -> papers whose lookup failed
run_report = []            # one entry per search: what each place did (printed by print_run_summary at the end)
report_rows = []
known = {}                 # abstracts already in 1_search/*.csv: {"doi": {...}, "title": {title key: [(year, abstract)]}}


def title_key(text):
    """A title reduced to its letters and digits, without accents or case, to compare titles
    from different databases."""
    text = unicodedata.normalize("NFKD", without_tags(text).lower())
    return re.sub(r"[\W_]+", "", "".join(c for c in text if not unicodedata.combining(c)))


def same_paper(row, title, year, doi=""):
    """The record found by title is the paper wanted: the same title, letter for letter, a
    year within one of ours (print and online dates often differ by a year), and not a different
    DOI (generic titles such as "Editor's Choice" belong to many papers). Nothing looser:
    a wrong abstract is worse than none."""
    wanted = title_key(row.get("title"))
    if not wanted or wanted != title_key(title):
        return False
    if row.get("doi") and doi and clean_doi(doi) != row["doi"]:
        return False
    try:
        return abs(int(row["year"]) - int(str(year)[:4])) <= 1
    except (KeyError, TypeError, ValueError):
        return True


# Text that is not an abstract, however it got into the abstract field. The rules are few
# and exact on purpose: a real abstract must never be removed.
PLACEHOLDER_WHOLE = re.compile(r"(none|n/?a|nil|null|not available|unavailable|not applicable)", re.I)
PLACEHOLDER_START = re.compile(r"(no abstract|abstract\s+(is\s+)?(not\s+|un)available|abstract\s+not\s+provided)", re.I)
rejected_rows = []         # abstracts removed in this run, listed in REJECTED_FILE
REJECTED_FILE = os.path.join(PAPERS_DIR, "abstract_rejected.csv")
BACKUP_DIR = os.path.join("old", "search_before_cleaning_abstracts")


def not_an_abstract(text, title=""):
    """Why this text cannot be an abstract, or '' if it may be one:
      no letters         only punctuation or numbers (',' or '-')
      placeholder        the database's way of saying there is none ('None', 'N/A',
                         'No abstract available...')
      same as title      the title repeated
    """
    text = without_tags(text)
    plain = re.sub(r"^[\W_]+|[\W_]+$", "", text)
    if not re.search(r"[^\W\d_]", text):
        return "no letters"
    if PLACEHOLDER_WHOLE.fullmatch(plain) or PLACEHOLDER_START.match(plain):
        return "placeholder"
    if title and title_key(text) == title_key(title):
        return "same as title"
    return ""


def remove_non_abstracts(rows, name):
    """Empty the abstract of every row whose text is not an abstract (see not_an_abstract), so
    the paper counts as without one and is looked for again. Each removal is listed in
    abstract_rejected.csv. The search file is first copied to old/ (once)."""
    count = 0
    for row in rows:
        reason = not_an_abstract(row.get("abstract"), row.get("title")) if row.get("abstract") else ""
        if reason:
            rejected_rows.append([datetime.date.today().isoformat(), name, row.get("title", ""), row.get("doi", ""),
                                  row.get("abstract_source", ""), reason, row["abstract"][:300]])
            row["abstract"], row["abstract_source"] = "", ""
            count += 1
    path = os.path.join(PAPERS_DIR, f"{name}.csv")
    if count and os.path.exists(path) and not os.path.exists(os.path.join(BACKUP_DIR, f"{name}.csv")):
        os.makedirs(BACKUP_DIR, exist_ok=True)
        shutil.copy2(path, os.path.join(BACKUP_DIR, f"{name}.csv"))
    if count:
        print(f"  {count} texts that are not abstracts removed (listed in {REJECTED_FILE})")


def save_rejected_report():
    if not rejected_rows:
        return
    is_new = not os.path.exists(REJECTED_FILE)
    with open(REJECTED_FILE, "a", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["date", "search", "title", "doi", "source", "reason", "abstract_text"])
        writer.writerows(rejected_rows)
    rejected_rows.clear()


SHARED_FILE = os.path.join(PAPERS_DIR, "logs", "abstract_shared_report.csv")


def save_shared_report():
    """The same abstract text under different works cannot be right for all of them (a site's
    boilerplate, spam pages, a book's introduction copied to every chapter, a peer review that
    repeats the reviewed paper's abstract). They are listed for checking, not removed: some are
    the same work under variant titles, whose abstract is real. Written without the texts."""
    csv.field_size_limit(10**9)
    groups = {}
    for path in sorted(glob.glob(os.path.join(PAPERS_DIR, "*.csv"))):
        if os.path.basename(path) in ("search_record.csv", "outside_period.csv", os.path.basename(REJECTED_FILE)):
            continue
        with open(path, encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("abstract"):
                    groups.setdefault(title_key(row["abstract"]), {}).setdefault(paper_key(row), (path, row))
    shared = [g for g in groups.values() if len({title_key(r.get("title")) for _, r in g.values()}) > 1]
    os.makedirs(os.path.dirname(SHARED_FILE), exist_ok=True)
    with open(SHARED_FILE, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["group", "titles_in_group", "title", "doi", "year", "search_file", "abstract_source", "abstract_length"])
        for number, group in enumerate(sorted(shared, key=len, reverse=True), 1):
            for path, row in group.values():
                writer.writerow([number, len(group), row.get("title", ""), row.get("doi", ""), row.get("year", ""),
                                 os.path.basename(path), row.get("abstract_source", ""), len(row["abstract"])])
    print(f"Same abstract text under different titles: {len(shared)} groups listed in {SHARED_FILE} (not removed).")


def load_cache():
    if lookup_cache or not os.path.exists(CACHE_FILE):
        return
    with open(CACHE_FILE, encoding="utf-8") as file:
        for line in file:
            try:
                entry = json.loads(line)
                lookup_cache[entry["key"]] = entry["abstract"]
            except (ValueError, KeyError):
                pass   # a half-written last line of a stopped run


def cached(key, lookup):
    """lookup() -> (abstract, ok). Answers are kept in CACHE_FILE, so running again, or after
    a stop, doesn't repeat them. An answer is kept only when the source really answered."""
    with cache_lock:
        load_cache()
        if key in lookup_cache:
            return lookup_cache[key]
    abstract, ok = lookup()
    if not ok:
        with cache_lock:
            failed_lookups[key.split("|", 1)[0]] += 1
    if ok:
        with cache_lock:
            lookup_cache[key] = abstract
            os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
            with open(CACHE_FILE, "a", encoding="utf-8") as file:
                file.write(json.dumps({"key": key, "abstract": abstract}) + "\n")
    return abstract


pace_lock = threading.Lock()
next_slot = {}


def pace(key, seconds):
    """Wait so that requests to the same place are at least `seconds` apart, whatever the
    number of threads. The intervals used are well below what each service publishes."""
    with pace_lock:
        now = time.time()
        slot = max(now, next_slot.get(key, 0))
        next_slot[key] = slot + seconds
    time.sleep(max(0, slot - now))


def light_call(source, url, params=None, headers=None, text=False, interval=0.1):
    """One lookup of one paper. Returns (answer or None, ok). ok is False when the service
    could not be reached or kept refusing (busy, or access denied): the paper's abstract is then
    unknown, not absent, and the source is dropped for the rest of the run (it has already been
    asked four times, with growing waits). A paper the service doesn't know (HTTP 404) or a
    request it can't read (400) is a plain 'no': ok stays True."""
    if source in unavailable:
        return None, False
    patient = PATIENT_SOURCES.get(source)
    waits = patient["waits"] if patient else (1, 2, 4, 8)
    for attempt in range(len(waits)):
        pace(source, interval)
        try:
            response = session.get(url, params=params, headers=headers, timeout=60)
        except requests.RequestException:
            note_problem(source, "network")
            time.sleep(waits[attempt])
            continue
        note_rate(url, response)
        if response.status_code == 429 and "QUOTA_EXCEEDED" in (response.headers.get("X-ELS-Status", "") + response.text):
            problem_of[source], quota_reset[source] = "quota", response.headers.get("X-RateLimit-Reset", "")
            unavailable.add(source)
            print(f"    {source}: the Elsevier quota is used up (it resets {response.headers.get('X-RateLimit-Reset', 'at a time Elsevier did not give')});"
                  " skipped for the rest of this run", flush=True)
            return None, False
        if openalex_budget_spent(url, response):
            problem_of[source] = "quota"
            unavailable.add(source)
            print(f"    {source}: OpenAlex's daily budget is spent (X-RateLimit-Remaining-USD is 0); skipped for the rest of this run", flush=True)
            return None, False
        if response.status_code == 200:
            failed_in_a_row[source] = 0
            try:
                return (response.text if text else response.json()), True
            except ValueError:
                return None, True
        if response.status_code in (404, 400, 410, 414):
            failed_in_a_row[source] = 0
            return None, True
        note_problem(source, response.status_code)
        wait = response.headers.get("Retry-After", "")
        time.sleep(min(60, int(wait)) if wait.isdigit() else waits[attempt])   # the service says how long, when it does
    if patient:
        failed_in_a_row[source] = failed_in_a_row.get(source, 0) + 1
        if failed_in_a_row[source] < patient["drop_after"]:
            failed_papers.add(source)   # this paper stays unanswered (not cached, asked again next run)
            return None, False
    if source not in unavailable:
        unavailable.add(source)
        print(f"    {source} stopped answering; skipped for the rest of this run (run again later)", flush=True)
    return None, False


def elsevier_headers():
    headers = {"X-ELS-APIKey": ELSEVIER_API_KEY, "Accept": "application/json"}
    if ELSEVIER_INST_TOKEN:
        headers["X-ELS-Insttoken"] = ELSEVIER_INST_TOKEN
    return headers


def elsevier_access():
    """Which Elsevier services give abstracts to this run. Elsevier gives abstracts only to
    entitled users (the university network, or an institutional token), and a key may be
    allowed one service and not the other. Each is tested on a paper it has given an abstract
    for before. Returns (scopus, sciencedirect) as True or False."""
    results = []
    for url, test_doi in ((ELSEVIER_ABSTRACT_URL, "10.1007/s12291-026-01421-9"),
                          (ELSEVIER_ARTICLE_URL, "10.1016/s0140-6736(20)30547-x")):
        try:
            response = session.get(url + test_doi, params={"view": "META_ABS"}, headers=elsevier_headers(), timeout=60)
            results.append(response.status_code == 200 and '"dc:description"' in response.text)
            if response.status_code == 429:   # the key works, but its quota is used up (resets at X-RateLimit-Reset)
                reset = response.headers.get("X-RateLimit-Reset", "")
                elsevier_notes.append("quota used up" + (f", resets {datetime.datetime.fromtimestamp(int(reset)):%Y-%m-%d %H:%M}"
                                                         if reset.isdigit() else "") + f" ({url.split('/')[-3]})")
        except requests.RequestException:
            results.append(False)
    return tuple(results)


def scopus_search_access():
    """Can Scopus *search* give abstracts (view COMPLETE)? It has its own quota, apart from the
    abstract service by DOI, so it can work when the abstract service is out of quota."""
    if "search" not in elsevier_access_cache:
        try:
            response = session.get(SCOPUS_URL, params={"query": 'TITLE("semaglutide")', "count": 1, "view": "COMPLETE"},
                                   headers=elsevier_headers(), timeout=60)
            elsevier_access_cache["search"] = response.status_code == 200 and '"dc:description"' in response.text
        except requests.RequestException:
            elsevier_access_cache["search"] = False
    return elsevier_access_cache["search"]


def springer_abstract(record):
    """Springer's abstract is either plain text or a small structure of headings and paragraphs."""
    abstract = record.get("abstract")
    if isinstance(abstract, dict):
        paragraphs = abstract.get("p", [])
        return " ".join(paragraphs) if isinstance(paragraphs, list) else str(paragraphs)
    return abstract or ""


def load_known():
    """The abstracts already saved in any 1_search/*.csv: the same paper comes from several
    searches, and one file may have an abstract that another lacks."""
    if known:
        return
    known["doi"], known["title"] = {}, {}
    csv.field_size_limit(10**9)
    for path in glob.glob(os.path.join(PAPERS_DIR, "*.csv")):
        if os.path.basename(path) in ("search_record.csv", "outside_period.csv", os.path.basename(REJECTED_FILE)):
            continue
        with open(path, encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("abstract"):
                    remember(row, row["abstract"])


def remember(row, abstract):
    if row.get("doi"):
        known["doi"].setdefault(row["doi"], abstract)
    if title_key(row.get("title")):
        known["title"].setdefault(title_key(row["title"]), []).append((row.get("year"), abstract, row.get("doi", "")))


# Pages that show an abstract in their head (citation_abstract is what Google Scholar reads;
# Dublin Core and schema.org are the other common ways). Other descriptions are often a
# publisher's blurb or a cut-off first sentence, so they are only listed in REPORT_FILE.
STRONG_PAGE_FIELDS = ("citation_abstract", "dc.description", "dcterms.abstract", "eprints.abstract", "ld+json:abstract")
WEAK_PAGE_FIELDS = ("og:description", "description", "twitter:description", "ld+json:description")


class PageHead(html.parser.HTMLParser):
    """Collects the <meta> tags and the JSON-LD blocks of a page."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.fields, self.script = {}, None

    def handle_starttag(self, tag, attrs):
        attrs = {k: v for k, v in attrs if v is not None}
        if tag == "meta" and attrs.get("content"):
            name = (attrs.get("name") or attrs.get("property") or "").lower()
            self.fields.setdefault(name, attrs["content"])
        elif tag == "script" and "ld+json" in attrs.get("type", ""):
            self.script = ""

    def handle_data(self, data):
        if self.script is not None:
            self.script += data

    def handle_endtag(self, tag):
        if tag == "script" and self.script is not None:
            try:
                blocks = json.loads(self.script)
            except ValueError:
                blocks = []
            for block in blocks if isinstance(blocks, list) else [blocks]:
                if isinstance(block, dict):
                    for key in ("abstract", "description"):
                        if isinstance(block.get(key), str):
                            self.fields.setdefault("ld+json:" + key, block[key])
            self.script = None


NO_PAGE_HOSTS = ("webofscience.com", "webofknowledge.com", "clarivate.com")   # record pages behind a login: nothing to read
blocked_places = set()    # DOI prefixes and sites that refused this run: the refusal is respected


def page_abstract(row):
    """The abstract from the paper's own web page (the DOI link, then the record's other links).
    Returns (abstract, ok, weak): `weak` is a generic description kept only in the report.
    Only HTML is read, at most the first megabyte; a site that refuses (HTTP 401, 403, 429), or
    shows a bot check, is left alone for the rest of the run, never bypassed."""
    links = ([f"https://doi.org/{row['doi']}"] if row.get("doi") else []) + \
            [u for u in (row.get("url"), row.get("open_pdf_url")) if u and u.startswith("http")]
    weak, ok = "", True
    for link in dict.fromkeys(links):
        place = row["doi"].split("/")[0] if row.get("doi") and link.startswith("https://doi.org/") \
            else urllib.parse.urlparse(link).netloc
        if place in blocked_places or any(h in place for h in NO_PAGE_HOSTS):
            continue
        pace(place, 1.0)
        try:
            response = session.get(link, timeout=60, stream=True)
        except (requests.RequestException, ValueError, urllib3.exceptions.HTTPError):
            ok = False      # includes a redirect to an address that cannot be parsed (it stopped a run once)
            continue
        with response:
            if response.status_code in (401, 403, 429):
                blocked_places.add(place)
                continue
            if response.status_code != 200 or "html" not in response.headers.get("Content-Type", ""):
                continue
            body = b"".join(itertools.islice(response.iter_content(65536), 16)).decode(response.encoding or "utf-8", "replace")
        parser = PageHead()
        try:
            parser.feed(body)
        except Exception:
            pass
        for field in STRONG_PAGE_FIELDS:
            text = without_tags(parser.fields.get(field, ""))
            if text and title_key(text) != title_key(row.get("title")):
                return text, True, ""
        if re.search(r"captcha|just a moment|verify you are (a )?human", body[:20000], re.I):
            blocked_places.add(place)
            continue
        weak = weak or next((without_tags(parser.fields[f]) for f in WEAK_PAGE_FIELDS if parser.fields.get(f)), "")
    return "", ok, weak


lookup_errors = []


def safely(ask, label):
    """Wrap a one-paper lookup: an unexpected error (not a network one, which the lookups already handle)
    gives no answer for that paper, is not cached (so it is tried again next run), and is printed once per
    kind. Before this a single bad record stopped a whole run, and its finished lookups were not saved."""
    def run(row):
        try:
            return ask(row)
        except Exception as error:
            kind = f"{label}: {type(error).__name__}"
            if kind not in lookup_errors:
                lookup_errors.append(kind)
                print(f"    {label}: a lookup failed ({type(error).__name__}: {str(error)[:120]}); that paper is skipped", flush=True)
            return None
    return run


class Batches:
    """Asks a service about papers in groups. Two groups in a row without an answer drop the service
    for the rest of the run, with a message (its papers are then not marked 'not_found')."""

    def __init__(self, place, label, total, message=None):
        self.place, self.label, self.fails, self.dropped = place, label, 0, False
        self.total, self.answered = total, 0   # papers asked about, and papers in groups that got an answer
        self.progress = Progress(label, total)
        self.message = message or f"{label} stopped answering; skipped for the rest of this run (run again later)"

    def ask(self, count, request):
        """request() -> the answer, or None. Returns the answer; `dropped` says whether the service was just dropped."""
        self.progress.add(count)
        answer = request()
        if answer is not None:
            self.answered += count
        self.fails = 0 if answer is not None else self.fails + 1
        if self.fails >= 2:
            unavailable.add(self.place)
            self.dropped = True
            print("    " + self.message, flush=True)
        return answer


def groups_of(items, size):
    return [items[start:start + size] for start in range(0, len(items), size)]


class ElsevierAbstracts:
    """Elsevier's abstract services, asked one paper at a time under 9 requests a second:
    ScienceDirect for Elsevier's own papers (DOI 10.1016/) when the key may use it, Scopus for the rest.
    Answers are kept in the cache like the other places: a real answer ("elsevier|doi") and a fixed
    refusal ("elsevier_refused|doi": asked again only if the access changes, by deleting those lines of the
    cache). A failure is not kept, so the next run asks again."""

    def __init__(self, scopus, sciencedirect, skipped):
        self.scopus, self.sciencedirect, self.skipped = scopus, sciencedirect, skipped
        self.stats = collections.Counter()
        self.quota = []   # filled when Elsevier says the weekly quota is used up: then nothing more is asked

    def request(self, url, own, doi):
        """(abstract, status). status is True when Elsevier really answered (HTTP 200, with or without an
        abstract, or 404/400: it does not have the paper), 'refused' when it refuses this paper for this key
        (AUTHENTICATION_ERROR: a fixed refusal, asking again does not change it), 'quota' when the weekly quota
        is used up, and False when it could not answer (busy, connection, a 403 without AUTHENTICATION_ERROR
        such as a lost VPN)."""
        for attempt in range(3):
            try:
                response = session.get(url + doi, params={"view": "META_ABS"}, headers=elsevier_headers(), timeout=60)
            except requests.RequestException:
                note_problem("elsevier", "network")
                time.sleep(2 ** attempt)
                continue
            code = response.status_code
            if code == 200:
                try:
                    data = response.json()
                except ValueError:
                    return "", True
                answer = data.get("full-text-retrieval-response" if own else "abstracts-retrieval-response") or {}
                return (answer.get("coredata") or {}).get("dc:description") or "", True
            if code in (404, 400):
                return "", True
            if code == 429 and "QUOTA_EXCEEDED" in (response.headers.get("X-ELS-Status", "") + response.text):
                self.quota.append(response.headers.get("X-RateLimit-Reset", ""))
                return "", "quota"
            if code in (401, 403) and "AUTHENTICATION_ERROR" in response.text:
                return "", "refused"
            note_problem("elsevier", code)
            time.sleep(min(60, int(response.headers["Retry-After"])) if response.headers.get("Retry-After", "").isdigit()
                       else 3 * (attempt + 1))
        return "", False

    def ask(self, doi):
        """(doi, abstract) for one paper; the abstract is '' when there is none or Elsevier could not say."""
        own = doi.startswith("10.1016/") and self.sciencedirect
        if not own and not self.scopus:
            return doi, ""
        if self.quota:
            self.stats["not asked: weekly quota used up"] += 1
            return doi, ""
        with cache_lock:
            load_cache()
            if "elsevier_refused|" + doi in lookup_cache:
                self.stats["refused earlier (not asked)"] += 1
                return doi, ""

        def lookup():
            abstract, status = self.request(ELSEVIER_ARTICLE_URL if own else ELSEVIER_ABSTRACT_URL, own, doi)
            time.sleep(0.7)   # 6 at a time, each under 1.5 per second: below Elsevier's 9 per second
            if status == "quota":
                if len(self.quota) == 1:
                    print(f"    Elsevier: the weekly quota is used up (it resets {self.quota[0] or 'at a time Elsevier did not give'});"
                          " no more Elsevier requests in this run", flush=True)
                self.skipped.add("elsevier")
                return "", False
            if status == "refused":
                self.stats["refused now (kept)"] += 1
                with cache_lock:
                    lookup_cache["elsevier_refused|" + doi] = ""
                    with open(CACHE_FILE, "a", encoding="utf-8") as file:
                        file.write(json.dumps({"key": "elsevier_refused|" + doi, "abstract": ""}) + "\n")
                return "", False
            self.stats["answered now (kept)" if status is True else "failed (not kept, asked again next run)"] += 1
            return abstract, status is True

        with cache_lock:
            load_cache()
            answered_earlier = "elsevier|" + doi in lookup_cache
        if answered_earlier:
            self.stats["answered earlier (not asked)"] += 1
        return doi, cached("elsevier|" + doi, lookup)


# --- looking up one paper by its title -----------------------------------------------------------
# Each function takes the title as a search phrase and returns (list of (title, year, abstract, where, doi), ok).

def title_text(row):
    """The title as a plain search phrase."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", without_tags(row.get("title")))).strip()


def title_in_europe_pmc(phrase):
    data, ok = light_call("title_europe_pmc", EUROPE_PMC_URL + "search", params={
        "query": f'TITLE:"{phrase}"', "format": "json", "resultType": "core", "pageSize": 5})
    return [(r.get("title"), r.get("pubYear"), r.get("abstractText"), f"Europe PMC {r.get('source')}:{r.get('id')}",
             r.get("doi"))
            for r in (data or {}).get("resultList", {}).get("result", [])], ok


def title_in_crossref(phrase):
    params = {"query.bibliographic": phrase, "rows": 5, "select": "DOI,title,abstract,issued"}
    if CONTACT_EMAIL:
        params["mailto"] = CONTACT_EMAIL
    data, ok = light_call("title_crossref", CROSSREF_URL.rstrip("/"), params=params, interval=0.25)
    return [((item.get("title") or [""])[0], ((item.get("issued") or {}).get("date-parts") or [[None]])[0][0],
             item.get("abstract"), "Crossref " + item.get("DOI", ""), item.get("DOI"))
            for item in ((data or {}).get("message") or {}).get("items", [])], ok


def title_in_openalex(phrase):
    params = {"filter": "title.search:" + phrase, "per_page": 5,
              "select": "id,doi,display_name,publication_year,abstract_inverted_index"}
    if OPENALEX_API_KEY:
        params["api_key"] = OPENALEX_API_KEY
    if CONTACT_EMAIL:
        params["mailto"] = CONTACT_EMAIL
    data, ok = light_call("title_openalex", OPENALEX_URL, params=params, interval=0.25)
    return [(w.get("display_name"), w.get("publication_year"), abstract_from_openalex(w.get("abstract_inverted_index")),
             "OpenAlex " + (w.get("id") or "").split("/")[-1], w.get("doi")) for w in (data or {}).get("results", [])], ok


def title_in_semantic_scholar(phrase):
    data, ok = light_call("title_semantic_scholar", SEMANTIC_SCHOLAR_URL + "search/match",
                          params={"query": phrase, "fields": "title,abstract,year"},
                          headers=semantic_scholar_headers(), interval=2.0)
    return [(p.get("title"), p.get("year"), p.get("abstract"), "Semantic Scholar " + str(p.get("paperId")), "")
            for p in (data or {}).get("data", [])], ok


def title_in_scopus(phrase):
    data, ok = light_call("title_scopus", SCOPUS_URL, headers=elsevier_headers(), interval=0.2,
                          params={"query": f'TITLE("{phrase}")', "view": "COMPLETE", "count": 5})
    return [(e.get("dc:title"), (e.get("prism:coverDate") or "")[:4], e.get("dc:description"),
             "Scopus " + str(e.get("prism:doi") or e.get("eid")), e.get("prism:doi"))
            for e in ((data or {}).get("search-results") or {}).get("entry", []) if "error" not in e], ok


# The title places, in the order they are asked.
TITLE_SEARCHES = {
    "title_europe_pmc": ("Europe PMC by title", title_in_europe_pmc),
    "title_crossref": ("Crossref by title", title_in_crossref),
    "title_openalex": ("OpenAlex by title", title_in_openalex),
    "title_semantic_scholar": ("Semantic Scholar by title", title_in_semantic_scholar),
    "title_scopus": ("Scopus by title", title_in_scopus),
}


class AbstractSearch:
    """The places that are asked for the missing abstracts of one search, one method per place.
    See fill_missing_abstracts for the list of places and their order."""

    def __init__(self, missing, sources):
        self.missing, self.sources = missing, sources
        self.skipped = set()            # places not asked (no key, no access, quota used up)
        self.lock = threading.Lock()    # the places that ask by DOI run at the same time
        self.results = []               # what each place did, for the summary at the end of the run

    def report(self, label, keys, total, unanswered, refused=0, reset=""):
        """Record what a place did with the papers it was asked about. keys are the names the place goes
        by in unavailable and problem_of; a place is 'stopped' when it was dropped, 'partial' when only
        some groups or papers got no answer."""
        if not total:
            return
        status = "complete" if not unanswered else (
            "stopped" if any(k in unavailable or k in self.skipped for k in keys) else "partial")
        kind = "" if status == "complete" else next((problem_of[k] for k in keys if k in problem_of), "other")
        self.results.append({"label": label, "total": total, "unanswered": unanswered, "refused": refused,
                             "status": status, "kind": kind, "key": keys[0], "reset": reset})

    def not_asked(self, label, key, total, kind):
        """Record that a place was not asked at all (no key, no access)."""
        if total:
            self.results.append({"label": label, "total": total, "unanswered": total, "refused": 0,
                                 "status": "skipped", "kind": kind, "key": key, "reset": ""})

    # --- shared by all the places ---

    def found(self, row, abstract, source, via=""):
        """Keep the abstract if it is one and the paper has none yet. Returns True when it was kept.
        `via` says how a lookup by title or by web page matched, for the report to audit."""
        with self.lock:
            abstract = re.sub(r"^\s*abstract[:.\s]*", "", without_tags(abstract or ""), flags=re.I).strip()
            if abstract and not row.get("abstract") and not not_an_abstract(abstract, row.get("title")):
                row["abstract"], row["abstract_source"] = abstract, source
                load_known()
                remember(row, abstract)
                if via:
                    report_rows.append([datetime.date.today().isoformat(), row.get("title", ""), row.get("doi", ""),
                                        source, via, ""])
                return True
            return False

    def left(self, condition=lambda r: True):
        """The papers that still have no abstract (and meet the condition)."""
        return [r for r in self.missing if not r.get("abstract") and condition(r)]

    def one_by_one(self, label, source, papers, ask, workers=4, keys=None, cache_name=None):
        """Ask for each paper, a few at a time. ask(row) -> (abstract, via) or None.
        keys and cache_name say how the place goes by in the summary and in the cache keys (default: source)."""
        count, progress = 0, Progress(label, len(papers))
        failed_before = failed_lookups[cache_name or source]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for row, answer in zip(papers, pool.map(safely(ask, label), papers)):
                progress.add()
                count += bool(answer) and self.found(row, answer[0], source, answer[1])
        print(f"    {count} found in {label}")
        self.report(label, keys or (source,), len(papers), failed_lookups[cache_name or source] - failed_before)

    # --- the other search files ---

    def local(self):
        if "local" not in self.sources:
            return
        load_known()
        count = 0
        for row in self.left():
            abstract = known["doi"].get(row.get("doi", ""))
            via = ""
            if not abstract:
                same = {other for year, other, doi in known["title"].get(title_key(row.get("title")), [])
                        if same_paper(row, row.get("title"), year, doi)}
                if len(same) == 1:   # several different abstracts under one title: can't tell which
                    abstract, via = same.pop(), "same title and year in another search file"
            count += self.found(row, abstract, "local", via)
        print(f"    {count} found in the other search files")

    # --- by DOI or PubMed id: these places run at the same time (see by_doi_places) ---

    def openalex(self):
        if "openalex" not in self.sources:   # 50 papers per request
            return
        by_id = {r["openalex_id"]: r for r in self.left() if r.get("openalex_id")}
        by_doi = {r["doi"]: r for r in self.left() if r.get("doi") and not r.get("openalex_id") and not re.search(r"[,|]", r["doi"])}
        count, batches = 0, Batches("openalex", "OpenAlex", len(by_id) + len(by_doi))
        for field, index in (("openalex", by_id), ("doi", by_doi)):
            if "openalex" in unavailable:
                break
            for group in groups_of(list(index), 50):
                params = {"filter": f"{field}:" + "|".join(group), "per_page": 50, "select": "id,doi,abstract_inverted_index"}
                if OPENALEX_API_KEY:
                    params["api_key"] = OPENALEX_API_KEY
                if CONTACT_EMAIL:
                    params["mailto"] = CONTACT_EMAIL
                data = batches.ask(len(group), lambda: call_api(OPENALEX_URL, params=params, tries=4))
                if batches.dropped:
                    break
                for work in (data or {}).get("results", []):
                    row = index.get((work.get("id") or "").split("/")[-1]) if field == "openalex" \
                        else index.get(clean_doi(work.get("doi")))
                    count += bool(row) and self.found(row, abstract_from_openalex(work.get("abstract_inverted_index")), "openalex")
        print(f"    {count} found in OpenAlex")
        self.report("OpenAlex", ("openalex",), batches.total, batches.total - batches.answered)

    def europe_pmc(self):
        if "europe_pmc" not in self.sources:   # 50 papers per request
            return
        by_doi = {r["doi"]: r for r in self.left() if r.get("doi")}
        by_pmid = {r["pmid"]: r for r in self.left() if r.get("pmid") and not r.get("doi")}
        ids = [f'DOI:"{d}"' for d in by_doi] + [f"EXT_ID:{p} AND SRC:MED" for p in by_pmid]
        count, batches = 0, Batches("europe_pmc", "Europe PMC", len(ids))
        for group in groups_of(ids, 50):
            data = batches.ask(len(group), lambda: call_api(EUROPE_PMC_URL + "searchPOST", tries=4, data={
                "query": " OR ".join(f"({i})" for i in group), "format": "json", "resultType": "core", "pageSize": 100}))
            if batches.dropped:
                break
            for record in (data or {}).get("resultList", {}).get("result", []):
                row = by_doi.get(clean_doi(record.get("doi"))) or by_pmid.get(record.get("pmid") or "")
                count += bool(row) and self.found(row, record.get("abstractText"), "europe_pmc")
        print(f"    {count} found in Europe PMC")
        self.report("Europe PMC", ("europe_pmc",), batches.total, batches.total - batches.answered)

    def semantic_scholar(self):
        if "semantic_scholar" not in self.sources:   # 500 papers per request
            return
        still = self.left(lambda r: r.get("doi") or r.get("pmid"))
        count, batches = 0, Batches("semantic_scholar", "Semantic Scholar", len(still))
        for group in groups_of(still, 500):
            ids = [f"DOI:{r['doi']}" if r.get("doi") else f"PMID:{r['pmid']}" for r in group]
            data = batches.ask(len(group), lambda: call_api(SEMANTIC_SCHOLAR_URL + "batch", params={"fields": "abstract"},
                                                            tries=4, headers=semantic_scholar_headers(), json={"ids": ids}))
            if batches.dropped:
                break
            for row, paper in zip(group, data or []):
                count += bool(paper) and self.found(row, paper.get("abstract"), "semantic_scholar")
            time.sleep(1)
        print(f"    {count} found in Semantic Scholar")
        self.report("Semantic Scholar", ("semantic_scholar",), batches.total, batches.total - batches.answered)

    def crossref(self):
        if "crossref" not in self.sources:   # one paper per request
            return

        def ask(row):
            def lookup():
                data, ok = light_call("crossref", CROSSREF_URL + urllib.parse.quote(row["doi"], safe="/"),
                                      params={"mailto": CONTACT_EMAIL} if CONTACT_EMAIL else None, interval=0.25)
                return ((data or {}).get("message") or {}).get("abstract") or "", ok
            return cached("crossref|" + row["doi"], lookup), ""
        self.one_by_one("Crossref", "crossref", self.left(lambda r: r.get("doi")), ask)

    def datacite(self):
        if "datacite" not in self.sources:   # one paper per request
            return

        def ask(row):
            def lookup():
                data, ok = light_call("datacite", "https://api.datacite.org/dois/" + urllib.parse.quote(row["doi"], safe="/"))
                descriptions = (((data or {}).get("data") or {}).get("attributes") or {}).get("descriptions") or []
                return " ".join(d.get("description") or "" for d in descriptions if d.get("descriptionType") == "Abstract"), ok
            return cached("datacite|" + row["doi"], lookup), ""
        self.one_by_one("DataCite", "datacite", self.left(lambda r: r.get("doi")), ask)

    def preprint_servers(self):
        if "preprint_servers" not in self.sources:
            return

        def ask(row):
            doi = row["doi"]

            def lookup():
                if doi.startswith("10.1101/"):
                    for server in ("medrxiv", "biorxiv"):
                        data, ok = light_call("biorxiv", f"https://api.biorxiv.org/details/{server}/{doi}", interval=0.3)
                        if not ok:
                            return "", False
                        for entry in (data or {}).get("collection") or []:
                            if entry.get("abstract"):
                                return entry["abstract"], True
                    return "", True
                text, ok = light_call("arxiv", "http://export.arxiv.org/api/query",
                                      params={"id_list": doi.split("arxiv.", 1)[1]}, text=True, interval=3)
                match = re.search(r"<summary>(.*?)</summary>", text or "", re.S)
                return (match.group(1) if match else ""), ok
            return cached("preprint|" + doi, lookup), ""
        self.one_by_one("preprint servers", "preprint_server",
                        self.left(lambda r: r.get("doi", "").startswith(("10.1101/", "10.48550/arxiv."))), ask, workers=2,
                        keys=("biorxiv", "arxiv"), cache_name="preprint")

    def elsevier(self):
        if "elsevier" not in self.sources:   # one paper per request
            return
        still = self.left(lambda r: r.get("doi"))
        if not ELSEVIER_API_KEY:
            print("    Elsevier skipped: ELSEVIER_API_KEY is not set")
            self.skipped.add("elsevier")
            self.not_asked("Elsevier", "elsevier", len(still), "no_key")
        elif still and not any(elsevier_access_cache.setdefault("access", elsevier_access())):
            print("    Elsevier skipped: no access to abstracts. Your key needs an institutional token"
                  " (ELSEVIER_INST_TOKEN, from the university library) or the university network")
            self.skipped.add("elsevier")
            self.not_asked("Elsevier", "elsevier", len(still), "no_access")
        elif still:
            scopus, sciencedirect = elsevier_access_cache["access"]
            elsevier = ElsevierAbstracts(scopus, sciencedirect, self.skipped)
            to_ask = sorted({r["doi"] for r in still if ("elsevier", r["doi"]) not in looked_up})
            progress = Progress("Elsevier", len(to_ask))
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
                for doi, abstract in pool.map(elsevier.ask, to_ask):
                    looked_up[("elsevier", doi)] = abstract
                    progress.add()
            count = sum(self.found(r, looked_up.get(("elsevier", r["doi"]), ""), "elsevier") for r in still)
            print(f"    {count} found in Elsevier")
            for what, number in sorted(elsevier.stats.items()):
                print(f"    Elsevier, {what}: {number:,}")
            refused = elsevier.stats["refused earlier (not asked)"] + elsevier.stats["refused now (kept)"]
            answered = elsevier.stats["answered now (kept)"] + elsevier.stats["answered earlier (not asked)"]
            unanswered = len(to_ask) - answered - refused
            if elsevier.quota:
                problem_of["elsevier"], quota_reset["elsevier"] = "quota", elsevier.quota[0]
            self.report("Elsevier", ("elsevier",), len(to_ask), unanswered, refused, quota_reset.get("elsevier", ""))

    def springer(self):
        if "springer" not in self.sources:   # 20 papers per request
            return
        still = self.left(lambda r: r.get("doi", "").startswith(SPRINGER_PREFIXES))
        if not SPRINGER_API_KEY:
            print("    Springer skipped: SPRINGER_API_KEY is not set")
            self.skipped.add("springer")
            self.not_asked("Springer", "springer", len(still), "no_key")
            return
        to_ask = sorted({r["doi"] for r in still if ("springer", r["doi"]) not in looked_up})
        batches = Batches("springer", "Springer", len(to_ask), message="Springer did not answer (is the key valid for the "
                          "Meta API?); skipped for the rest of this run (run again later)")
        for group in groups_of(to_ask, 20):
            data = batches.ask(len(group), lambda: call_api(SPRINGER_URL, tries=4, params={
                "q": " OR ".join(f"doi:{d}" for d in group), "p": 20, "api_key": SPRINGER_API_KEY}))
            if batches.dropped:
                break
            # No answer (an error such as 401, or the limit) is not the same as "not in Springer":
            # these DOIs are not marked as asked, and two failures in a row drop Springer for this run.
            if data is None:
                time.sleep(1)
                continue
            for doi in group:
                looked_up[("springer", doi)] = ""
            for record in data.get("records", []):
                looked_up[("springer", clean_doi(record.get("doi")))] = springer_abstract(record)
            time.sleep(1)
        count = sum(self.found(r, looked_up.get(("springer", r["doi"]), ""), "springer") for r in still)
        print(f"    {count} found in Springer")
        self.report("Springer", ("springer",), batches.total, batches.total - batches.answered)

    def by_doi_places(self):
        """The places that ask by DOI do not depend on each other, so they run at the same time, each at its
        own pace (pace() keeps every place under its limit, and a place that stops answering drops out alone).
        Each one reads the list of papers still without an abstract when it starts; the few abstracts found
        meanwhile by another place are not asked twice because found() keeps the first."""
        places = [self.openalex, self.europe_pmc, self.semantic_scholar, self.crossref, self.datacite,
                  self.preprint_servers, self.elsevier, self.springer]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(places)) as pool:
            for future in [pool.submit(place) for place in places]:
                future.result()

    # --- by title, for every paper still without an abstract ---

    def by_title(self, source, row, search):
        """search(phrase) -> (list of (title, year, abstract, where, doi), ok). The abstract is
        taken only if the records that are the same paper agree on one."""
        def lookup():
            candidates, ok = search(title_text(row))
            matches = {abstract: where for title, year, abstract, where, doi in candidates
                       if same_paper(row, title, year, doi) and abstract}
            if len(matches) == 1:   # none, or several different abstracts under one title: no answer
                abstract, where = next(iter(matches.items()))
                return json.dumps([abstract, where]), True
            return "", ok
        answer = cached(f"{source}|{title_key(row.get('title'))}|{row.get('year')}", lookup)
        return tuple(json.loads(answer)) if answer else None

    def titles(self):
        for source, (label, search) in TITLE_SEARCHES.items():
            if source not in self.sources:
                continue
            if source == "title_scopus" and not (ELSEVIER_API_KEY and scopus_search_access()):
                print("    title_scopus skipped: no Elsevier key or access")
                self.skipped.add(source)
                self.not_asked(label, source, len(self.left(lambda r: title_text(r))),
                               "no_key" if not ELSEVIER_API_KEY else "no_access")
                continue
            papers = self.left(lambda r: title_text(r))
            count, progress = 0, Progress(label, len(papers))
            failed_before = failed_lookups[source]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for row, answer in zip(papers, pool.map(safely(lambda r: self.by_title(source, r, search), label), papers)):
                    progress.add()
                    count += bool(answer) and self.found(row, answer[0], source, answer[1])
            print(f"    {count} found: {label}")
            self.report(label, (source,), len(papers), failed_lookups[source] - failed_before,
                        reset=quota_reset.get(source, ""))

    # --- the paper's own web page ---

    def web_pages(self):
        if "web_page" not in self.sources:
            return

        def ask(row):
            def lookup():
                abstract, ok, weak = page_abstract(row)
                return json.dumps([abstract, weak]), ok
            link = row.get("doi") or row.get("url") or ""
            abstract, weak = json.loads(cached("web_page|" + link, lookup)) if link else ("", "")
            if weak and not abstract:
                report_rows.append([datetime.date.today().isoformat(), row.get("title", ""), row.get("doi", ""),
                                    "web_page_description_not_used", "", weak[:2000]])
            return (abstract, "head of the paper's web page") if abstract else None
        self.one_by_one("web pages", "web_page", self.left(lambda r: r.get("doi") or r.get("url")), ask, workers=8)

    def run(self):
        """Every place, in order. Each is asked only about the papers the earlier ones left without."""
        self.local()
        self.by_doi_places()
        self.titles()
        self.web_pages()


def fill_missing_abstracts(rows, retry=False, sources=None, name=""):
    """Look for the abstracts that are still missing, in these places, in order. Each place is
    asked only about the papers the earlier ones left without:

      local                 the same paper in another 1_search file that has the abstract
      openalex              OpenAlex again, by OpenAlex id or DOI (it adds abstracts over time)
      europe_pmc            Europe PMC, by DOI or PubMed id
      semantic_scholar      Semantic Scholar, by DOI or PubMed id
      crossref              Crossref, by DOI
      datacite              DataCite, by DOI: Zenodo, OSF, figshare and other repositories
      preprint_servers      bioRxiv and medRxiv (DOI 10.1101/) and arXiv (DOI 10.48550/arxiv.)
      elsevier              Elsevier: Scopus (papers of any publisher it indexes) and, when the
                            key may use it, ScienceDirect for Elsevier's own papers (DOI 10.1016/);
                            needs ELSEVIER_API_KEY and the university network (VPN) or
                            ELSEVIER_INST_TOKEN
      springer              Springer Nature, for its papers (DOI 10.1007/, 10.1186/, 10.1038/);
                            needs SPRINGER_API_KEY
      title_europe_pmc      by title, for every paper still without one (including the papers with
      title_crossref        no DOI at all, which the places above can't look up): a record counts
      title_openalex        only if its title is the same, letter for letter, and its year is
      title_semantic_scholar within one of ours. Each is written to abstract_lookup_report.csv
      title_scopus          (the last one needs the same Elsevier access)
      web_page              the paper's own web page (DOI link): the abstract in its head
                            (citation_abstract, Dublin Core, schema.org). Sites that refuse are
                            left alone, never bypassed

    sources limits the places (default: all). The column abstract_source says where each
    abstract was found, or 'not_found' (only after a run of all the places, none of them
    skipped or stopped). Papers marked 'not_found' are tried again only with retry=True."""
    sources = sources or ABSTRACT_SOURCES
    for row in rows:
        if row.get("abstract") and row.get("abstract_source") == "not_found":
            row["abstract_source"] = ""
    missing = [r for r in rows if not r.get("abstract") and (r.get("doi") or r.get("pmid") or r.get("title"))
               and (retry or r.get("abstract_source") != "not_found")]
    entry = {"search": name, "places": [], "rows": len(rows), "without": 0}
    run_report.append(entry)
    if not missing:
        entry["without"] = sum(1 for r in rows if not r.get("abstract"))
        return
    print(f"  looking for {len(missing)} missing abstracts "
          f"({sum(1 for r in missing if not r.get('doi') and not r.get('pmid'))} of them without DOI or PubMed id)...")

    search = AbstractSearch(missing, sources)
    search.run()
    entry["places"], entry["sources"] = search.results, sources
    entry["without"] = sum(1 for r in rows if not r.get("abstract"))

    if set(ABSTRACT_SOURCES) <= set(sources) and not search.skipped and not unavailable and not failed_papers and not lookup_errors:
        for row in missing:
            if not row.get("abstract"):
                row["abstract_source"] = "not_found"
    elif search.left():
        print("  Papers still without an abstract are not marked 'not_found': this run did not use every place"
              f" ({', '.join(sorted(search.skipped | unavailable | failed_papers)) or 'a subset was chosen'}).")
    if rate_seen:
        print("  Quota left, as the servers last reported it (X-RateLimit-Remaining): "
              + ", ".join(f"{host} {left_over}" for host, left_over in sorted(rate_seen.items())))


def save_lookup_report():
    """Abstracts found by title or on web pages are listed for checking, apart from the data."""
    if not report_rows:
        return
    os.makedirs(os.path.dirname(REPORT_FILE), exist_ok=True)
    is_new = not os.path.exists(REPORT_FILE)
    with open(REPORT_FILE, "a", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["date", "title", "doi", "source", "matched_record", "abstract_text"])   # abstract_text: a page description not used
        writer.writerows(report_rows)
    report_rows.clear()


# ---------------------------------------------------------------------------
# Filling in missing reference lists
# ---------------------------------------------------------------------------

reference_lookup = {}      # DOI -> (source, OpenAlex ids of the works it cites), kept for the whole run
doi_openalex_ids = {}      # DOI of a cited work -> its OpenAlex id ('' when OpenAlex doesn't have it)


def crossref_reference_dois(doi):
    """The DOIs of a paper's references, from Crossref (many publishers deposit them openly)."""
    try:
        response = session.get(CROSSREF_URL + doi, timeout=30)
        if response.status_code != 200:
            return []
        return [r["DOI"].lower() for r in response.json()["message"].get("reference") or [] if r.get("DOI")]
    except (requests.RequestException, ValueError, KeyError):
        return []


def semantic_scholar_reference_dois(dois):
    """{DOI: DOIs of its references} from Semantic Scholar, 100 papers per request."""
    found, failed = {}, 0
    progress = Progress("Semantic Scholar", len(dois))
    for start in range(0, len(dois), 100):
        group = dois[start:start + 100]
        for attempt in range(4):
            try:
                response = session.post(SEMANTIC_SCHOLAR_URL + "batch",
                                        params={"fields": "externalIds,references.externalIds"},
                                        json={"ids": [f"DOI:{d}" for d in group]},
                                        headers=semantic_scholar_headers(), timeout=120)
            except requests.RequestException as error:
                print(f"    Semantic Scholar: connection problem ({type(error).__name__}), waiting 5 s"
                      f" (try {attempt + 1} of 4)...", flush=True)
                time.sleep(5)
                continue
            if response.status_code == 429:
                print(f"    Semantic Scholar busy, waiting {10 * (attempt + 1)} s (try {attempt + 1} of 4)...", flush=True)
                time.sleep(10 * (attempt + 1))
                continue
            if response.status_code == 200:
                for doi, paper in zip(group, response.json()):
                    refs = [((r or {}).get("externalIds") or {}).get("DOI") for r in (paper or {}).get("references") or []]
                    found[doi] = [d.lower() for d in refs if d]
            break
        else:
            failed += len(group)
        progress.add(len(group))
        time.sleep(1.1)           # about one request a second without a key
    if failed:
        print(f"    Semantic Scholar refused {failed} lookups (busy); run --references again later for them")
    return found


def scopus_reference_dois(doi):
    """The DOIs of a paper's references, from Scopus (needs the university network or a token).
    Scopus gives the references 40 at a time; most come with a DOI (ce:doi)."""
    found, seen, start = [], set(), 1
    for _ in range(25):                                   # up to 1,000 references
        try:
            response = session.get(ELSEVIER_ABSTRACT_URL + doi, headers=elsevier_headers(), timeout=60,
                                   params={"view": "REF", "startref": start, "refcount": 40})
        except requests.RequestException:
            break
        time.sleep(0.5)
        if response.status_code != 200:
            break
        block = ((response.json().get("abstracts-retrieval-response") or {}).get("references") or {}).get("reference") or []
        if isinstance(block, dict):
            block = [block]
        ids = {r.get("scopus-id") or r.get("@id") for r in block}
        if not block or ids <= seen:                      # nothing new: the page was ignored or ended
            break
        seen |= ids
        for r in block:
            dois = r.get("ce:doi")                         # one DOI, or a list when a reference has several
            found += [d.lower() for d in ([dois] if isinstance(dois, str) else dois or []) if isinstance(d, str)]
        if len(block) < 40:
            break
        start += 40
    return found


def openalex_ids_of_dois(dois):
    """Fill doi_openalex_ids for DOIs of cited works, 50 per request."""
    # A malformed DOI (with spaces, commas or '|') makes OpenAlex refuse the whole request of 50.
    todo = [d for d in dict.fromkeys(dois) if d not in doi_openalex_ids
            and re.fullmatch(r"10\.\d{4,9}/[^\s,|]+", d)]
    if not todo:
        return
    progress = Progress("OpenAlex ids of the cited works", len(todo), unit="cited works")
    for number, start in enumerate(range(0, len(todo), 50), 1):
        group = todo[start:start + 50]
        progress.add(len(group))
        params = openalex_params(filter="doi:" + "|".join(group), **{"per-page": 50})
        params["select"] = "id,doi"
        data = call_api(OPENALEX_URL, params, quiet=True)
        if data is None:
            continue
        got = {(w.get("doi") or "").replace("https://doi.org/", "").lower(): w["id"].split("/")[-1]
               for w in data.get("results", [])}
        for d in group:
            doi_openalex_ids[d] = got.get(d, "")


REFERENCE_SOURCES = ["crossref", "semantic_scholar", "elsevier"]


def fill_missing_references(rows, retry=False, sources=None):
    """Many recent articles reach us without their reference list (OpenAlex doesn't have it yet).
    The list is looked for by DOI in Crossref, then Semantic Scholar, and translated to OpenAlex
    ids (referenced_works), with reference_source saying where it came from. Records with no DOI
    can't be looked up. 'not_found' marks a record that was tried; it is tried again only with
    --fill-references. Scopus (elsevier) is the source that covers recent articles best; it needs
    ELSEVIER_API_KEY and the university network, and is skipped otherwise."""
    sources = sources or REFERENCE_SOURCES
    missing = [r for r in rows if r.get("doi") and not r.get("referenced_works")
               and (retry or r.get("reference_source") != "not_found")]
    todo = list(dict.fromkeys(r["doi"] for r in missing if r["doi"] not in reference_lookup))
    if todo:
        print(f"  looking for {len(todo)} missing reference lists...", flush=True)
        dois_of = {d: ("", []) for d in todo}
        if "crossref" in sources:
            progress = Progress("Crossref", len(todo))
            with concurrent.futures.ThreadPoolExecutor(6) as pool:
                for doi, refs in zip(todo, pool.map(crossref_reference_dois, todo)):
                    if refs:
                        dois_of[doi] = ("crossref", refs)
                    progress.add()
            print(f"    {sum(v[0] == 'crossref' for v in dois_of.values())} found in Crossref")
        if "semantic_scholar" in sources:
            again = [d for d in todo if not dois_of[d][1]]
            for doi, refs in semantic_scholar_reference_dois(again).items():
                if refs:
                    dois_of[doi] = ("semantic_scholar", refs)
            print(f"    {sum(v[0] == 'semantic_scholar' for v in dois_of.values())} found in Semantic Scholar")
        if "elsevier" in sources:
            if not ELSEVIER_API_KEY:
                print("    Elsevier skipped: ELSEVIER_API_KEY is not set")
            elif not elsevier_access_cache.setdefault("access", elsevier_access())[0]:
                print("    Elsevier skipped: no access to Scopus. Connect to the university network (VPN)")
            else:
                again = [d for d in todo if not dois_of[d][1]]
                progress = Progress("Elsevier (Scopus)", len(again))
                with concurrent.futures.ThreadPoolExecutor(4) as pool:
                    for doi, refs in zip(again, pool.map(scopus_reference_dois, again)):
                        if refs:
                            dois_of[doi] = ("elsevier", refs)
                        progress.add()
                print(f"    {sum(v[0] == 'elsevier' for v in dois_of.values())} found in Elsevier (Scopus)")
        openalex_ids_of_dois([d for _, refs in dois_of.values() for d in refs])
        for doi, (source, refs) in dois_of.items():
            ids = [doi_openalex_ids.get(d, "") for d in refs]
            ids = list(dict.fromkeys(i for i in ids if i))
            reference_lookup[doi] = (source, ids) if ids else ("not_found", [])
    filled = 0
    for row in missing:
        source, ids = reference_lookup.get(row["doi"], ("not_found", []))
        if ids:
            row["referenced_works"], row["reference_source"] = "; ".join(ids), source
            filled += 1
        else:
            row["reference_source"] = "not_found"
    if missing:
        print(f"    reference lists found for {filled} of {len(missing)} records without one")


def apply_search_limits(rows, name, search):
    """Semantic Scholar can't filter by language, and its 'review' label is unreliable.
    Papers found only there are checked here, after OpenAlex has filled in their language
    and type: a paper in a language the search excludes is dropped, and so is a paper
    that isn't a review when the search asks for reviews only."""
    languages = set(search.get("languages", []))
    to_short = {long: short for short, long in LANGUAGE_CODES.items()}
    kept, dropped = [], 0
    for row in rows:
        sources = [s for s in str(row.get("found_by", "")).split("; ") if s.startswith(f"{name}/")]
        if sources == [f"{name}/semantic_scholar"]:
            language = (row.get("language") or "").lower()
            language = to_short.get(language, language)
            if (languages and language and language not in languages) or \
               (search.get("reviews_only") and "review" not in (row.get("publication_type") or "").lower()):
                dropped += 1
                continue
        kept.append(row)
    if dropped:
        print(f"  {dropped} papers found only by Semantic Scholar dropped (language or not a review)")
    return kept


def within_period(rows, name, search):
    """The final check of the period. The databases don't all apply the dates the same way
    (Scopus only by year, and some records come back outside even that), so every record is
    checked here by its first publication date: the earliest date any database gives for it,
    online or in print. A record with no date is checked by its year; one with neither stays.
    Records outside the period go to 1_search/outside_period.csv, with the search and the reason."""
    start, end = period(search)
    # Records left out by earlier runs are checked again with this run's, so a run that
    # doesn't find them again (one database only, say) doesn't erase them from the list.
    other_searches = []   # rows of the other searches stay as they are
    if os.path.exists(OUTSIDE_FILE):
        present = {paper_key(row) for row in rows}
        with open(OUTSIDE_FILE, encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["search"] != name:
                    other_searches.append(row)
                elif paper_key(row) not in present:
                    rows = rows + [row]
    kept, outside, undated = [], [], 0
    for row in rows:
        date = str(row.get("publication_date") or "")[:10] or iso_date(row.get("year") or "")
        if not date:
            undated += 1
            kept.append(row)
        elif date > end.isoformat():
            outside.append({**row, "reason": f"first published {date}, after {end}"})
        elif start and date < start.isoformat():
            outside.append({**row, "reason": f"first published {date}, before {start}"})
        else:
            kept.append(row)
    with open(OUTSIDE_FILE, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["search", "reason"] + COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(other_searches)
        writer.writerows({"search": name, **row} for row in outside)
    print(f"  period check ({start or 'no start'} to {end}): {len(outside)} records outside left out"
          + (f" (see {OUTSIDE_FILE})" if outside else "")
          + (f"; {undated} without any date kept" if undated else ""))
    return kept


# ---------------------------------------------------------------------------
# Merging and saving
# ---------------------------------------------------------------------------

def add(papers, paper, source):
    """Add a paper. If it is already there, fill its empty fields and note the new source."""
    key = paper_key(paper)
    if key not in papers:
        papers[key] = paper
        paper["found_by"] = merge_sources(paper.get("found_by", ""), source)
        return
    existing = papers[key]
    existing["publication_date"] = earliest(existing.get("publication_date"), paper.get("publication_date"))
    for field, value in paper.items():
        if value and not existing.get(field):
            existing[field] = value
    existing["found_by"] = merge_sources(existing.get("found_by", ""), paper.get("found_by", ""), source)


STATE_FILE = os.path.join(PAPERS_DIR, "cache", "file_state.json")   # what the script last wrote, per search file
accept_file_changes = []   # filled by --accept-file-changes
file_problems = []         # searches skipped because their file changed outside the script


class FileChanged(Exception):
    """A search file is not what this script last wrote, or a file just written reads back wrong."""


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_rows(path):
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8-sig", newline="") as file:
        return sum(1 for _ in csv.DictReader(file))


def read_file_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return {}


def check_file_state(name, path):
    """Before a search file is read: it must be the file this script last wrote. A file cut short or
    changed by another program (a synced folder can do that) would otherwise be read as if complete and
    then saved over the good rows. No record yet (first run) = nothing to compare. A person who edited
    the file by hand can continue with --accept-file-changes."""
    saved = read_file_state().get(name)
    if not saved or not os.path.exists(path) or file_sha256(path) == saved["sha256"]:
        return
    rows = count_rows(path)
    message = (f"{path} is not the file this script last wrote: it had {saved['rows']} rows then and has {rows} now "
               f"(last written {saved['written']}). Something changed it outside this script (a cut or partial sync, "
               "or an edit by hand).")
    if accept_file_changes:
        print(f"  WARNING: {message} Continuing because of --accept-file-changes.")
        return
    raise FileChanged(message + " Nothing was read or written for this search. Check the file against a backup; "
                      "if the change is intended, run again with --accept-file-changes.")


def record_file_state(name, path, rows):
    state = read_file_state()
    state[name] = {"rows": rows, "sha256": file_sha256(path), "written": datetime.datetime.now().isoformat(timespec="seconds")}
    os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)
    with open(STATE_FILE + ".new", "w", encoding="utf-8") as file:
        json.dump(state, file, indent=1)
    os.replace(STATE_FILE + ".new", STATE_FILE)


def save(name, search, papers, retry_abstracts=False, abstract_sources=None, complete=True,
         steps=("abstracts", "references"), reference_sources=None):
    """Merge this run with what was saved before, complete the records with OpenAlex, apply
    the search's limits and period, look for missing abstracts, then write 1_search/<name>.csv."""
    path = os.path.join(PAPERS_DIR, f"{name}.csv")
    check_file_state(name, path)
    if os.path.exists(path):
        csv.field_size_limit(10**9)
        with open(path, encoding="utf-8-sig", newline="") as file:
            for old in csv.DictReader(file):
                add(papers, old, "")
    if complete:
        complete_with_openalex(papers, name)
    rows = apply_search_limits(list(papers.values()), name, search)
    rows = within_period(rows, name, search)
    remove_non_abstracts(rows, name)
    if "abstracts" in steps:
        fill_missing_abstracts(rows, retry=retry_abstracts, sources=abstract_sources, name=name)
        save_lookup_report()
    if "references" in steps:
        fill_missing_references(rows, retry=retry_abstracts, sources=reference_sources)
    for row in rows:
        row["short_citation"] = short_citation(row.get("authors", ""), row.get("year", ""))
        row["citations_per_year"] = citations_per_year(row.get("citations"), row.get("year"))
    rows.sort(key=lambda row: float(row["citations_per_year"] or 0), reverse=True)
    save_rejected_report()

    os.makedirs(PAPERS_DIR, exist_ok=True)
    # Written beside the old file and read back first: only a file that reads back with every row replaces it.
    with open(path + ".new", "w", encoding="utf-8-sig", newline="") as file:   # utf-8-sig opens well in Excel
        writer = csv.DictWriter(file, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    written = count_rows(path + ".new")
    if written != len(rows):
        raise FileChanged(f"{path}: {len(rows)} rows were saved but {written} read back; the old file is untouched "
                          f"and the new one is kept as {path}.new for inspection.")
    os.replace(path + ".new", path)
    record_file_state(name, path, len(rows))
    return len(rows)


def save_log(rows):
    """One line per search and database: the record of what was searched, and when."""
    is_new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(["date", "search", "database", "found", "downloaded", "kept", "query"])
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

QUERY_BUILDERS = {"openalex": openalex_filter, "pubmed": pubmed_query, "scopus": scopus_query,
                  "semantic_scholar": semantic_scholar_query, "europe_pmc": europe_pmc_query,
                  "doaj": doaj_query, "core": core_query_log, "wos": wos_query}
SEARCHERS = {"openalex": search_openalex, "pubmed": search_pubmed, "scopus": search_scopus,
             "semantic_scholar": search_semantic_scholar, "europe_pmc": search_europe_pmc,
             "doaj": search_doaj, "core": search_core, "wos": search_wos}


def report_setup(searches, args):
    """Before anything runs: the period searched, and which keys and access this run has.
    Key values are never shown, only whether they are set."""
    today = datetime.date.today()
    end = end_date()
    print(f"Period: every search ends on {end} (end_date in {TERMS_FILE}); today is {today}.")
    if end > today:
        print("  WARNING: end_date is after today. Set it to the day of the final search, or a"
              " later run will cover a different period.")
    starts = {}
    for name in args.only or searches:
        if name in searches:
            starts.setdefault(str(searches[name].get("start_date") or "no start"), []).append(name)
    for start, names in starts.items():
        print(f"  from {start}: {', '.join(names)}")

    def state(value, missing):
        return "set" if value else f"not set ({missing})"
    print("Keys (from the environment):")
    print(f"  OPENALEX_API_KEY          {state(OPENALEX_API_KEY, 'works without; lower daily limit')}")
    print(f"  NCBI_API_KEY (PubMed)     {state(NCBI_API_KEY, 'works without, more slowly')}")
    print(f"  SEMANTIC_SCHOLAR_API_KEY  {state(SEMANTIC_SCHOLAR_API_KEY, 'works without; refused more often when busy')}")
    print(f"  ELSEVIER_API_KEY          {state(ELSEVIER_API_KEY, 'Scopus search and Elsevier abstracts are skipped')}")
    print(f"  ELSEVIER_INST_TOKEN       {state(ELSEVIER_INST_TOKEN, 'only needed off the university network')}")
    print(f"  SPRINGER_API_KEY          {state(SPRINGER_API_KEY, 'Springer abstracts are skipped')}")
    print(f"  CORE_API_KEY              {state(CORE_API_KEY, 'only used with --databases core; works without, at 100 tokens a day')}")
    print(f"  WOS_API_KEY               {state(WOS_API_KEY, 'only used with --databases wos')}")
    print(f"  CONTACT_EMAIL             {state(CONTACT_EMAIL, 'NEEDED in practice: without it Crossref gives the slow public pool and NCBI may block the script')}")
    if not CONTACT_EMAIL and not args.dry_run:
        print("  WARNING: CONTACT_EMAIL is not set. Set it (and register it with NCBI) before any large run.")
    if ELSEVIER_API_KEY and not args.dry_run:
        scopus, sciencedirect = elsevier_access_cache.setdefault("access", elsevier_access())
        print(f"Elsevier access: Scopus {'yes' if scopus else 'NO'}, ScienceDirect {'yes' if sciencedirect else 'no'}")
        print(f"Scopus search with abstracts (title_scopus): {'yes' if scopus_search_access() else 'NO'}")
        if elsevier_notes:
            print("  " + "; ".join(elsevier_notes))
        if not scopus and not any(n.startswith("quota") for n in elsevier_notes):
            print("  WARNING: no Scopus access. Connect to the university network (VPN) or set"
                  " ELSEVIER_INST_TOKEN; otherwise Scopus is not searched and Elsevier abstracts are skipped.")


# What a place's problem means and whether running again can help: (place, kind), then kind alone.
# A reset time is given only where the server gives it (Elsevier); OpenAlex's is an assumption, and says so.
OPENALEX_BUDGET = ("OpenAlex's daily budget is used up (HTTP 429, X-RateLimit-Remaining-USD 0). It resets at midnight UTC, which is 21:00 in "
                   "Brasília (assumed: OpenAlex does not say).")
SEMANTIC_SCHOLAR_BURSTS = ("Semantic Scholar answered 429 in bursts and does not say when to retry. Run again "
                           "later (in an hour, or the next day).")
ELSEVIER_REFUSED = ("Elsevier refused the key (HTTP 401/403). Running again will not help: check the key, and "
                    "that the university VPN is on.")
OPENALEX_TOO_FAST = ("OpenAlex answered 'too many requests' (HTTP 429) while its daily budget was not spent: the "
                     "requests came too fast. Run again now; only what is missing is asked.")
PROBLEMS_OF_PLACE = {
    ("openalex", "quota"): (OPENALEX_BUDGET, "yes, after the reset"),
    ("openalex", "rate_limit"): (OPENALEX_TOO_FAST, "yes"),
    ("semantic_scholar", "rate_limit"): (SEMANTIC_SCHOLAR_BURSTS, "yes"),
    ("elsevier", "quota"): ("Elsevier's weekly quota is used up. It resets {reset}.", "yes"),
    ("elsevier", "denied"): (ELSEVIER_REFUSED, "no"),
    ("springer", "denied"): ("Springer refused the key (HTTP 401). Running again will not help: check that the "
                             "key is valid for the Meta API.", "no"),
}
PLACE_FAMILY = {"title_openalex": "openalex", "title_semantic_scholar": "semantic_scholar", "title_scopus": "elsevier"}
PROBLEMS_OF_KIND = {
    "rate_limit": ("the server answered 'too many requests' (HTTP 429) and does not say when to retry. Run again later.", "yes"),
    "busy": ("the server was busy or failing (HTTP 5xx). Run again later.", "yes"),
    "network": ("could not connect. Check the network and the VPN, then run again.", "maybe"),
    "denied": ("the server refused access (HTTP 401/403). Running again will not help: check the key or the access.", "no"),
    "no_key": ("its key is not set. Set it in the terminal, then run again.", "yes, after setting the key"),
    "no_access": ("no access to Elsevier's abstracts. Connect to the university VPN (or set ELSEVIER_INST_TOKEN), "
                  "then run again.", "yes, after connecting"),
    "other": ("the server did not answer. Run again later.", "maybe"),
}


def count_papers(number):
    return f"{number:,} paper" + ("" if number == 1 else "s")


def reset_time(value):
    """Elsevier's X-RateLimit-Reset (seconds since 1970) as a date and time on this computer."""
    if str(value).isdigit():
        return datetime.datetime.fromtimestamp(int(value)).strftime("%Y-%m-%d %H:%M") + " (this computer's time)"
    return "at a time Elsevier did not give"


def explain_problem(place):
    """(what happened, can running again help) for a place that did not finish."""
    key = place["key"]
    text, retry = PROBLEMS_OF_PLACE.get((PLACE_FAMILY.get(key, key), place["kind"])) or PROBLEMS_OF_KIND[place["kind"]]
    return text.format(reset=reset_time(place["reset"])), retry


def print_run_summary(problems, parts, abstract_sources):
    """The last thing a run prints, so that whoever runs the script knows without reading any file whether
    more runs are needed: for every place asked, how many papers it answered of how many; for a place that
    did not finish, why and whether running again can help; then one verdict. Returns True when running the
    same command again could add something."""
    print("\n" + "=" * 78 + "\nRUN SUMMARY")
    again, refused_for_good, resets = [], [], []
    for entry in run_report:
        print(f"\n{entry['search']}: {entry['without']:,} of {entry['rows']:,} papers still without an abstract")
        for place in entry["places"]:
            answered = place["total"] - place["unanswered"] - place["refused"]
            line = f"  {place['label']:<26} {answered:>7,} of {place['total']:<7,}"
            if place["refused"]:
                line += f" ({place['refused']:,} refused for this key: fixed, running again will not help)"
            if not place["unanswered"]:
                print(line + " complete")
                continue
            what, retry = explain_problem(place)
            print(line + " NOT FINISHED")
            print(f"      {count_papers(place['unanswered'])} not answered: {what}")
            print(f"      Run again can help: {retry}")
            item = f"{entry['search']}, {place['label']}: {count_papers(place['unanswered'])}"
            (refused_for_good if retry == "no" else again).append(item)
            if place["reset"]:
                resets.append(f"{place['label']} {reset_time(place['reset'])}")
    if completion_gaps:
        print("\nRecords not completed with OpenAlex (it did not answer; its daily budget may be used up):")
        for gap in completion_gaps:
            print(f"  - {gap}")
            again.append(gap)
    if problems:
        print("\nSearches that did not finish:")
        for problem in problems:
            print(f"  - {problem}")
            again.append(problem)
    print("\n" + "-" * 78)
    if again:
        print(f"RESULT: INCOMPLETE. Run the same command again (only what is missing is asked). Still to do: {len(again)}")
        for item in again:
            print(f"  - {item}")
        if resets:
            print("  Reset times the servers gave: " + "; ".join(sorted(set(resets))))
    elif refused_for_good:
        print("RESULT: COMPLETE, but some places refused and running again will not help (check the key or the access):")
        for item in refused_for_good:
            print(f"  - {item}")
    else:
        print("RESULT: COMPLETE. " + ("Every place asked answered for every paper it was asked about."
                                if run_report else "Every search finished."))
    if "abstracts" in parts and abstract_sources:
        print("  Places not used in this run: " + ", ".join(s for s in ABSTRACT_SOURCES if s not in abstract_sources)
              + " (papers still without an abstract are not marked 'not_found' until every place has been used).")
    return bool(again)


def main():
    sys.stdout.reconfigure(line_buffering=True)   # progress shows at once, also through a pipe (| tee)
    parser = argparse.ArgumentParser(description="Search the databases for the literature review.")
    parser.add_argument("--only", nargs="+", metavar="SEARCH", help="run only these searches")
    parser.add_argument("--databases", nargs="+", choices=list(SEARCHERS),
                        help="use only these databases (default: the ones each search lists)")
    parser.add_argument("--all", action="store_true",
                        help="run the three parts: search, abstracts and references")
    parser.add_argument("--search", action="store_true",
                        help="search the databases (the default when no part is chosen)")
    parser.add_argument("--abstracts", "--fill-abstracts", dest="abstracts", action="store_true",
                        help="look for the abstracts still missing (needed before step 3)")
    parser.add_argument("--clean-abstracts", action="store_true",
                        help="only remove texts that are not abstracts (placeholders such as 'None') from the saved "
                             "files and list abstracts shared by different titles; no network (every other run does the "
                             "removal too)")
    parser.add_argument("--references", "--fill-references", dest="references", action="store_true",
                        help="look for the reference lists still missing (needed before step 5)")
    parser.add_argument("--reference-sources", nargs="+", choices=REFERENCE_SOURCES,
                        help="where to look for missing reference lists (default: everywhere)")
    parser.add_argument("--abstract-sources", nargs="+", choices=ABSTRACT_SOURCES,
                        help="where to look for missing abstracts (default: everywhere)")
    parser.add_argument("--complete", action="store_true",
                        help="only complete the saved records with OpenAlex data (dates, citations, reference lists); "
                             "no search, no abstract lookup. Use after a run that could not reach OpenAlex")
    parser.add_argument("--accept-file-changes", action="store_true",
                        help="continue although a search file differs from what this script last wrote (for example "
                             "after editing it by hand); the next save records the new state")
    parser.add_argument("--extra", action="store_true", help="also use the 'extra' terms of each block")
    parser.add_argument("--dry-run", action="store_true", help="show the queries without searching")
    args = parser.parse_args()
    if args.accept_file_changes:
        accept_file_changes.append(1)

    with open(TERMS_FILE, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    blocks, searches = config["term_blocks"], config["searches"]
    today = datetime.date.today().isoformat()
    problems = []
    parts = {"search", "abstracts", "references"} if args.all else \
        {part for part in ("search", "abstracts", "references") if getattr(args, part)} \
        or (set() if args.clean_abstracts or args.complete else {"search"})
    steps = tuple(part for part in ("abstracts", "references") if part in parts)
    report_setup(searches, args)
    print(f"Parts run: {', '.join(p for p in ('search', 'abstracts', 'references') if p in parts) or 'cleaning abstracts only'}")

    for name in args.only or searches:
        if name not in searches:
            print(f"\nUnknown search '{name}'. Available: {', '.join(searches)}")
            continue
        search = dict(searches[name])
        databases = args.databases or search.get("databases", DEFAULT_DATABASES)
        print(f"\n=== {name}: {search['description']}")

        if "search" not in parts and not args.dry_run:
            try:
                total = save(name, search, {}, retry_abstracts=True, abstract_sources=args.abstract_sources,
                             complete=args.complete, steps=steps, reference_sources=args.reference_sources)
            except FileChanged as error:
                print(f"  STOPPED: {error}")
                file_problems.append(name)
                continue
            print(f"  -> {total} papers in {PAPERS_DIR}/{name}.csv")
            continue

        if args.dry_run:
            for db in databases:
                print(f"\n[{db}]\n{QUERY_BUILDERS[db](search, blocks, args.extra)}")
            continue

        papers, log = {}, []
        for db in databases:
            print(f"  {db}...")
            found, results, problem = SEARCHERS[db](search, blocks, args.extra)
            kept = [p for p in results if not excluded_by_title(p, search)]
            for paper in kept:
                add(papers, paper, f"{name}/{db}")
            print(f"    found {found}, downloaded {len(results)}, kept {len(kept)}")
            if problem:
                print(f"    PROBLEM: {problem}")
                problems.append(f"{name}/{db}: {problem}")
            if problem and not results:
                print("    not written to the search record: the search did not run")
                continue
            note = f"[INCOMPLETE: {problem}] " if problem else ""
            log.append([today, name, db, found, len(results), len(kept),
                        note + QUERY_BUILDERS[db](search, blocks, args.extra)])

        try:
            total = save(name, search, papers, abstract_sources=args.abstract_sources, steps=steps,
                         reference_sources=args.reference_sources)
        except FileChanged as error:
            print(f"  STOPPED: {error}")
            file_problems.append(name)
            continue
        save_log(log)
        print(f"  -> {total} papers in {PAPERS_DIR}/{name}.csv")

    if not args.dry_run and ("abstracts" in parts or args.clean_abstracts):
        save_shared_report()
    skipped = [part for part in ("abstracts", "references") if part not in parts]
    if skipped and not args.dry_run and parts:
        print(f"\nNot run: {' and '.join(skipped)}. When a later step needs them: "
              + ", ".join({"abstracts": "--abstracts (before step 3)",
                           "references": "--references (before step 5)"}[part] for part in skipped)
              + ", or --all for everything.")
    if file_problems:
        print("\nRESULT: STOPPED for " + ", ".join(file_problems) + ": the search file changed outside this script "
              "(see the message above). Nothing was written for it. Exit code 4.")
        sys.exit(4)
    if args.complete and completion_gaps:
        print("\nRESULT: INCOMPLETE. OpenAlex did not answer for:\n  " + "\n  ".join(completion_gaps)
              + "\nRun the same command again after the next reset (21:00 Brasilia).")
        sys.exit(3)
    if not args.dry_run and parts:
        if print_run_summary(problems, parts, args.abstract_sources):
            sys.exit(3)   # 3 = incomplete: running the same command again can add something


if __name__ == "__main__":
    main()