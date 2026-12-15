# Name in the author's project: RQ1 - Literature review/4_full_text_screening/get_full_texts/fetch_open_pdfs.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
fetch_open_pdfs.py - step 1 of the full-text tie-break (see Plan.md): every GLP-1 paper that is
"to review" (268), every open copy we can find, no browser needed.

For each paper, in this order, until one gives a real PDF (first bytes %PDF):
  1. the open link in 2_clean_and_filter (OpenAlex best location)
  2. every other OpenAlex location (repositories, preprint servers) and Europe PMC's PDF
  3. Unpaywall (needs CONTACT_EMAIL)
  4. Semantic Scholar's open-access PDF
For a paper without a DOI, first looks it up by title in OpenAlex (accepted only if the title is
nearly identical and the year agrees), then tries the same steps with what it finds.

Writes:
  4_full_text_screening/private_do_not_publish/pdfs/<doi with non-letters as _>.pdf   the files (named as in the rest of the project)
  4_full_text_screening/get_full_texts/full_text_search_record.csv       one row per paper: result, source, reason
  4_full_text_screening/get_full_texts/papers_to_download_by_hand.csv    the papers still without a PDF, for the browser pass
A file already in 4_full_text_screening/private_do_not_publish/pdfs/ is
not downloaded again. Safe to stop and rerun.

Usage (from the review folder; keys stay in your terminal):
  ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/get_full_texts/fetch_open_pdfs.py --dry   # counts only
  ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/get_full_texts/fetch_open_pdfs.py
  ... fetch_open_pdfs.py --new-only   # only the papers not yet in full_text_search_record.csv: the earlier rows stay as they
                                      # are (hand notes, results of the browser pass) and the new ones are added; the
                                      # by-hand list then holds only the new papers without an open copy
"""

import csv
import difflib
import os
import re
import sys
import time

import requests

HERE = "4_full_text_screening/get_full_texts"
OUT = "4_full_text_screening/private_do_not_publish/pdfs"
HAVE = ["4_full_text_screening/private_do_not_publish/pdfs"]
HEADERS = {"User-Agent": "Mozilla/5.0 (literature review, UFMG)"}
COLUMNS = ["file_name", "doi", "title", "year", "publisher_prefix", "your_decision", "access", "result", "source",
           "reason", "doi_found_by_title", "how_obtained"]
EMAIL = os.environ.get("CONTACT_EMAIL", "")
OPENALEX_KEY = os.environ.get("OPENALEX_API_KEY", "")


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, columns):
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def clean_doi(doi):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (doi or "").strip().lower())


def file_name(doi, title):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", doi or title[:80]).strip("_") + ".pdf"


LOOKUP_FAILED = {}   # host -> lookups that still failed after the retries: an empty answer is NOT "nothing found"


def get_json(url, **params):
    """The JSON answer; {} when the source has nothing (404) or kept failing (counted in LOOKUP_FAILED and reported at the end)."""
    import urllib.parse as _up
    host = _up.urlparse(url).netloc
    if OPENALEX_KEY and "openalex.org" in url:
        params["api_key"] = OPENALEX_KEY
    for attempt in range(6):
        if "throttle" in globals():
            throttle(url)
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=60)
            if response.status_code == 200:
                return response.json()
            if response.status_code in (400, 401, 403, 404):
                if response.status_code != 404:
                    print(f"    {host}: HTTP {response.status_code}", flush=True)
                    LOOKUP_FAILED[host] = LOOKUP_FAILED.get(host, 0) + 1
                return {}
            time.sleep(min(60, 5 * 2 ** attempt))      # 429 / 5xx: wait and try again
        except (requests.RequestException, ValueError):
            time.sleep(min(60, 5 * 2 ** attempt))
    LOOKUP_FAILED[host] = LOOKUP_FAILED.get(host, 0) + 1
    return {}


def download(url, path, depth=0):
    """'' if the link gave a PDF (saved to path), else the reason."""
    try:
        response = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
    except requests.RequestException as error:
        return f"connection problem ({type(error).__name__})"
    if response.status_code != 200:
        return f"HTTP {response.status_code}"
    if not response.content.startswith(b"%PDF"):
        found = re.search(rb'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)', response.content) \
            or re.search(rb'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']citation_pdf_url', response.content)
        if not found or depth:
            return "web page, not a PDF"
        return download(requests.compat.urljoin(response.url, found.group(1).decode()), path, depth=1)
    with open(path, "wb") as file:
        file.write(response.content)
    return ""


def title_lookup(paper):
    """DOI-less paper: the OpenAlex work whose title is nearly identical and whose year agrees."""
    data = get_json("https://api.openalex.org/works", filter="title.search:" + re.sub(r"[,:|]", " ", paper["title"])[:200],
                    select="id,doi,title,publication_year,best_oa_location,open_access", **{"per-page": 5})
    for work in data.get("results") or []:
        same = difflib.SequenceMatcher(None, (work.get("title") or "").lower(), paper["title"].lower()).ratio()
        if same >= 0.95 and str(work.get("publication_year")) == str(paper["year"])[:4]:
            return work
    return None


def candidate_urls(paper, work=None):
    """(source, url) pairs in the order to try."""
    pairs = []
    if paper.get("open_pdf_url"):
        pairs.append(("openalex link", paper["open_pdf_url"]))
    if work:
        pairs.append(("openalex title match", (work.get("best_oa_location") or {}).get("pdf_url")))
        pairs.append(("openalex title match", (work.get("open_access") or {}).get("oa_url")))
    openalex_id = paper.get("openalex_id") or (work or {}).get("id", "")
    if openalex_id:
        record = get_json(f"https://api.openalex.org/works/{openalex_id.rsplit('/', 1)[-1]}", select="locations,ids")
        for location in record.get("locations") or []:
            pairs.append(("openalex location", location.get("pdf_url")))
            if location.get("is_oa"):
                pairs.append(("openalex location", location.get("landing_page_url")))
        pmcid = ((record.get("ids") or {}).get("pmcid") or "").rstrip("/").split("/")[-1]
        if pmcid:
            pairs.append(("europe pmc", f"https://europepmc.org/articles/{pmcid}?pdf=render"))
    doi = clean_doi(paper.get("doi")) or clean_doi((work or {}).get("doi"))
    if doi and EMAIL:
        record = get_json(f"https://api.unpaywall.org/v2/{doi}", email=EMAIL)
        for location in [record.get("best_oa_location")] + (record.get("oa_locations") or []):
            if location:
                pairs += [("unpaywall", location.get("url_for_pdf")), ("unpaywall", location.get("url"))]
    if doi:
        record = get_json(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}", fields="openAccessPdf")
        pairs.append(("semantic scholar", (record.get("openAccessPdf") or {}).get("url")))
    seen, result = set(), []
    for source, url in pairs:
        if url and url not in seen:
            seen.add(url)
            result.append((source, url))
    return result


def main():
    csv.field_size_limit(10**9)
    dry = "--dry" in sys.argv
    new_only = "--new-only" in sys.argv
    review = [r for r in read_csv("3_abstract_screening/glp1_on_social_media_review.csv") if r["status"] == "to_review"]
    papers = {}
    for p in read_csv("2_clean_and_filter/glp1_on_social_media_papers.csv"):
        papers.setdefault(clean_doi(p["doi"]) or p["title"], p)
    todo = []
    for r in review:
        key = clean_doi(r["doi"]) or r["title"]
        paper = papers.get(key)
        if paper is None:
            print("not in 2_clean_and_filter, skipped:", r["title"][:80])
            continue
        todo.append((r, paper))
    earlier = read_csv(f"{HERE}/full_text_search_record.csv") if new_only and os.path.exists(f"{HERE}/full_text_search_record.csv") else []
    if new_only:
        seen = {x["file_name"] for x in earlier}
        todo = [(r, p) for r, p in todo if file_name(clean_doi(r["doi"]), r["title"]) not in seen]
        print(f"--new-only: {len(earlier)} papers already in the record are left as they are")
    have_names = {f for d in HAVE for f in os.listdir(d)} if all(os.path.isdir(d) for d in HAVE) else set()
    os.makedirs(OUT, exist_ok=True)
    print(f"{len(todo)} papers to review; {sum(1 for r, _ in todo if not clean_doi(r['doi']))} without a DOI; "
          f"{sum(1 for r, p in todo if file_name(clean_doi(r['doi']), r['title']) in have_names)} already have a PDF")
    if dry:
        return

    ledger = list(earlier)
    for number, (r, paper) in enumerate(todo, 1):
        doi = clean_doi(r["doi"])
        name = file_name(doi, r["title"])
        path = os.path.join(OUT, name)
        row = {"file_name": name, "doi": doi, "title": r["title"], "year": r["year"],
               "publisher_prefix": doi.split("/")[0] if doi else "", "your_decision": r["your_decision"],
               "access": paper.get("access", ""), "result": "", "source": "", "reason": ""}
        if os.path.exists(path):
            row.update(result="downloaded", source="earlier run")
        elif name in have_names:
            row.update(result="already_have", source="6_citation_analysis pdfs")
        else:
            work = None
            if not doi:
                work = title_lookup(paper)
                time.sleep(0.5)
                if work and work.get("doi"):
                    row["doi_found_by_title"] = clean_doi(work["doi"])
            problems = []
            for source, url in candidate_urls(paper, work):
                problem = download(url, path)
                if not problem:
                    row.update(result="downloaded", source=source)
                    break
                problems.append(problem)
                time.sleep(1)
            else:
                row.update(result="not_open", reason=("; ".join(dict.fromkeys(problems)) or "no open link found")
                           + (" (title lookup found nothing)" if not doi and not work else ""))
        ledger.append(row)
        print(f"  {number} of {len(todo)}: {row['result']} {row['source']} {row['reason'][:60]}", flush=True)
        write_csv(f"{HERE}/full_text_search_record.csv", ledger, COLUMNS)
        time.sleep(1)
    fresh = ledger[len(earlier):]
    write_csv(f"{HERE}/papers_to_download_by_hand.csv", [x for x in fresh if x["result"] == "not_open"], COLUMNS)
    counts = {k: sum(1 for x in ledger if x["result"] == k) for k in ("downloaded", "already_have", "not_open")}
    print("Done:", counts, f"-> {HERE}/full_text_search_record.csv and {HERE}/papers_to_download_by_hand.csv")
    if LOOKUP_FAILED:
        print("WARNING: lookups that failed after retries (their papers may have an open copy we did not see):", LOOKUP_FAILED)
    else:
        print("Every lookup answered (no source refused or timed out after retries).")


if __name__ == "__main__":
    main()
