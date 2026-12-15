# Name in the author's project: RQ1 - Literature review/4_full_text_screening/get_full_texts/find_nodoi.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
find_nodoi.py - for the "to review" GLP-1 papers that have no DOI, look for the paper in
PubMed, Crossref and Semantic Scholar (by id when the record came from there, else by title)
and write every candidate with the evidence to nodoi_candidates.csv.

A candidate is only a candidate: a human (or the browser step) still checks title, year and
authors before a DOI or PDF is accepted. Nothing is downloaded here.

Usage (from the review folder):
  ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/get_full_texts/find_nodoi.py
"""

import csv
import difflib
import re
import time

import requests

HERE = "4_full_text_screening/get_full_texts"
HEADERS = {"User-Agent": "Mozilla/5.0 (literature review, UFMG)"}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


LOOKUP_FAILED = {}   # host -> lookups that still failed after the retries: an empty answer is NOT "nothing found"


def get_json(url, **params):
    """The JSON answer; {} when the source has nothing (404) or kept failing (counted in LOOKUP_FAILED and reported at the end)."""
    import urllib.parse as _up
    host = _up.urlparse(url).netloc
    for attempt in range(6):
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


def same(a, b):
    return difflib.SequenceMatcher(None, re.sub(r"\W+", " ", a.lower()).strip(),
                                   re.sub(r"\W+", " ", b.lower()).strip()).ratio()


def main():
    csv.field_size_limit(10**9)
    review = [r for r in read_csv("3_abstract_screening/glp1_on_social_media_review.csv") if r["status"] == "to_review"]
    papers = {}
    for p in read_csv("2_clean_and_filter/glp1_on_social_media_papers.csv"):
        papers.setdefault((p["doi"] or "").strip().lower() or p["title"], p)
    rows = []
    for r in review:
        if (r["doi"] or "").strip():
            continue
        p = papers.get(r["title"])
        if not p:
            continue
        title, year = p["title"], str(p["year"])[:4]
        row = {"title": title, "year": year, "authors": p["authors"][:80], "venue": p["venue"], "url": p["url"],
               "pmid_in_record": p["pmid"], "open_pdf_url": p["open_pdf_url"]}
        # PubMed by title
        data = get_json("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi", db="pubmed",
                        term=f'"{title[:200]}"[Title]', retmode="json")
        ids = (data.get("esearchresult") or {}).get("idlist") or []
        row["pubmed_ids"] = ";".join(ids[:3])
        if ids:
            summary = get_json("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi", db="pubmed",
                               id=",".join(ids[:3]), retmode="json").get("result", {})
            best = max(((same(summary[i].get("title", ""), title), i) for i in ids[:3] if i in summary), default=(0, ""))
            row["pubmed_best"] = f"{best[1]} ({best[0]:.2f})"
        time.sleep(0.4)
        # Crossref by title
        items = (get_json("https://api.crossref.org/works", **{"query.bibliographic": f"{title} {year}", "rows": 3,
                 "select": "DOI,title,issued,author"}).get("message") or {}).get("items") or []
        best = ("", 0, "")
        for item in items:
            t = (item.get("title") or [""])[0]
            y = ((item.get("issued") or {}).get("date-parts") or [[""]])[0][0]
            score = same(t, title)
            if score > best[1]:
                best = (item.get("DOI", ""), score, str(y))
        row["crossref_best"] = f"{best[0]} ({best[1]:.2f}, {best[2]})" if best[0] else ""
        time.sleep(0.4)
        # Semantic Scholar by id or title
        ss = {}
        sid = p["url"].rsplit("/", 1)[-1] if "semanticscholar.org/paper/" in p["url"] else ""
        if sid:
            ss = get_json(f"https://api.semanticscholar.org/graph/v1/paper/{sid}",
                          fields="externalIds,openAccessPdf,venue,year")
        row["s2_doi"] = (ss.get("externalIds") or {}).get("DOI", "")
        row["s2_pdf"] = (ss.get("openAccessPdf") or {}).get("url", "")
        row["s2_venue"] = ss.get("venue", "")
        rows.append(row)
        print(f"{len(rows)}: {title[:60]} | pm {row.get('pubmed_best','-')} | cr {row['crossref_best']} | s2 {row['s2_doi']}", flush=True)
        time.sleep(1)
    columns = ["title", "year", "authors", "venue", "url", "pmid_in_record", "open_pdf_url", "pubmed_ids",
               "pubmed_best", "crossref_best", "s2_doi", "s2_pdf", "s2_venue"]
    with open(f"{HERE}/nodoi_candidates.csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
