# Name in the author's project: RQ1 - Literature review/4_full_text_screening/get_full_texts/fetch_more_sources.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
fetch_more_sources.py - a second, parallel pass for the papers still "not retrieved" after fetch_open_pdfs*.py.
Written 7 Nov 2026 from "Script playbook - finding PDFs without a browser.md".

One thread per source, each with its own wait (the sources do not slow each other down); downloads run in
a pool beside the searches, so a PDF is fetched as soon as a link appears:
  Semantic Scholar  by DOI in batches of 500 (1 request/second), then by title for the rest      (x-api-key)
  OpenAlex          by DOI, or by title                                                        (api_key, mailto)
  arXiv             by title, one request every 3.1 seconds
  Crossref          PDF links the publisher registered, by DOI or by title                     (mailto)
  Unpaywall         by DOI                                                                     (email)
  Europe PMC        by DOI or title (PubMed Central copies)
A title match is accepted only if the title is nearly identical (similarity >= 0.95) and the year is within
one year. A file counts only if it starts with %PDF. The keys come only from the environment
(OPENALEX_API_KEY, SEMANTIC_SCHOLAR_API_KEY, CONTACT_EMAIL) and are never printed or written anywhere.

Input : <topic>_full_text_results.csv, outcome == not_retrieved (and 2_clean_and_filter/<topic>_papers.csv)
Output: ~/glp1_local/pdfs_<topic>/<doi with non-letters as _>.pdf   (private, never shared)
        get_full_texts/<topic>/search_record_more_sources.csv
        ~/glp1_local/more_sources_cache_<topic>.json  (progress; a rerun resumes)
Usage (from the review folder):  python 4_full_text_screening/get_full_texts/fetch_more_sources.py <topic> [--dry] [--limit N]
"""

import argparse
import collections
import csv
import difflib
import json
import os
import queue
import re
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import requests

csv.field_size_limit(10**9)
ap = argparse.ArgumentParser()
ap.add_argument("topic")
ap.add_argument("--dry", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--core-missing", action="store_true", help="also search the core papers that have no PDF yet")
ap.add_argument("--skip", default="", help="comma list of sources to leave out, e.g. arxiv")
ap.add_argument("--no-download", action="store_true", help="only look for links")
ARGS = ap.parse_args()
TOPIC = ARGS.topic
STEP = "4_full_text_screening"
HERE = f"{STEP}/get_full_texts/{TOPIC}"
OUT = os.path.expanduser(f"~/glp1_local/pdfs_{TOPIC}")
CACHE = os.path.expanduser(f"~/glp1_local/more_sources_cache_{TOPIC}.json")
HAVE_DIRS = [OUT]
if TOPIC == "glp1_on_social_media":     # the thesis topic keeps its PDFs where the other GLP-1 PDFs are
    OUT = f"{STEP}/private_do_not_publish/pdfs"
    HERE = f"{STEP}/get_full_texts"
    HAVE_DIRS = [OUT, os.path.expanduser("~/glp1_local/pdfs")]
HEADERS = {"User-Agent": "Mozilla/5.0 (literature review, UFMG)"}
S2_KEY = os.environ.get("SEMANTIC_SCHOLAR_API_KEY", "")
OA_KEY = os.environ.get("OPENALEX_API_KEY", "")
EMAIL = os.environ.get("CONTACT_EMAIL", "")
MAX_BYTES = 100 * 1024 * 1024
DOWNLOADERS = 4


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clean_doi(d):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").strip().lower())


def file_name(doi, title):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", doi or title[:80]).strip("_") + ".pdf"


def norm(t):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", (t or "").lower())).strip()


def same_title(a, b):
    return bool(a and b) and difflib.SequenceMatcher(None, norm(a), norm(b)).ratio() >= 0.95


def year_ok(a, b):
    try:
        return abs(int(str(a)[:4]) - int(str(b)[:4])) <= 1
    except ValueError:
        return True


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


# ------------------------------------------------------------------ requests with a wait per source
class Limiter:
    def __init__(self, gap):
        self.gap, self.last, self.lock = gap, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            delay = self.last + self.gap - time.time()
            if delay > 0:
                time.sleep(delay)
            self.last = time.time()


GAP = {"s2": 1.1, "openalex": 0.25, "arxiv": 3.1, "crossref": 0.3, "unpaywall": 0.15, "europepmc": 0.3}
LIM = {k: Limiter(v) for k, v in GAP.items()}
FAILED = collections.Counter()
BASE_GAP = dict(GAP)
STREAK = collections.Counter()      # failures in a row per source; 3 in a row switches the source off for this run


def call(source, url, params=None, headers=None, body=None):
    """The response, or None (nothing found, or the source kept failing: counted in FAILED)."""
    h = dict(HEADERS)
    h.update(headers or {})
    if STREAK[source] >= 3:
        return None
    for attempt in range(6):
        LIM[source].wait()
        try:
            r = requests.request("POST" if body is not None else "GET", url, params=params, headers=h, json=body, timeout=60)
        except requests.RequestException:
            time.sleep(min(60, 5 * 2 ** attempt))
            continue
        if r.status_code == 200:
            STREAK[source] = 0
            LIM[source].gap = max(BASE_GAP[source], LIM[source].gap * 0.9)     # speed back up slowly
            return r
        if r.status_code == 404:
            return None
        if r.status_code in (400, 401, 403):
            FAILED[source] += 1
            return None
        LIM[source].gap = min(60, LIM[source].gap * 2)      # a refusal slows the whole source, not one thread
        retry = r.headers.get("Retry-After", "")
        time.sleep(float(retry) if retry.isdigit() else min(60, 5 * 2 ** attempt))
    FAILED[source] += 1
    STREAK[source] += 1
    if STREAK[source] == 3:
        print(f"  {source}: 3 failed calls in a row, switched off for this run", flush=True)
    return None


def js(r):
    try:
        return r.json() if r is not None else {}
    except ValueError:
        return {}


# ------------------------------------------------------------------ the sources
def oa_urls(work):
    urls = []
    best = work.get("best_oa_location") or {}
    urls += [best.get("pdf_url"), (work.get("open_access") or {}).get("oa_url")]
    for loc in work.get("locations") or []:
        urls.append(loc.get("pdf_url"))
        if loc.get("is_oa"):
            urls.append(loc.get("landing_page_url"))
    return [u for u in urls if u]


def s2_urls(rec):
    urls = [((rec or {}).get("openAccessPdf") or {}).get("url")]
    arxiv = ((rec or {}).get("externalIds") or {}).get("ArXiv")
    if arxiv:
        urls.append(f"https://arxiv.org/pdf/{arxiv}")
    return [u for u in urls if u]


def run_s2(items, cache, emit):
    hdr = {"x-api-key": S2_KEY} if S2_KEY else {}
    fields = "title,year,openAccessPdf,externalIds"
    todo = [(i, p) for i, p in items if p["doi"] and p["key"] not in cache]
    for part in chunks(todo, 500):
        r = call("s2", "https://api.semanticscholar.org/graph/v1/paper/batch", params={"fields": fields},
                 headers=hdr, body={"ids": [f"DOI:{p['doi']}" for _, p in part]})
        data = js(r) if r is not None else None
        if isinstance(data, list) and len(data) == len(part):
            for (i, p), rec in zip(part, data):
                cache[p["key"]] = s2_urls(rec)
    for i, p in items:                                   # links the DOI batch found: start downloading at once
        for u in cache.get(p["key"], []):
            emit(i, "semantic scholar", u)

    def by_title(item):
        i, p = item
        tkey = p["key"] + "|title"
        if tkey not in cache:
            r = call("s2", "https://api.semanticscholar.org/graph/v1/paper/search/match",
                     params={"query": p["title"][:300], "fields": fields}, headers=hdr)
            urls = []
            for rec in js(r).get("data") or []:
                if same_title(rec.get("title"), p["title"]) and year_ok(rec.get("year"), p["year"]):
                    urls = s2_urls(rec)
                    break
            cache[tkey] = urls
        for u in cache[tkey]:
            emit(i, "semantic scholar", u)

    due = [(i, p) for i, p in items if not cache.get(p["key"])]
    # one answer takes seconds, so several wait at once; the limiter still starts them 1.1 s apart
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(by_title, due))


def per_item(source, label, lookup):
    def run(items, cache, emit):
        for i, p in items:
            if p["key"] not in cache:
                cache[p["key"]] = lookup(p)
            for u in cache[p["key"]]:
                emit(i, label, u)
    return run


def lookup_openalex(p):
    params = {"select": "id,doi,title,publication_year,best_oa_location,open_access,locations", "mailto": EMAIL}
    if OA_KEY:
        params["api_key"] = OA_KEY
    if p["doi"]:
        return oa_urls(js(call("openalex", f"https://api.openalex.org/works/doi:{p['doi']}", params=params)))
    params.update({"filter": "title.search:" + re.sub(r"[,:|]", " ", p["title"])[:200], "per-page": 5})
    for w in js(call("openalex", "https://api.openalex.org/works", params=params)).get("results") or []:
        if same_title(w.get("title"), p["title"]) and year_ok(w.get("publication_year"), p["year"]):
            return oa_urls(w)
    return []


def lookup_arxiv(p):
    if len(norm(p["title"])) < 20:
        return []
    query = "ti:\"" + re.sub(r"[\"()]", " ", p["title"])[:250] + "\""
    r = call("arxiv", "https://export.arxiv.org/api/query", params={"search_query": query, "max_results": 3})
    if r is None:
        return []
    try:
        root = ET.fromstring(r.content)
    except ET.ParseError:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for entry in root.findall("a:entry", ns):
        title = entry.findtext("a:title", "", ns)
        published = entry.findtext("a:published", "", ns)
        if same_title(title, p["title"]) and year_ok(published, p["year"]):
            arxiv_id = entry.findtext("a:id", "", ns).rsplit("/abs/", 1)[-1]
            return [f"https://arxiv.org/pdf/{arxiv_id}"]
    return []


def crossref_pdf(item):
    return [l["URL"] for l in item.get("link") or [] if l.get("content-type") == "application/pdf" and l.get("URL")]


def lookup_crossref(p):
    if p["doi"]:
        r = call("crossref", f"https://api.crossref.org/works/{urllib.parse.quote(p['doi'])}", params={"mailto": EMAIL})
        return crossref_pdf(js(r).get("message") or {})
    r = call("crossref", "https://api.crossref.org/works", params={"query.bibliographic": p["title"][:300], "rows": 3, "mailto": EMAIL,
                                                                   "select": "DOI,title,link,issued"})
    for item in (js(r).get("message") or {}).get("items") or []:
        year = ((item.get("issued") or {}).get("date-parts") or [[None]])[0][0]
        if same_title((item.get("title") or [""])[0], p["title"]) and year_ok(year, p["year"]):
            return crossref_pdf(item)
    return []


def lookup_unpaywall(p):
    if not (p["doi"] and EMAIL):
        return []
    rec = js(call("unpaywall", f"https://api.unpaywall.org/v2/{urllib.parse.quote(p['doi'])}", params={"email": EMAIL}))
    urls = []
    for loc in [rec.get("best_oa_location")] + (rec.get("oa_locations") or []):
        if loc:
            urls += [loc.get("url_for_pdf"), loc.get("url")]
    return [u for u in urls if u]


def lookup_europepmc(p):
    query = f'DOI:"{p["doi"]}"' if p["doi"] else f'TITLE:"{re.sub(chr(34), " ", p["title"])[:250]}"'
    r = call("europepmc", "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
             params={"query": query, "format": "json", "resultType": "lite", "pageSize": 3})
    for rec in (js(r).get("resultList") or {}).get("result") or []:
        if rec.get("pmcid") and rec.get("isOpenAccess") == "Y" and (p["doi"] or (same_title(rec.get("title"), p["title"]) and year_ok(rec.get("pubYear"), p["year"]))):
            return [f"https://europepmc.org/articles/{rec['pmcid']}?pdf=render"]
    return []


FINDERS = {
    "s2": run_s2,
    "openalex": per_item("openalex", "openalex", lookup_openalex),
    "arxiv": per_item("arxiv", "arxiv", lookup_arxiv),
    "crossref": per_item("crossref", "crossref", lookup_crossref),
    "unpaywall": per_item("unpaywall", "unpaywall", lookup_unpaywall),
    "europepmc": per_item("europepmc", "europe pmc", lookup_europepmc),
}

# ------------------------------------------------------------------ downloads
HOST = collections.defaultdict(lambda: [threading.Lock(), 0.0])


def polite(host):
    lock_last = HOST[host]
    with lock_last[0]:
        delay = lock_last[1] + 1.0 - time.time()
        if delay > 0:
            time.sleep(delay)
        lock_last[1] = time.time()


def fetch_pdf(url, path, depth=0):
    """'' if the link gave a PDF (saved to path), else the reason."""
    polite(urllib.parse.urlparse(url).netloc)
    try:
        r = requests.get(url, headers=HEADERS, timeout=(15, 60), allow_redirects=True, stream=True)
    except requests.RequestException as e:
        return f"connection problem ({type(e).__name__})"
    try:
        if r.status_code != 200:
            return f"HTTP {r.status_code}"
        if int(r.headers.get("Content-Length", "0") or 0) > MAX_BYTES:
            return "file over 100 MB"
        blocks = r.iter_content(65536)
        first = next(blocks, b"")
        if first.startswith(b"%PDF"):
            size = len(first)
            with open(path + ".part", "wb") as f:
                f.write(first)
                for block in blocks:
                    size += len(block)
                    if size > MAX_BYTES:
                        f.close()
                        os.remove(path + ".part")
                        return "file over 100 MB"
                    f.write(block)
            if size < 10_000:
                os.remove(path + ".part")
                return "file under 10 KB"
            os.replace(path + ".part", path)
            return ""
        page = first
        for block in blocks:
            page += block
            if len(page) > 2_000_000:
                break
        found = re.search(rb'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)', page) \
            or re.search(rb'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']citation_pdf_url', page)
        if not found or depth:
            return "web page, not a PDF"
        return fetch_pdf(urllib.parse.urljoin(r.url, found.group(1).decode()), path, depth=1)
    finally:
        r.close()


def main():
    results = read_csv(f"{STEP}/{TOPIC}_full_text_results.csv")
    wanted = [r for r in results if r["outcome"] == "not_retrieved"]
    if ARGS.core_missing:
        seen = {clean_doi(r["doi"]) or r["title"] for r in wanted}
        for r in read_csv(f"{STEP}/{TOPIC}_core.csv"):
            key = clean_doi(r["doi"]) or r["title"]
            if key not in seen and not any(os.path.exists(os.path.join(d, file_name(clean_doi(r["doi"]), r["title"]))) for d in HAVE_DIRS):
                wanted.append(r)
                seen.add(key)
    papers = {}
    for p in read_csv(f"2_clean_and_filter/{TOPIC}_papers.csv"):
        papers.setdefault(clean_doi(p["doi"]) or p["title"], p)
    os.makedirs(OUT, exist_ok=True)
    items, have = [], 0
    for r in wanted:
        doi = clean_doi(r["doi"])
        p = papers.get(doi or r["title"])
        rec = {"key": doi or r["title"], "doi": doi, "title": r["title"], "year": r["year"],
               "name": file_name(doi, r["title"]), "openalex_id": (p or {}).get("openalex_id", "")}
        if any(os.path.exists(os.path.join(d, rec["name"])) for d in HAVE_DIRS):
            have += 1
            continue
        items.append((len(items), rec))
    if ARGS.limit:
        items = items[:ARGS.limit]
    nodoi = sum(1 for _, p in items if not p["doi"])
    print(f"{len(wanted)} not retrieved; {have} already on disk; {len(items)} to search ({nodoi} without a DOI)")
    print("keys present:", {"semantic_scholar": bool(S2_KEY), "openalex": bool(OA_KEY), "email": bool(EMAIL)})
    n = len(items)
    est = {"s2": (-(-(n - nodoi) // 500) + nodoi + n) * GAP["s2"], "openalex": n * GAP["openalex"] * 2, "arxiv": n * GAP["arxiv"],
           "crossref": n * GAP["crossref"] * 2, "unpaywall": (n - nodoi) * GAP["unpaywall"] * 2, "europepmc": n * GAP["europepmc"] * 2}
    print("minimum minutes per source (waits only):", {k: round(v / 60, 1) for k, v in est.items()})
    if ARGS.dry:
        return

    for name in [x for x in ARGS.skip.split(",") if x]:
        FINDERS.pop(name, None)
    cache = {s: {} for s in FINDERS}
    if os.path.exists(CACHE):
        cache.update(json.load(open(CACHE)))
    work = queue.Queue()
    done, tried, problems = {}, collections.defaultdict(set), collections.defaultdict(list)
    state_lock = threading.Lock()
    live = {"finders": len(FINDERS)}
    by_index = dict(items)

    def emit(i, source, url):
        with state_lock:
            if i in done or url in tried[i]:
                return
            tried[i].add(url)
        work.put((i, source, url))

    def finder(name):
        try:
            FINDERS[name](items, cache[name], emit)
        except Exception as e:                       # one source failing must not stop the others
            print(f"  {name} stopped: {type(e).__name__}: {e}", flush=True)
        finally:
            with state_lock:
                live["finders"] -= 1

    def downloader():
        while True:
            try:
                i, source, url = work.get(timeout=2)
            except queue.Empty:
                if live["finders"] <= 0:
                    return
                continue
            with state_lock:
                if i in done:
                    continue
            if ARGS.no_download:
                with state_lock:
                    done[i] = (source, url)
                continue
            try:
                problem = fetch_pdf(url, os.path.join(OUT, by_index[i]["name"]))
            except Exception as e:                   # a bad file must not kill the download thread
                problem = f"error ({type(e).__name__})"
            with state_lock:
                if not problem:
                    done[i] = (source, urllib.parse.urlparse(url).netloc)
                else:
                    problems[i].append(f"{source}: {problem}")

    threads = [threading.Thread(target=finder, args=(n,), daemon=True) for n in FINDERS]
    threads += [threading.Thread(target=downloader, daemon=True) for _ in range(DOWNLOADERS)]
    for t in threads:
        t.start()
    started = time.time()
    while any(t.is_alive() for t in threads):
        time.sleep(30)
        json.dump(cache, open(CACHE, "w"))
        progress = {k: len(v) for k, v in cache.items()}
        print(f"[{(time.time() - started) / 60:5.1f} min] downloaded {len(done)}; waiting {work.qsize()}; searched per source {progress}", flush=True)
    json.dump(cache, open(CACHE, "w"))

    rows = []
    for i, p in items:
        found = done.get(i)
        rows.append({"file_name": p["name"], "doi": p["doi"], "title": p["title"], "year": p["year"],
                     "result": "downloaded" if found else "not_found", "source": found[0] if found else "",
                     "host": found[1] if found else "", "links_tried": len(tried[i]),
                     "problems": "; ".join(dict.fromkeys(problems[i]))[:300]})
    os.makedirs(HERE, exist_ok=True)
    with open(f"{HERE}/search_record_more_sources.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Done:", collections.Counter(r["result"] for r in rows), "by source:", collections.Counter(r["source"] for r in rows if r["source"]))
    print("Lookups that failed after retries (their papers may have a copy we did not see):", dict(FAILED) or "none")


if __name__ == "__main__":
    main()
