# Name in the author's project: RQ1 - Literature review/8_checks/check_known_papers.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
check_known_papers.py - stage 7: did the method find the key studies named by Perplexity and Claude?

Reads the study tables of the answers to the key-studies prompts (old codes P1-P4) in
  POC 2/RQ1 - Literature review/AI research reports/Key studies/<folder>/   one report per tool and run, named
      "<folder> - <tool> - <date>.md" with <tool> = Perplexity, Claude agent (Claude agents) or
      Claude Research (Claude's Research tool, where it was run: GLP-1 on social media and clinical background)
and, for every study:
  1. checks that it exists, by DOI or by title, in OpenAlex, then Crossref, Europe PMC, Semantic
     Scholar and Scopus (Scopus needs ELSEVIER_API_KEY and the university network; without them it
     is skipped, and running the script again on the VPN checks the studies still not found);
  2. finds where it is in the method: in the core (both models kept it, or they disagree), among
     the foundations (cited by two or more core papers), dropped by both models, removed as a
     non-paper, outside the period, or never returned by the searches;
  3. for the studies in the core, where each ranking places them (percent of the core above them).

Writes, in 8_checks/:
  <topic>.csv     one line per study, with where it was found and why it was lost
  summary.md      the counts per topic and the rankings compared

The lookups are saved in 8_checks/lookups.json: a later run asks only about the studies
not found yet, so a second run on the VPN adds Scopus without repeating the rest.

Usage (from the review folder):
  python 8_checks/check_known_papers.py
"""

import csv
import glob
import json
import os
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request

# (tool as shown in the output, tool part of the report's file name); a missing file is skipped.
# Layout since 8 Nov 2026: Key studies/<folder>/<folder> - <tool> - <date>.md
KEY_STUDIES = "AI research reports/Key studies"
ANSWERS = [("Perplexity", "Perplexity"), ("Claude", "Claude agent"), ("Claude Research", "Claude Research")]
TOOLS = [tool for tool, _ in ANSWERS]
PROMPTS = {"glp1_on_social_media": "Key studies, GLP-1 on social media",
           "mental_health_and_addiction": "Key studies, GLP-1 mental health and addiction",
           "platform_research_methods": "Key studies, research methods with Reddit and TikTok",
           "clinical_background": "Key studies, GLP-1 clinical background"}
TOPIC_FILES = {"glp1_on_social_media": ["glp1_on_social_media"],
               "mental_health_and_addiction": ["glp1_mental_health", "glp1_eating_behavior", "glp1_addiction_and_reward"],
               "platform_research_methods": ["reddit_tiktok_health_methods", "reddit_tiktok_users_and_threads",
                                             "reddit_tiktok_pharmacovigilance"],
               "clinical_background": ["glp1_history", "glp1_trials_and_safety"]}
RANKINGS = ["citations", "per_year", "cited_by_core", "coupling", "pagerank"]
OUT_DIR = "8_checks"
LISTS_DIR = "6_citation_analysis"
OPENALEX = "https://api.openalex.org/works"
CROSSREF = "https://api.crossref.org/works"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
SEMANTIC_SCHOLAR = "https://api.semanticscholar.org/graph/v1/paper/"
SCOPUS = "https://api.elsevier.com/content/search/scopus"
ELSEVIER_API_KEY = os.environ.get("ELSEVIER_API_KEY", "")
SCOPUS_SKIP = not ELSEVIER_API_KEY      # also set to True by scopus_status() when Scopus refuses the connection
CONTACT_EMAIL = os.environ.get("CONTACT_EMAIL", "")
OPENALEX_API_KEY = os.environ.get("OPENALEX_API_KEY", "")
LOOKUPS = os.path.join("8_checks", "lookups.json")
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s|*`]+")      # Lancet DOIs contain "(...)"
web = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def norm_title(title):
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())


def clean_doi(doi):
    doi = (doi or "").lower().rstrip(".,;`").replace("https://doi.org/", "")
    while doi.endswith(")") and doi.count(")") > doi.count("("):
        doi = doi[:-1]                   # a ")" that closes a markdown link, not the DOI
    return doi


def studies_in(path):
    """The rows of the answer's study table: (title, year, doi)."""
    rows, header = [], None
    for line in open(path, encoding="utf-8"):
        if not line.startswith("|"):
            header = None if not line.strip() else header
            continue
        cells = [c.strip().strip("*_ ") for c in line.strip().strip("|").split("|")]
        if header is None:
            header = [c.lower() for c in cells]
            continue
        if set(cells[0]) <= set(":- "):
            continue
        if "title" not in header:
            continue
        row = dict(zip(header, cells))
        doi = DOI_RE.search(row.get("doi", "") or line)
        rows.append({"title": row.get("title", ""), "year": row.get("year", "")[:4],
                     "doi": clean_doi(doi.group(0)) if doi else ""})
    return rows


def get(url, params, headers=None):
    """The JSON answer, or None (not found, or the source refused after a few tries)."""
    full = url + ("?" + urllib.parse.urlencode(params) if params else "")
    for attempt in range(4):
        try:
            with web.open(urllib.request.Request(full, headers=headers or {}), timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code in (400, 401, 403, 404):
                return None
            time.sleep(3 * (attempt + 1))        # busy: wait and try again
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def same_title(a, b):
    return len(norm_title(a)) >= 15 and norm_title(a) == norm_title(b)


def in_openalex(doi, title):
    mail = {"mailto": CONTACT_EMAIL} if CONTACT_EMAIL else {}
    if OPENALEX_API_KEY:
        mail["api_key"] = OPENALEX_API_KEY
    if doi:
        for work in (get(OPENALEX, {"filter": f"doi:{doi}", **mail}) or {}).get("results", []):
            return work.get("title"), work.get("publication_year"), clean_doi(work.get("doi"))
    if title:
        for work in (get(OPENALEX, {"search": title[:200], "per-page": 5, **mail}) or {}).get("results", []):
            if same_title(work.get("title"), title):
                return work.get("title"), work.get("publication_year"), clean_doi(work.get("doi"))
    return None


def in_crossref(doi, title):
    mail = {"mailto": CONTACT_EMAIL} if CONTACT_EMAIL else {}
    if doi:
        item = (get(f"{CROSSREF}/{urllib.parse.quote(doi)}", mail) or {}).get("message")
        if item:
            return (item.get("title") or [""])[0], (item.get("issued", {}).get("date-parts") or [[""]])[0][0], doi
    if title:
        for item in (get(CROSSREF, {"query.bibliographic": title[:200], "rows": 5, **mail}) or {}).get("message", {}).get("items", []):
            if same_title((item.get("title") or [""])[0], title):
                return item["title"][0], (item.get("issued", {}).get("date-parts") or [[""]])[0][0], clean_doi(item.get("DOI"))
    return None


def in_europe_pmc(doi, title):
    query = f'DOI:"{doi}"' if doi else f'TITLE:"{title[:200]}"'
    for item in (get(EUROPE_PMC, {"query": query, "format": "json", "pageSize": 5}) or {}).get("resultList", {}).get("result", []):
        if doi or same_title(item.get("title"), title):
            return item.get("title"), item.get("pubYear"), clean_doi(item.get("doi"))
    return None


def in_semantic_scholar(doi, title):
    if doi:
        item = get(SEMANTIC_SCHOLAR + f"DOI:{doi}", {"fields": "title,year,externalIds"})
    else:
        item = ((get(SEMANTIC_SCHOLAR + "search/match", {"query": title[:200], "fields": "title,year,externalIds"})
                 or {}).get("data") or [None])[0]
        item = item if item and same_title(item.get("title"), title) else None
    time.sleep(1.1)                                 # about one request a second without a key
    if item:
        return item.get("title"), item.get("year"), clean_doi((item.get("externalIds") or {}).get("DOI"))
    return None


def in_scopus(doi, title):
    if not ELSEVIER_API_KEY:
        return None
    query = f"DOI({doi})" if doi else f'TITLE("{title[:200]}")'
    answer = get(SCOPUS, {"query": query, "count": 5}, {"X-ELS-APIKey": ELSEVIER_API_KEY, "Accept": "application/json"})
    for item in (answer or {}).get("search-results", {}).get("entry", []):
        if "error" not in item and (doi or same_title(item.get("dc:title"), title)):
            return item.get("dc:title"), (item.get("prism:coverDate") or "")[:4], clean_doi(item.get("prism:doi"))
    return None


def scopus_status():
    """The Scopus line for main(): the key status and one test request. get() hides the HTTP status, so this
    request reads it itself. A refused connection (401 or 403) skips Scopus for the whole run."""
    global SCOPUS_SKIP
    if not ELSEVIER_API_KEY:
        return "Scopus: skipped (ELSEVIER_API_KEY not set); run again on the VPN to check the studies not found"
    query = urllib.parse.urlencode({"query": "DOI(10.1016/j.cell.2019.01.001)", "count": 1})
    request = urllib.request.Request(f"{SCOPUS}?{query}", headers={"X-ELS-APIKey": ELSEVIER_API_KEY, "Accept": "application/json"})
    try:
        with web.open(request, timeout=60) as response:
            if response.status == 200:
                return "Scopus: key set, connection accepted"
            reason = f"HTTP {response.status}"
    except urllib.error.HTTPError as error:
        if error.code in (401, 403):
            SCOPUS_SKIP = True
            return "Scopus: key set, but the connection was refused (check the UFMG VPN); skipped for this run"
        reason = f"HTTP {error.code}"
    except Exception as error:
        reason = str(getattr(error, "reason", "") or type(error).__name__)
    return f"Scopus: key set, but the test request failed ({reason})"


SOURCES = [("OpenAlex", in_openalex), ("Crossref", in_crossref), ("Europe PMC", in_europe_pmc),
           ("Semantic Scholar", in_semantic_scholar), ("Scopus", in_scopus)]


def verify(study, lookups):
    """Look for the study in each source in turn, by DOI and then by title; 'verified_in' names the
    first source that has it. Saved lookups are reused; a study not found is asked again."""
    key = study["doi"] or norm_title(study["title"])
    saved = lookups.get(key)
    if not (saved and saved.get("verified_in")):
        saved = {"verified_in": "", "tried": []}
        for name, look in SOURCES:
            if name == "Scopus" and SCOPUS_SKIP:
                continue
            found = None
            for doi, title in ((study["doi"], ""), ("", study["title"])):
                if doi or title:
                    found = found or look(doi, title)
            saved["tried"].append(name)
            if found:
                saved.update(verified_in=name, title=found[0] or "", year=found[1] or "", doi=found[2] or "")
                break
        lookups[key] = saved
    study["verified"] = "yes" if saved["verified_in"] else "no"
    study["verified_in"] = saved["verified_in"] or "not found in: " + ", ".join(saved["tried"])
    study["source_title"], study["source_year"], study["source_doi"] = saved.get("title", ""), saved.get("year", ""), saved.get("doi", "")


def index(rows):
    by_doi, by_title = {}, {}
    for row in rows:
        if row.get("doi"):
            by_doi.setdefault(clean_doi(row["doi"]), row)
        if len(norm_title(row.get("title"))) >= 20:
            by_title.setdefault(norm_title(row.get("title")), row)
    return by_doi, by_title


def find(study, indexed):
    by_doi, by_title = indexed
    for doi in (study.get("source_doi"), study["doi"]):
        if doi and doi in by_doi:
            return by_doi[doi]
    for title in (study.get("source_title"), study["title"]):
        if len(norm_title(title)) >= 20 and norm_title(title) in by_title:
            return by_title[norm_title(title)]
    return None


def where(study, topic, data):
    """Where the method put the study, and the reason it was lost."""
    decision = find(study, data["decisions"])
    if decision:
        status = decision["status"]
        study["in_method_as"] = {"kept": "core (both models kept it)",
                                 "to_review": "core (in doubt after the abstracts, settled on the full text)",
                                 "excluded": "dropped by both models",
                                 "audit": "dropped by both models (in your audit sample)"}.get(status, status)
        if status in ("kept", "to_review") and not find(study, data["core"]):
            study["in_method_as"] = ("left out of the core by the full-text screening (dropped or not retrieved)"
                                     if status == "to_review" else "left out of the core")
        study["key"] = decision.get("key", "")
        return
    foundation = find(study, data["foundations"])
    if foundation:
        study["in_method_as"] = "foundation (cited by two or more core papers)"
        study["foundation_rank"] = foundation["_rank"]
        return
    removed = find(study, data["removed"])
    if removed:
        study["in_method_as"] = f"removed as a non-paper ({removed.get('reason', '')})"
        return
    outside = find(study, data["outside"])
    if outside:
        study["in_method_as"] = f"outside the period ({outside.get('reason', '')})"
        return
    if find(study, data["searched"]):
        study["in_method_as"] = "returned by the search, but not in this topic's papers"
        return
    study["in_method_as"] = "not returned by the searches" if study["verified"] == "yes" else "not found in any source"


def ranks(study, data):
    row = find(study, data["ranking"])
    if not row:
        return
    for method in RANKINGS:
        study[f"top_percent_{method}"] = round(100 * float(row[f"rank_{method}"]) / data["core_size"], 1)


def main():
    csv.field_size_limit(10**9)
    os.makedirs(OUT_DIR, exist_ok=True)
    lookups = json.load(open(LOOKUPS, encoding="utf-8")) if os.path.exists(LOOKUPS) else {}
    print("OpenAlex key: " + ("set" if OPENALEX_API_KEY else "not set (OpenAlex refuses often without it)"), flush=True)
    print(scopus_status(), flush=True)
    summary = ["# Known-papers check", "",
               "Key studies named by Perplexity, Claude agents and Claude Research (the key-studies prompts), looked up in five databases and in the "
               "method's files. \"Top %\" is the share of the core ranked above the study (lower is better); "
               "the median is over the known studies in the core.", ""]
    for topic, prompt in PROMPTS.items():
        print(f"\n=== {topic}", flush=True)
        studies = {}
        for tool, label in ANSWERS:
            for path in sorted(glob.glob(os.path.join(glob.escape(KEY_STUDIES), glob.escape(prompt), f"{glob.escape(prompt)} - {glob.escape(label)} - *.md"))):
                for study in studies_in(path):
                    key = study["doi"] or norm_title(study["title"])
                    if key not in studies:
                        studies[key] = {**study, "named_by": tool}
                    elif tool not in studies[key]["named_by"].split("; "):
                        studies[key]["named_by"] += f"; {tool}"
        print(f"  {len(studies)} distinct studies; checking that each exists...", flush=True)
        for number, study in enumerate(studies.values(), 1):
            verify(study, lookups)
            if number % 10 == 0:
                print(f"    {number} of {len(studies)}...", flush=True)
        with open(LOOKUPS, "w", encoding="utf-8") as file:
            json.dump(lookups, file, indent=1)
        print("  reading the method's files...", flush=True)

        searched = [r for f in TOPIC_FILES[topic] for r in read_csv(f"1_search/{f}.csv")]
        outside = [r for r in read_csv("1_search/outside_period.csv") if r["search"] in TOPIC_FILES[topic]]
        foundations = read_csv(f"{LISTS_DIR}/{topic}/foundations.csv")
        for number, row in enumerate(foundations, 1):
            row["_rank"] = f"{number} of {len(foundations)}"
        ranking = read_csv(f"{LISTS_DIR}/ranking_comparison/{topic}.csv")
        data = {"decisions": index(read_csv(f"3_abstract_screening/{topic}_decisions.csv")),
                "foundations": index(foundations), "removed": index(read_csv(f"2_clean_and_filter/{topic}_removed.csv")),
                "outside": index(outside), "searched": index(searched), "ranking": index(ranking),
                "core_size": len(ranking), "core": index(read_csv(f"{LISTS_DIR}/{topic}/core.csv"))}
        for study in studies.values():
            where(study, topic, data)
            ranks(study, data)

        rows = sorted(studies.values(), key=lambda s: (s["in_method_as"], s["title"]))
        columns = ["named_by", "verified", "verified_in", "in_method_as", "foundation_rank", "title", "year", "doi",
                   "source_title", "source_year", "source_doi"] + \
                  [f"top_percent_{m}" for m in RANKINGS] + ["key"]
        with open(os.path.join(OUT_DIR, f"{topic}.csv"), "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

        real = [s for s in rows if s["verified"] == "yes"]
        named = lambda s: s["named_by"].split("; ")
        both = [s for s in real if len(named(s)) > 1]
        counts = {}
        for s in real:
            label = re.sub(r" \(.*", "", s["in_method_as"]) if s["in_method_as"].startswith(("removed", "outside")) else s["in_method_as"]
            counts[label] = counts.get(label, 0) + 1
        found = sum(v for k, v in counts.items() if k.startswith(("core", "foundation")))
        summary += [f"## {topic}", "",
                    f"- Studies named: {len(rows)} ("
                    + ", ".join(f"{t} {sum(t in named(s) for s in rows)}" for t in TOOLS)
                    + f", by more than one tool {sum(len(named(s)) > 1 for s in rows)}); "
                    f"found in a database: {len(real)}; not found in any: {len(rows) - len(real)}.",
                    f"- **Found by the method (core or foundations): {found} of {len(real)}**; "
                    f"of those named by more than one tool: {sum(s['in_method_as'].startswith(('core', 'foundation')) for s in both)} of {len(both)}.", ""]
        summary += [f"  - {label}: {count}" for label, count in sorted(counts.items(), key=lambda x: -x[1])] + [""]
        in_core = [s for s in real if s.get("top_percent_citations") not in (None, "")]
        if in_core:
            summary.append(f"- Rankings, median top % of the {len(in_core)} known studies in the core:")
            for method in RANKINGS:
                summary.append(f"  - {method}: {statistics.median(s[f'top_percent_{method}'] for s in in_core):.0f}%")
            summary.append("")
        print(f"  found by the method: {found} of {len(real)} (written to {OUT_DIR}/{topic}.csv)")
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as file:
        file.write("\n".join(summary) + "\n")
    print(f"\nSummary in {OUT_DIR}/summary.md")


if __name__ == "__main__":
    main()
