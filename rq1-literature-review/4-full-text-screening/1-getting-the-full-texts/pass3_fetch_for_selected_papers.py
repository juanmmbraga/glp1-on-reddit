# Name in the author's project: RQ1 - Literature review/4_full_text_screening/get_full_texts/fetch_core_without_text.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
fetch_core_without_text.py - open full texts for the GLP-1 core papers that have none (12 Nov 2026).

fetch_open_pdfs.py looked only for the papers in doubt after the abstracts (step 4). The papers that entered the
core on their abstract were never searched by it, and the sources added on 7 Nov 2026 (CORE, DOAJ, Web of Science)
brought new ones. Their full text is not needed for the selection (they are in the core already); it feeds the
extraction table and the reading sets of stage 5 (a paper without a text has no row, so it is in no reading set).

Which papers: 7_human_review/no_full_text/final_set.csv (the core papers without a full text, minus the removals
proposed in that folder).
How: the same steps as fetch_open_pdfs.py (its functions are reused: OpenAlex links and locations, Europe PMC,
Unpaywall when CONTACT_EMAIL is set, Semantic Scholar; a title lookup in OpenAlex for papers without a DOI), plus
the record's own address when it points to a PDF or a repository page (CORE, DiVA, university repositories).
A file counts only if its first bytes are %PDF; the author then checks that it is the right paper (title on page 1)
with the usual validation. Nothing is downloaded twice; safe to stop and rerun.

Writes:
  4_full_text_screening/private_do_not_publish/pdfs/<doi or title with non-letters as _>.pdf
  4_full_text_screening/get_full_texts/core_without_text_record.csv   one row per paper: result, source, reason

Usage (from the review folder; keys stay in your terminal):
  ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/get_full_texts/fetch_core_without_text.py --dry
  ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/get_full_texts/fetch_core_without_text.py
"""
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_open_pdfs as f    # noqa: E402  (reused: read_csv, write_csv, clean_doi, file_name, download, title_lookup, candidate_urls)

LIST = "7_human_review/no_full_text/final_set.csv"
RECORD = f"{f.HERE}/core_without_text_record.csv"
COLUMNS = ["file_name", "doi", "title", "year", "access", "result", "source", "reason", "doi_found_by_title"]


def main():
    csv.field_size_limit(10**9)
    dry = "--dry" in sys.argv
    by_doi, by_title = {}, {}
    for p in f.read_csv("2_clean_and_filter/glp1_on_social_media_papers.csv"):
        doi = f.clean_doi(p["doi"])
        (by_doi.__setitem__(doi, p) if doi else by_title.__setitem__(p["title"], p))
    todo = []
    for row in f.read_csv(LIST):            # column "doi" holds the DOI, or the title when there is none
        ident = row["doi"].strip()
        paper = by_doi.get(f.clean_doi(ident)) if ident.startswith("10.") else by_title.get(ident)
        if paper is None:
            print("not found in 2_clean_and_filter, skipped:", ident[:80])
            continue
        todo.append(paper)
    have = set(os.listdir(f.OUT))
    names = [f.file_name(f.clean_doi(p["doi"]), p["title"]) for p in todo]
    print(f"{len(todo)} core papers without a full text; {sum(n in have for n in names)} already have a file; "
          f"{sum(1 for p in todo if not f.clean_doi(p['doi']))} without a DOI; Unpaywall {'on' if f.EMAIL else 'off (no CONTACT_EMAIL)'}")
    if dry:
        return
    ledger = []
    for number, paper in enumerate(todo, 1):
        doi = f.clean_doi(paper["doi"])
        name = f.file_name(doi, paper["title"])
        path = os.path.join(f.OUT, name)
        row = {"file_name": name, "doi": doi, "title": paper["title"], "year": paper["year"],
               "access": paper.get("access", ""), "result": "", "source": "", "reason": ""}
        if name in have:
            row.update(result="already_have", source="earlier")
        else:
            work = None
            if not doi:
                work = f.title_lookup(paper)
                time.sleep(0.5)
                if work and work.get("doi"):
                    row["doi_found_by_title"] = f.clean_doi(work["doi"])
            pairs = f.candidate_urls(paper, work)
            url = paper.get("url") or ""
            if url and "openalex.org" not in url and url not in {u for _, u in pairs}:
                pairs.append(("record address", url))
            problems = []
            for source, link in pairs:
                problem = f.download(link, path)
                if not problem:
                    row.update(result="downloaded", source=source)
                    break
                problems.append(f"{source}: {problem}")
                time.sleep(1)
            else:
                row.update(result="not_open", reason="; ".join(problems) if problems else "no open link found")
        ledger.append(row)
        f.write_csv(RECORD, ledger, COLUMNS)
        print(f"{number} of {len(todo)}: {row['result']:13} {row['source'] or row['reason'][:60]} | {paper['title'][:60]}", flush=True)
    got = sum(r["result"] == "downloaded" for r in ledger)
    print(f"\nDownloaded {got}; already had {sum(r['result'] == 'already_have' for r in ledger)}; "
          f"still without a file {sum(r['result'] == 'not_open' for r in ledger)}. Record: {RECORD}")


if __name__ == "__main__":
    main()
