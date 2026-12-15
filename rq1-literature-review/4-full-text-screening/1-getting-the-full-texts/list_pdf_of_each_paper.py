# Name in the author's project: RQ1 - Literature review/4_full_text_screening/get_full_texts/audit_downloads.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
audit_downloads.py - check step 1 of the full-text tie-break: for each of the 268 "to review" papers,
is there a PDF, is it a real PDF of that paper, and if not, what is the written reason?
Writes files_check.csv (one row per paper) and prints a summary and the problems found.
Run: ~/.venvs/glp1_clusters/bin/python 4_full_text_screening/get_full_texts/audit_downloads.py   (from the review folder)
"""
import csv
import logging
import os
import re

from pypdf import PdfReader

logging.disable(logging.CRITICAL)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PRIVATE = os.path.join(ROOT, "4_full_text_screening", "private_do_not_publish")
PDFS = [os.path.join(PRIVATE, "pdfs")]   # the one store of the GLP-1 PDFs
# whole documents that are themselves the paper (theses): long but not volumes of several papers
KEEP_WHOLE = ("Khessar_2025", "Kollanyi_2014", "Godbole_2016")
STOP = set("the of and a an in on for to with from by at as is are how what why does do its their into or".split())


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm(s):
    return re.sub(r"\W+", " ", (s or "").lower()).strip()


def find_file(name):
    for d in PDFS:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return ""


def check(path, title):
    """(size, pages, pdf_ok, share of title words on the first 3 pages)"""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        ok = f.read(4) == b"%PDF"
    pages, share = 0, -1
    try:
        reader = PdfReader(path)
        pages = len(reader.pages)
        text = norm(" ".join((reader.pages[i].extract_text() or "") for i in range(min(3, pages))))
        words = [w for w in norm(title).split() if w not in STOP and len(w) > 2]
        share = round(sum(w in text for w in words) / len(words), 2) if words else -1
    except Exception:
        pages = -1
    return size, pages, ok, share


def main():
    ledger = read(os.path.join(HERE, "full_text_search_record.csv"))
    reasons = {}
    for r in read(os.path.join(HERE, "why_not_retrieved.csv")):
        reasons[r["doi"].strip().lower()] = r["reason"]
    found = {norm(r["record_title"]) + "|" + r["record_year"]: r for r in read(os.path.join(HERE, "discovered_info.csv"))}
    rows, used = [], set()
    for r in ledger:
        title, year, doi = r["title"], r["year"], r["doi"].strip().lower()
        d = found.get(norm(title) + "|" + year)
        name = r["file_name"]
        path = find_file(name)
        via = "doi file name"
        if not path and d and d["file_name"] and not d["file_name"].startswith("partial"):
            name, path, via = d["file_name"], find_file(d["file_name"]), "discovered_info"
        row = {"title": title[:90], "year": year, "doi": doi, "your_decision": r["your_decision"], "file": name if path else "",
               "where": os.path.relpath(os.path.dirname(path), ROOT) if path else "", "found_by": via if path else "",
               "size_kb": "", "pages": "", "pdf_ok": "", "title_words_on_p1_3": "", "why_no_file": "", "flag": "", "text_source": ""}
        if path:
            used.add(os.path.abspath(path))
            size, pages, ok, share = check(path, title)
            row.update(size_kb=size // 1024, pages=pages, pdf_ok=ok, title_words_on_p1_3=share)
            flags = []
            if not ok:
                flags.append("not a PDF")
            if size < 30000:
                flags.append("tiny file")
            if 0 <= share < 0.5:
                flags.append("title words mostly absent (check by eye)")
            if pages == -1:
                flags.append("unreadable")
            if pages and pages > 100 and not name.startswith(KEEP_WHOLE):
                flags.append("whole volume, extract pages")
            if os.path.exists(os.path.join(PRIVATE, "ocr_text", os.path.splitext(name)[0] + ".txt")):
                row["text_source"] = "OCR sidecar ocr_text/" + os.path.splitext(name)[0] + ".txt"
            else:
                row["text_source"] = "PDF text layer"
            row["flag"] = "; ".join(flags)
        else:
            why = ""
            if d:
                why = f"[{d['result']}] {d['notes']}".strip()
            elif doi in reasons:
                why = reasons[doi]
            elif r["reason"]:
                why = "(first script only) " + r["reason"]
            wt = os.path.join(PRIVATE, "web_text", re.sub(r"[^A-Za-z0-9._-]+", "_", doi) + ".txt")
            if doi and os.path.exists(wt):
                row.update(file="web_text/" + os.path.basename(wt), where="4_full_text_screening/private_do_not_publish/web_text", found_by="full text as .txt (no PDF)",
                           text_source="text file", pdf_ok="n/a")
                rows.append(row)
                continue
            row["why_no_file"] = why
            if not why:
                row["flag"] = "NO FILE AND NO REASON"
            elif why.startswith("(first script only)"):
                row["flag"] = "reason only from the first script"
        rows.append(row)
    cols = list(rows[0].keys())
    with open(os.path.join(HERE, "files_check.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    have = [r for r in rows if r["file"]]
    print(f"{len(rows)} papers; {len(have)} with a PDF; {len(rows) - len(have)} without")
    print("without a PDF and no reason:", sum(r["flag"] == "NO FILE AND NO REASON" for r in rows))
    print("reason only from the first script:", sum(r["flag"].startswith("reason only") for r in rows))
    for r in have:
        if r["flag"]:
            print("FLAG", r["flag"], "|", r["file"][:60], "|", r["pages"], "pages |", r["title_words_on_p1_3"])
    own = os.path.join(PRIVATE, "pdfs")
    orphans = [f for f in os.listdir(own) if os.path.abspath(os.path.join(own, f)) not in used]
    print("files in pdfs/ not matched to a paper:", len(orphans))
    for f in orphans:
        print("  ORPHAN", f)
    titles = {}
    for r in rows:
        titles.setdefault(norm(r["title"]) + r["year"], []).append(r)
    for k, v in titles.items():
        if len(v) > 1:
            print("DUPLICATE RECORD", v[0]["title"][:60], v[0]["year"], len(v))


if __name__ == "__main__":
    main()
