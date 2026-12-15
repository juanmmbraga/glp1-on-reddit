# Name in the author's project: RQ1 - Literature review/4_full_text_screening/get_full_texts/label_how_obtained.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
label_how_obtained.py - fills the column `how_obtained` of a full_text_search_record.csv: how the PDF of each paper was obtained.

  script                    downloaded by the script from an open link (OpenAlex, Europe PMC, Unpaywall, Semantic Scholar)
  hand, open access         downloaded by hand with no login (no university or CAPES access)
  hand, closed access       downloaded by hand with a login (CAPES / UFMG access)
  hand, access not recorded downloaded by hand, but the record does not say with or without login (GLP-1 topic, earlier passes)
  already had               the PDF was already in the project (the reading-list PDFs of step 6)
  not downloaded            no PDF

The label says HOW the file was obtained, not the paper's licence: a paper OpenAlex calls closed can still come without login.
The column `access` (OpenAlex's view of the paper) is separate. Rules, from the record's own columns:
  result downloaded_by_hand           -> hand, open access (access_route says "no login"); hand, closed access if it says "login"
  result downloaded, source "browser, no login..." -> hand, open access
  result downloaded                   -> script
  result already_have                 -> already had
  result not_open and the PDF exists  -> hand, access not recorded (the record was never updated after the browser passes)
  result not_open and no PDF          -> not downloaded
Usage (from the review folder): python3 4_full_text_screening/get_full_texts/label_how_obtained.py glp1_on_social_media | mental_health_and_addiction
"""
import csv, os, sys
csv.field_size_limit(10**9)
LABELS = ("script", "hand, open access", "hand, closed access", "hand, access not recorded", "already had", "not downloaded")


def label(row, has_pdf):
    res, route, src = row.get("result", ""), row.get("access_route", ""), row.get("source", "")
    if res == "downloaded_by_hand":
        return "hand, closed access" if "login" in route and "no login" not in route else "hand, open access"
    if res == "downloaded":
        return "hand, open access" if src.startswith("browser, no login") else "script"
    if res == "already_have":
        return "already had"
    return "hand, access not recorded" if has_pdf else "not downloaded"


def has_pdf_factory(topic, here):
    if topic == "glp1_on_social_media":
        found = {}
        for x in csv.DictReader(open(f"{here}/files_check.csv", encoding="utf-8-sig")):
            if x["doi"] and x["file"]:
                found[x["doi"].lower()] = bool(x["where"]) and (os.path.exists(os.path.join(x["where"], x["file"])) or os.path.exists(os.path.join(os.path.dirname(x["where"]), x["file"])))   # web texts: file names start with web_text/
        return lambda r: found.get(r["doi"].lower(), False)
    store = os.path.expanduser(f"~/glp1_local/pdfs_{topic}/")
    return lambda r: os.path.exists(store + r["file_name"])


def apply(path, topic, here):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    cols = list(rows[0].keys())
    if "how_obtained" not in cols:
        cols.append("how_obtained")
    has = has_pdf_factory(topic, here)
    for r in rows:
        r["how_obtained"] = label(r, has(r))
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    import collections
    return collections.Counter(r["how_obtained"] for r in rows)


if __name__ == "__main__":
    topic = sys.argv[1]
    here = "4_full_text_screening/get_full_texts"
    path = f"{here}/full_text_search_record.csv" if topic == "glp1_on_social_media" else f"{here}/{topic}_kept_at_abstract/full_text_search_record.csv"
    c = apply(path, topic, here)
    print(topic, len(sum(([0] * v for v in c.values()), [])), dict(c))
