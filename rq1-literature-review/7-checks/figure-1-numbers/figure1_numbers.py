"""The numbers of Figure 1 (the review flow), computed from the public files of this folder.

Written for the public repository from the author's 8_checks/make_flow_diagram.py, without the drawing:
Figure 1 itself was drawn by hand from these numbers, and its TikZ code is in the report's source.
Run from the repository root: python rq1-literature-review/7-checks/figure-1-numbers/figure1_numbers.py
(it compares its numbers with 7-checks/figure-1-numbers/figure1_numbers.csv; add --write to rewrite that file)
It stops if a step does not add up, and writes 7-checks/figure-1-numbers/figure1_numbers.csv.
"""
import collections, csv, os, sys

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT = ARGS[0] if ARGS else "rq1-literature-review"
TOPIC = "glp1_on_social_media"


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


rows = []
def box(label, number, source):
    rows.append({"box": label, "number": number, "source": source})


# Search
src = f"1-search/{TOPIC}.csv"
by_db = collections.Counter(d.strip() for r in read(src) for d in r["found_by"].split(";") if d.strip())
box("Records found", sum(by_db.values()), src + " (one count per database that returned the record)")
for db, k in by_db.most_common():
    box(f"Records found: {db}", k, src)

# Cleaning
c2 = next(r for r in read("2-clean-and-filter/counts.csv") if r["topic"] == TOPIC)
distinct, papers = int(c2["records"]), int(c2["papers"])
removed = read(f"2-clean-and-filter/{TOPIC}_removed.csv")
assert distinct - len(removed) == papers, "step 2 does not add up"
box("Removed: duplicates", sum(by_db.values()) - distinct, "found minus 2-clean-and-filter/counts.csv records")
box("Removed: not research papers", len(removed), f"2-clean-and-filter/{TOPIC}_removed.csv")
box("Removed: film-streaming pages", sum(r["reason"] == "spam title" for r in removed), "same file, reason 'spam title'")
box("Removed: conference abstracts", sum(r["reason"].startswith("conference abstract") for r in removed), "same file")
box("Removed: retracted", sum("retract" in r["reason"] for r in removed), "same file")

# Abstract screening
c3 = next(r for r in read("3-abstract-screening/results/counts.csv") if r["topic"] == TOPIC)
screened, inc, doubt, exc = (int(c3[k]) for k in ("screened_on_abstract", "included_on_abstract", "in_doubt", "excluded_on_abstract"))
assert screened == papers and inc + doubt + exc == screened, "step 3 does not add up"
box("Screened on title and abstract", screened, "3-abstract-screening/results/counts.csv")
box("Included on the abstract (both models)", inc, "same file")
box("In doubt", doubt, "same file")
box("Excluded on the abstract (both models)", exc, "same file")
box("Excluded and audited by the author", int(c3["audited_exclusions"]), "same file")

# Full-text screening
ft = read("4-full-text-screening/3-screening/papers_in_doubt.csv")
assert len(ft) == doubt, "step 4 does not hold the papers in doubt"
out = collections.Counter(r["outcome"] for r in ft)
read_ft = sum(r["full_text_read"] == "yes" for r in ft)
assert out["not_retrieved"] + read_ft == doubt and out["included_on_full_text"] + out["excluded_on_full_text"] == read_ft, "step 4 does not add up"
box("Not retrieved", out["not_retrieved"], "4-full-text-screening/3-screening/papers_in_doubt.csv")
box("Full texts read", read_ft, "same file")
box("Excluded on the full text", out["excluded_on_full_text"], "same file")
box("Included on the full text", out["included_on_full_text"], "same file")
selected = read("4-full-text-screening/3-screening/selected_papers.csv")
assert len(selected) == inc + out["included_on_full_text"], "the selected papers do not add up"
box("Selected", len(selected), "4-full-text-screening/3-screening/selected_papers.csv")

# Removed on reading, and the core
rem = [r for r in read("6-author-review/removed_papers.csv") if r["removed_from"] == "the core"]
core = read("6-author-review/core_papers.csv")
assert len(selected) - len(rem) == len(core), "the core does not add up"
box("Removed on reading", len(rem), "6-author-review/removed_papers.csv")
for kind, k in collections.Counter(r["kind"] for r in rem).most_common():
    box(f"Removed on reading: {kind}", k, "same file")
box("Core", len(core), "6-author-review/core_papers.csv")
box("Core papers with a full text", sum(r["has_full_text"] == "yes" for r in core), "same file")
for name in ("reddit", "google_trends"):
    box(f"Reading set: {name}", len(read(f"5-describing-the-core/1-filling-the-form/reading_set_{name}.csv")),
        f"5-describing-the-core/1-filling-the-form/reading_set_{name}.csv")

path = os.path.join(ROOT, "7-checks/figure-1-numbers/figure1_numbers.csv")
for r in rows:
    print(f"{r['number']:>7}  {r['box']}")
if "--write" in sys.argv:          # writes the saved file; without it, the script only compares
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["box", "number", "source"])
        w.writeheader()
        w.writerows(rows)
else:
    saved = {r["box"]: r["number"] for r in csv.DictReader(open(path, encoding="utf-8"))}
    diff = [r["box"] for r in rows if str(r["number"]) != saved.get(r["box"])]
    print("Same as the saved figure1_numbers.csv." if not diff and len(saved) == len(rows) else f"Different from the saved file: {diff}")
