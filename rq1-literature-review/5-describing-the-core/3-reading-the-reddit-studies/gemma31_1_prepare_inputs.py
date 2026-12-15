# Name in the author's project: ~/glp1_local/open_models_30nov/scripts/prep_inputs.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""Builds the inputs for the open-model rerun (30 Nov 2026), on the Mac, with no model.
labels_inputs.jsonl: the 124 core papers with a full text that remain in the final core (140), with the same text as extract.py
  sends (first 28,000 + ' [...] ' + last 12,000 characters when longer than 40,000) and the abstract that themes.py uses.
cards_inputs.jsonl: the 26 Reddit studies with their texts with [[page N]] markers (POC 2 - not shared/RQ1 reading cards/text)."""
import csv, glob, hashlib, importlib.util, json, os, sys
R = "<project>/RQ1 - Literature review"
NS = "<project> - not shared/RQ1 reading cards"
OUT = os.path.expanduser("~/glp1_local/open_models_30nov/inputs")
os.chdir(R); csv.field_size_limit(10**9)
spec = importlib.util.spec_from_file_location("ft", "exploration/glp1_embedding_clusters/cluster_fulltext.py")
ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)
LOCAL = os.path.expanduser("~/glp1_local"); PDFS = os.path.join(LOCAL, "pdfs") if os.path.isdir(os.path.join(LOCAL, "pdfs")) else ft.PDFS
rd = lambda p: list(csv.DictReader(open(p, encoding="utf-8-sig")))
removed = {(r["doi"] or r["title"]) for f in glob.glob("7_human_review/*/exclusions.csv") for r in rd(f) if r["removed_from"] == "core"}
ext = {r["key"]: r for r in rd("5_characterization/extraction/extraction.csv")}
papers = {}
for p in rd("2_clean_and_filter/glp1_on_social_media_papers.csv"): papers.setdefault(p["doi"] or p["title"], p)
core = [r for r in ft.read_csv(ft.CORE)]
n = 0
with open(f"{OUT}/labels_inputs.jsonl", "w") as f:
    for p in sorted(core, key=lambda p: hashlib.sha1(ft.key(p).encode()).hexdigest()):
        k = ft.key(p)
        if k in removed or k not in ext: continue
        path = os.path.join(PDFS, ft.file_name(p))
        if not os.path.exists(path): continue
        text = ft.body_text(path)
        ab = papers.get(k, {}).get("abstract", "")
        if len(text) < ft.MIN_TEXT: text = ab
        tin = text[:28000] + " [...] " + text[-12000:] if len(text) > 40000 else text
        f.write(json.dumps({"key": k, "title": p["title"], "year": p["year"], "doi": p["doi"], "text_characters": len(text),
                            "text": tin, "abstract": (ab or "")[:3000]}) + "\n"); n += 1
print("labels inputs:", n)
ids = [f"R{i:02d}" for i in list(range(1, 7)) + list(range(8, 13)) + list(range(14, 28))] + ["R34"]
pp = {r["id"]: r for r in rd(f"{NS}/papers.csv")}
with open(f"{OUT}/cards_inputs.jsonl", "w") as f:
    for i in ids:
        t = open(f"{NS}/text/{i}.txt").read()
        f.write(json.dumps({"id": i, "title": pp[i]["title"], "doi_or_title": pp[i]["doi_or_title"], "text": t}) + "\n")
print("cards inputs:", len(ids))
