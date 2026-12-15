# Name in the author's project: ~/glp1_local/open_models_30nov/scripts/finalize_L.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""finalize_L.py POD MODELDIR : raw answers of Task L -> labels/MODELDIR/extraction.csv and themes.csv in the original formats
(same columns as 5_characterization/extraction/extraction.csv and themes.csv). Keeps the last ok record of each paper."""
import csv, glob, json, os, sys
B = os.path.expanduser("~/glp1_local/open_models_30nov"); pod, mdir = sys.argv[1:3]
spec = json.load(open(f"{B}/inputs/l_spec.json")); F = spec["FIELDS"]; LISTS = spec["LISTS"]
recs = {}
for f in sorted(glob.glob(f"{B}/runs/{pod}/full/out/raw_L_share*.jsonl")):
    for l in open(f):
        r = json.loads(l)
        if r.get("ok"): recs[r["id"]] = r
keys = [json.loads(l)["key"] for l in open(f"{B}/inputs/labels_inputs.jsonl")]
os.makedirs(f"{B}/labels/{mdir}", exist_ok=True)
cols = ["key", "title", "year", "doi", "text_characters", "seconds", "prompt_tokens"] + F + ["themes_first_pass"]
ext, th = [], []
for k in keys:
    r = recs.get(k)
    if not r: continue
    a = r["stage1"]["answer"]
    row = {"key": k, "title": r["title"], "year": r["year"], "doi": r["doi"], "text_characters": r["text_characters"], "seconds": r["seconds"],
           "prompt_tokens": r["stage1"]["log"][-1]["prompt_tokens"]}
    row.update({f: "; ".join(dict.fromkeys(i.strip() for i in a[f] if i.strip())) if isinstance(a[f], list) else a[f] for f in F})
    row["themes_first_pass"] = row["themes"]; row["themes"] = "; ".join(r["stage2"]["themes"])
    ext.append(row); th.append({"key": k, "title": r["title"], "themes": row["themes"]})
with open(f"{B}/labels/{mdir}/extraction.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(ext)
with open(f"{B}/labels/{mdir}/themes.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["key", "title", "themes"]); w.writeheader(); w.writerows(th)
print(mdir, "papers written:", len(ext), "of", len(keys))
