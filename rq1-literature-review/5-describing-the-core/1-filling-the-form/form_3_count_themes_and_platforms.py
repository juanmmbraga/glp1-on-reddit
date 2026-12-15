# Name in the author's project: RQ1 - Literature review/5_characterization/extraction/gemma4_31b/count_labels.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""Counts of themes and platforms over the 124 keys. usage: count_labels.py extraction.csv themes.csv"""
import csv, json, sys, collections
csv.field_size_limit(10**9)
KEYS=[json.loads(l)["key"] for l in open("~/glp1_local/open_models_30nov/inputs/labels_inputs.jsonl")]
def load(p): return {r["key"]:r for r in csv.DictReader(open(p,encoding="utf-8-sig"))}
MERGE = {"tiktok": "TikTok", "tik tok": "TikTok", "twitter": "X/Twitter", "x": "X/Twitter", "x (twitter)": "X/Twitter",
         "google": "Google Trends", "google trends": "Google Trends", "youtube": "YouTube", "reddit": "Reddit",
         "instagram": "Instagram", "facebook": "Facebook"}   # as in 5_characterization/extraction/summarize.py (items())
def split(value):
    out = []
    for item in (value or "").split("; "):
        item = item.strip()
        if item and item.lower() not in ("not stated", "none", "[]"):
            out.append(MERGE.get(item.lower(), item.lower() if item[:1].islower() or item.lower() in MERGE.values() else item))
    return list(dict.fromkeys(out))
if __name__=="__main__":
    ext=load(sys.argv[1]); th=load(sys.argv[2])
    ct=collections.Counter(t for k in KEYS if k in th for t in split(th[k]["themes"]))
    cp=collections.Counter(t for k in KEYS if k in ext for t in split(ext[k]["platforms"]))
    print(len(KEYS)); print(ct.most_common()); print(cp.most_common())
