# Name in the author's project: RQ1 - Literature review/5_characterization/make_core_map_final.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""make_core_map_final.py (30 Nov 2026): the map of the core redone for the papers that remained after the sets were read.

The map of Appendix C was made on the 137 core papers with a full text (15 Nov 2026). Reading the sets removed 13 of them
(7_human_review/*/exclusions.csv, removed_from 'core'). This script keeps the same model and rules and redoes the map on
the 124 that remain: the stored Qwen3-Embedding 4B vectors of the full texts (~/glp1_local/compare/emb_qwen3-embedding_4b_full_text.npy,
rows in the order of own_groups.json['papers']), Ward groups with the number chosen by the same stability rule
(compare_embeddings.choose_k over 4 to 20 groups), and t-SNE (cosine, perplexity 30, PCA start, seed 0). No model is run.

Writes ~/glp1_local/new_models/page_data_glp1_final.json and ~/glp1_local/compare/own_groups_final.json, which
make_map_figure.py reads when MAP_FINAL=1, and prints the numbers Appendix C quotes (groups, silhouette, neighbours kept).

Usage (from the review folder): ~/.venvs/glp1_clusters/bin/python 5_characterization/make_core_map_final.py
"""
import csv, glob, importlib.util, json, os
import numpy as np
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ce", os.path.join(HERE, "compare_embeddings.py"))
ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
MODEL, INPUT = "qwen3-embedding:4b", "full text"
LOCAL = os.path.expanduser("~/glp1_local")
own = json.load(open(f"{LOCAL}/compare/own_groups.json"))
keys = own["papers"]
X_all = np.load(f"{LOCAL}/compare/emb_qwen3-embedding_4b_full_text.npy")
assert len(X_all) == len(keys) == 137
old = np.array(own[f"{MODEL}|{INPUT}"])

removed = set()
for f in glob.glob("7_human_review/*/exclusions.csv"):
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        if r["removed_from"] == "core":
            removed.add(r["doi"] or r["title"])
keep = [i for i, k in enumerate(keys) if k not in removed]
print(f"{len(keys)} papers on the old map, {len(keys) - len(keep)} removed when the sets were read, {len(keep)} kept")

# check: the old numbers are reproduced
print(f"old map: {old.max()} groups, silhouette {silhouette_score(X_all, old, metric='cosine'):.3f}")

X = X_all[keep]
stab = {k: ce.stability(X, k) for k in range(4, 21)}
k = ce.choose_k(stab)
groups = ce.cut(X, k)
sil = silhouette_score(X, groups, metric="cosine")
Y = TSNE(2, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(X)
kept = trustworthiness(X, Y, n_neighbors=10, metric="cosine")
print(f"new map: {len(keep)} papers, {k} groups, silhouette {sil:.3f}, t-SNE keeps {kept:.0%} of the 10 nearest neighbours")

# the page data that make_map_figure.py needs: titles, the model's own groups and positions, the platform colouring
page = json.load(open(f"{LOCAL}/new_models/page_data_glp1.json"))
m = next(x for x in page["models"] if x["name"] == MODEL and x["sub"] == INPUT)
plat = next(c for c in page["colorings"] if c["label"] == "Platform")
Yc = Y - Y.mean(axis=0); Yc = Yc / np.abs(Yc).max()
new_page = {"titles": [page["titles"][i] for i in keep],
            "colorings": [{"label": "Platform", "cats": plat["cats"], "idx": [plat["idx"][i] for i in keep]}],
            "models": [{"name": MODEL, "sub": INPUT, "og": [int(g) for g in groups], "xy": np.round(Yc, 4).tolist()}],
            "_note": f"30 Nov 2026: {len(keep)} papers after the reading; {k} groups; silhouette {sil:.3f}; t-SNE keeps {kept:.0%}"}
json.dump(new_page, open(f"{LOCAL}/new_models/page_data_glp1_final.json", "w"))
json.dump({"papers": [keys[i] for i in keep], f"{MODEL}|{INPUT}": [int(g) for g in groups]}, open(f"{LOCAL}/compare/own_groups_final.json", "w"))
print("wrote page_data_glp1_final.json and own_groups_final.json")
