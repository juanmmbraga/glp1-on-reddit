# Name in the author's project: RQ1 - Literature review/5_characterization/new_models/build_maps.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
build_maps.py - builds the two map pages, one per topic, from one shared template (rerun it when a new result arrives):

  ../glp1_on_social_media/GLP-1 maps.html                  135 core papers, all embedding options of comparison.md
  ../mental_health_and_addiction/Mental health maps.html   1,043 papers, every model against the Qwen3 4B reference

Both pages use ../templates/maps_template.html, so they look and behave the same: a strip with every map's score, one small map
per option (a gold tag with the score; ordered by it), the large map in a side panel on click, a 3D view, the same
"colour by" and "find" controls, and the same hover (the paper is marked in every map). Each page is one file with no
outside resources, so it works offline. No option is marked as chosen. Titles and labels only (no abstracts).

GLP-1: t-SNE 2D aligned to the best-scoring option (Procrustes), t-SNE 3D and PCA 3D, each option's own groups (Ward, same
rule as compare_embeddings.py). The score is the one of comparison.md (Spearman between embedding similarity and label
overlap); a filled dot in the strip means the 95% interval of its difference from qwen3 4B (full text) includes zero.
Mental health: no labels exist for this topic, so the tag shows the agreement with the Qwen3 4B reference (mean overlap of
the 10 nearest neighbours), not an accuracy; every model is shown with the reference's groups and with its own 5 groups.

The computed data are saved in ~/glp1_local/new_models/page_data_<topic>.json; with "cached" the page is rebuilt from them
(for changes to the template only, no t-SNE).

Usage (from the review folder):  ~/.venvs/glp1_clusters/bin/python 5_characterization/new_models/build_maps.py [glp1] [mh] [cached]
"""
import csv, glob, importlib.util, json, os, re, sys

import numpy as np
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

HERE = os.path.dirname(os.path.abspath(__file__)); PARENT = os.path.dirname(HERE)
BUSCA = os.path.dirname(PARENT); os.chdir(BUSCA)
WHICH = [a for a in sys.argv[1:] if a in ("glp1", "mh")] or ["glp1", "mh"]
CACHED = "cached" in sys.argv
sys.argv = sys.argv[:1]
LOCAL = os.path.expanduser("~/glp1_local/new_models")
MH = os.path.join(PARENT, "mental_health_and_addiction")
TEMPLATE = os.path.join(PARENT, "templates", "maps_template.html")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


ce = load("ce", os.path.join(PARENT, "compare_embeddings.py"))
ft = ce.ft
csv.field_size_limit(10**9)


def unit(Y, decimals=3):
    """centred and scaled so that the largest coordinate is 1 (the template draws in [-1, 1])"""
    Y = np.asarray(Y, dtype=float); Y = Y - Y.mean(axis=0)
    return np.round(Y / np.abs(Y).max(), decimals).tolist()


def write_page(title, note, cfg, out):
    html = open(TEMPLATE, encoding="utf-8").read()
    data = json.dumps(cfg, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("__TITLE__", title).replace("__NOTE__", note).replace("__DATA__", data)
    open(out, "w", encoding="utf-8").write(html)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.2f} MB)", flush=True)


def cached(name, build):
    path = os.path.join(LOCAL, f"page_data_{name}.json")
    if CACHED and os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    cfg = build()
    json.dump(cfg, open(path, "w", encoding="utf-8"), ensure_ascii=False)
    return cfg


# ---------------------------------------------------------------- GLP-1
NEW = {   # label on the pages -> name in results.json
    "Harrier-OSS 0.6B (new, Mar 2026)": "harrier-oss-v1-0.6b",
    "Harrier-OSS 270M (new, Mar 2026)": "harrier-oss-v1-270m",
    "Jina v5 Small, clustering adapter (new, Feb 2026)": "jina-v5-text-small clustering",
    "Jina v5 Small, text-matching adapter (new, Feb 2026)": "jina-v5-text-small text-matching",
    "F2LLM-v2-1.7B (new, Mar 2026)": "F2LLM-v2-1.7B",
    "F2LLM-v2-1.7B + instruction (new)": "F2LLM-v2-1.7B + instruction",
    "SciTBERT-2025-CI, plain encoder (new, Oct 2026)": "SciTBERT-2025-CI",
    "Qwen3 4B + instruction (new)": "qwen3-embedding:4b + instruction",
}
_orig = ce.embeddings


def embeddings(model, kind, papers, full):
    if model in NEW:
        stem = f"vec_{NEW[model].replace(':', '_').replace('/', '_')}_{kind.replace(' ', '_')}"
        return np.load(os.path.join(LOCAL, stem + ".npy"))
    return _orig(model, kind, papers, full)


ce.embeddings = embeddings
FOCUS = ["Reddit", "TikTok", "Google Trends", "X/Twitter"]


def platform_cat(p):
    f = [x for x in FOCUS if x in p]
    return "several of these four" if len(f) > 1 else f[0] if f else "other sources only"


def assemble_glp1(titles, years, meta, options, scores, good, own, Y2, three, kept2):
    """the page data from the computed maps (kept apart so that it can also be fed from an earlier page)"""
    tip = ("Score: how well the similarity of two papers' embeddings follows the overlap of their labels (themes and platforms), "
           "mean of two Spearman correlations; 0 = unrelated, 1 = identical.")
    models = []
    for o in options:
        name = o[0] + (" (model used by Soriano et al., 2026)" if o[0].startswith("distiluse") else "")
        k = max(own[o])
        models.append({"name": name, "sub": o[1], "cat": o[1], "tag": {"v": f"{scores[o]:.3f}", "cap": "score", "tip": tip}, "og": own[o], "k": k,
                       "xy": unit(Y2[o], 4), "t3": three[o][0], "p3": three[o][1], "kt": three[o][2], "kp": three[o][3],
                       "foot": f"t-SNE keeps {round(kept2[o][0] * 100)}% of each paper's 10 nearest neighbours (PCA: {round(kept2[o][1] * 100)}%)"})
    pcat = [platform_cat(i["p"]) for i in meta]
    cats = sorted(set(pcat)); scat = [i["s"] or "not stated" for i in meta]; scats = sorted(set(scat))
    themes = sorted({x for i in meta for x in i["th"]})
    cfg = {
        "titles": titles, "years": years,
        "info": [[x for x in (i["s"], ("Platforms: " + ", ".join(i["p"])) if i["p"] else "",
                              ("Themes: " + ", ".join(i["th"])) if i["th"] else "") if x] for i in meta],
        "colorings": [
            {"label": "Platform", "type": "cat", "cats": cats, "idx": [cats.index(c) for c in pcat], "dim": [cats.index("other sources only")] if "other sources only" in cats else []},
            {"label": "Each map's own groups", "type": "own"},
            {"label": "Theme", "type": "flag", "options": themes, "has": [[themes.index(x) for x in i["th"]] for i in meta]},
            {"label": "Study type", "type": "cat", "cats": scats, "idx": [scats.index(c) for c in scat], "dim": []}],
        "ownNote": "Each map is coloured by its own best grouping (the number of groups is under the map); group colours are not comparable between maps. Hover a paper to see which papers share its group in each map.",
        "how": ["Each dot is one of the %d core papers. Papers that sit close together are about similar things; papers far apart are not." % len(titles),
                "Each small map is one embedding option, a different way of turning the papers into numbers. The <b>gold tag</b> is the option's score, and the maps are ordered by it, best first. The strip above the maps shows the scores at once. The switch at the top chooses the maps made from the full text of the papers or from the title and abstract only; ranks count within the chosen set.",
                "The <b>number of groups found</b> is shown on every map: it is how many groups the option's own clustering settled on. It varies a lot from option to option, which is one more sign that no single number of groups stands out.",
                "Hover a paper to mark it in every map. Click a map to open it large on the right. The 3D tab shows the same options in three dimensions.",
                "A flat map distorts distances. The line under each map says how many of each paper's 10 nearest neighbours it keeps."],
        "strip": {"title": "Maps are ordered by this score, best first",
                  "sub": "Score: how well the similarity of two papers' embeddings follows the overlap of their themes and platforms (0 = unrelated, 1 = identical). Each circle is a map; its number is the map's number below.",
                  "axis": "score (0 to 1)", "min": 0, "max": 1, "ticks": [0, 0.25, 0.5, 0.75, 1], "items": [{"k": k, "v": scores[o], "ok": o in good} for k, o in enumerate(options)],
                  "legend": "Filled circle: about as good as qwen3 4B on full text, the best of the first comparison. Empty circle: clearly lower. Click a circle to open its map."},
        "cats": [{"id": "full text", "label": "Full text"}, {"id": "abstract", "label": "Title and abstract only"}],
        "models": models}
    new_n = sum(1 for o in options if o[0] in NEW)
    cfg["_note"] = f"{len(options)} options ({len(options) - new_n} from the first comparison, {new_n} new), scored as in comparison.md. No option is marked as chosen."
    return cfg


def read_scores():
    """scores of every option, and the options not clearly different from qwen3 4B on full text"""
    scores, good = {}, set()
    for line in open(os.path.join(PARENT, "glp1_on_social_media", "comparison.md"), encoding="utf-8"):
        m = re.match(r"\| ([^|]+?)(?: \*\*\(chosen\)\*\*| \(best\))? \| (abstract|full text) \| ([\d.]+) \|", line)
        if m:
            scores[(m.group(1), m.group(2))] = float(m.group(3))
            if "(best)" in line or "(as good)" in line:
                good.add((m.group(1), m.group(2)))
    res = json.load(open(os.path.join(LOCAL, "results.json")))
    for label, key in NEW.items():
        for kind in ("abstract", "full text"):
            r = res.get(key, {}).get(kind, {})
            if r.get("score") is not None:
                scores[(label, kind)] = r["score"]
                if r.get("low", 1) <= 0 <= r.get("high", -1) or (r.get("low") == 0.0 and r.get("high") == 0.0):
                    good.add((label, kind))
    return scores, good


def build_glp1():
    table = {r["key"]: r for r in ft.read_csv(ce.TABLE)}
    abstracts = {ft.key(p): p for p in ft.read_csv(f"2_clean_and_filter/{ft.TOPIC}_papers.csv")}
    papers = [dict(r, abstract=abstracts[ft.key(r)]["abstract"]) for r in ft.read_csv(ft.CORE) if ft.key(r) in table]
    full = ce.texts_of(papers)
    groups = {(r["doi"] or r["title"]): r for r in ft.read_csv(os.path.join(PARENT, "glp1_on_social_media", "groups.csv"))}
    info = [groups[ft.key(p)] for p in papers]
    scores, good = read_scores()
    options = sorted(scores, key=lambda o: -scores[o])
    own = ce.own_groups(options, papers, full)
    kept2, Y2, three = {}, {}, {}
    for o in options:
        X = ce.embeddings(o[0], o[1], papers, full)
        Y = TSNE(2, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(X)
        kept2[o] = (trustworthiness(X, Y, n_neighbors=10, metric="cosine"), trustworthiness(X, PCA(2).fit_transform(X), n_neighbors=10, metric="cosine"))
        Y2[o] = (Y - Y.mean(axis=0)); Y2[o] /= np.linalg.norm(Y2[o])
        T = TSNE(3, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(X); P = PCA(3).fit_transform(X)
        three[o] = (unit(T), unit(P), round(trustworthiness(X, T, n_neighbors=10, metric="cosine") * 100), round(trustworthiness(X, P, n_neighbors=10, metric="cosine") * 100))
        print("  glp1", o, flush=True)
    ref = Y2[options[0]]
    for o in options:
        R, _ = orthogonal_procrustes(Y2[o], ref); Y2[o] = Y2[o] @ R
    meta = [{"s": i["study_type"], "p": [x for x in i["platforms"].split("; ") if x], "th": [x for x in i["themes"].split("; ") if x]} for i in info]
    return assemble_glp1([p["title"] for p in papers], [p["year"] for p in papers], meta, options, scores, good, own, Y2, three, kept2)


# ---------------------------------------------------------------- mental health
MH_LABEL = {"qwen3-embedding_0.6b": "Qwen3-Embedding 0.6B", "qwen3-embedding_8b": "Qwen3-Embedding 8B", "embeddinggemma": "EmbeddingGemma 300M",
            "bge-m3": "BGE-M3", "nomic-embed-text": "Nomic Embed Text", "distiluse": "distiluse (model used by Soriano et al., 2026)", "tfidf": "TF-IDF (word counts)",
            "harrier-oss-v1-0.6b": "Harrier-OSS 0.6B (new)", "F2LLM-v2-1.7B": "F2LLM-v2-1.7B (new)", "jina-v5-text-small-clustering": "Jina v5 Small, clustering (new)",
            "jina-v5-text-small-text-matching": "Jina v5 Small, text-matching (new)", "SciTBERT-2025-CI": "SciTBERT-2025-CI (new, plain encoder)"}
MH_NAMES = ["Eating behaviour and psychiatric symptoms in treatment", "Depression, anxiety, suicidality: safety studies",
            "Addiction treatment (alcohol, cocaine, opioids, smoking)", "Suicidal ideation, mostly conference abstracts (title-only papers)",
            "Narrative reviews and case reports on mood"]


def build_mh():
    et = load("et", os.path.join(MH, "explore_topics.py"))
    papers = {et.paper_key(p): p for p in et.read_csv(f"2_clean_and_filter/{et.TOPIC}_papers.csv")}
    order = json.load(open(os.path.join(et.LOCAL, "emb_keys.json")))
    rows = [papers[k] for k in order]
    gmap = {(r["doi"] or r["title"]): int(r["group"]) for r in et.read_csv(os.path.join(MH, "groups.csv"))}
    ref_g = [gmap[p["doi"] or p["title"]] for p in rows]; K = max(ref_g)
    vec = {"Qwen3-Embedding 4B (reference)": np.load(os.path.join(et.LOCAL, "emb_qwen3_4b.npy"))}
    for f in sorted(glob.glob(os.path.join(LOCAL, "mh_*.npy"))):
        key = os.path.basename(f)[3:-4]
        vec[MH_LABEL.get(key, key)] = np.load(f)
    raw, ref_xy = [], None
    for name, X in vec.items():
        X = np.asarray(X, dtype=float)
        if X.shape[1] > 2000: X = X / np.linalg.norm(X, axis=1, keepdims=True)
        own = [int(g) for g in ce.cut(X, K)]
        Y = TSNE(2, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(X); Y = Y - Y.mean(axis=0); Y = Y / np.abs(Y).max()
        t2 = trustworthiness(X, Y, n_neighbors=10, metric="cosine"); p2 = trustworthiness(X, PCA(2).fit_transform(X), n_neighbors=10, metric="cosine")
        if ref_xy is None: ref_xy = Y
        else:
            R, _ = orthogonal_procrustes(Y, ref_xy); Y = Y @ R; Y = Y / np.abs(Y).max()
        T = TSNE(3, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(X); P = PCA(3).fit_transform(X)
        raw.append({"name": name, "og": own, "xy": Y.tolist(), "t3": unit(T), "p3": unit(P), "t2": t2, "p2": p2,
                    "kt": round(trustworthiness(X, T, n_neighbors=10, metric="cosine") * 100), "kp": round(trustworthiness(X, P, n_neighbors=10, metric="cosine") * 100)})
        print("  mh", name, flush=True)
    return assemble_mh([p["title"] for p in rows], [p["year"] for p in rows], ref_g, K, raw)


def assemble_mh(titles, years, ref_g, K, raw):
    """the page data from the computed maps (kept apart so that it can also be fed from an earlier page)"""
    agree, keyof = {}, {v: k for k, v in MH_LABEL.items()}
    md = os.path.join(MH, "mental_health_agreement.md")
    if os.path.exists(md):
        for line in open(md, encoding="utf-8"):
            m = re.match(r"\| ([^|]+?) \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \|", line)
            if m: agree[m.group(1).strip()] = (m.group(2), m.group(3), m.group(4))
    tip = ("Agreement: the mean share of a paper's 10 nearest neighbours that the Qwen3 4B reference also has (1 = identical). "
           "This topic has no labels, so it shows similarity to the reference, not accuracy.")
    models = []
    for r in raw:
        name = r["name"]; a = agree.get(keyof.get(name, name)); isref = "reference" in name
        tag = {"v": "ref", "cap": "reference", "tip": "The Qwen3 4B embedding: the reference every other model is compared with, and the source of the groups."} if isref \
            else {"v": a[1] if a else "n/a", "cap": "agreement", "tip": tip}
        sub = "its groups are the colours" if isref else (f"adjusted Rand index {a[0]} \u00b7 silhouette {a[2]}" if a else "")
        k5 = max(r["og"])
        models.append({"name": name, "sub": sub, "tag": tag, "og": r["og"], "k": k5, "xy": unit(r["xy"], 3), "t3": r["t3"], "p3": r["p3"], "kt": r["kt"], "kp": r["kp"],
                       "foot": f"t-SNE keeps {round(r['t2'] * 100)}% of each paper's 10 nearest neighbours (PCA: {round(r['p2'] * 100)}%)",
                       "_agree": 2.0 if isref else float(a[1]) if a else -1.0})
    models.sort(key=lambda m: -m["_agree"])
    names = MH_NAMES if K == len(MH_NAMES) else [f"Group {i}" for i in range(1, K + 1)]
    items = [{"k": k, "v": m["_agree"], "ok": True} for k, m in enumerate(models) if m["_agree"] <= 1.0 and m["_agree"] >= 0]
    for m in models: del m["_agree"]
    cfg = {
        "titles": titles, "years": years,
        "info": [[f"Reference group {g}: {names[g - 1]}"] for g in ref_g],
        "colorings": [{"label": "Reference groups (Qwen3 4B)", "type": "cat", "cats": [f"{i + 1} {n}" for i, n in enumerate(names)], "idx": [g - 1 for g in ref_g], "dim": []},
                      {"label": "Each map's own groups", "type": "own"}],
        "ownNote": f"Each map is coloured by its own {K} groups (the same number as the reference); group colours are not comparable between maps. Hover a paper to see which papers share its group in each map.",
        "how": [f"Each dot is one of the {len(titles)} papers of the temporary core. Papers that sit close together are about similar things; papers far apart are not.",
                "Each small map is one embedding model, a different way of turning the papers into numbers. The <b>gold tag</b> is its agreement with the Qwen3 4B reference, and the maps are ordered by it, highest first. This topic has no labels, so the tag measures similarity to the reference, not accuracy.",
                "Hover a paper to mark it in every map. Click a map to open it large on the right. The 3D tab shows the same models in three dimensions.",
                "The groups are exploratory: the papers form a continuum (silhouettes near zero), so no number of groups stands out. A flat map also distorts distances; the line under each map says how many of each paper's 10 nearest neighbours it keeps."],
        "strip": {"title": "Maps are ordered by agreement with the reference, highest first",
                  "sub": "Agreement: the mean share of a paper's 10 nearest neighbours that the Qwen3 4B reference also has (1 = identical). The reference itself (map 1) is not drawn. Each circle is a map; its number is the map's number below.",
                  "axis": "agreement with the reference", "items": items,
                  "legend": "Click a circle to open its map."},
        "models": models, "_note": f"{len(models)} models, every one against the Qwen3 4B reference. Groups are exploratory (silhouettes near zero: the papers form a continuum)."}
    return cfg




# ---------------------------------------------------------------- "Why this model" tab
BENCH = ("qwen3-embedding:4b", "full text")
MH_EVID = {"qwen3-embedding_0.6b": "qwen3-embedding:0.6b", "qwen3-embedding_8b": "qwen3-embedding:8b", "embeddinggemma": "embeddinggemma", "bge-m3": "bge-m3",
           "nomic-embed-text": "nomic-embed-text", "distiluse": "distiluse-base-multilingual-cased-v2", "tfidf": "tf-idf",
           "harrier-oss-v1-0.6b": "Harrier-OSS 0.6B (new, Mar 2026)", "F2LLM-v2-1.7B": "F2LLM-v2-1.7B (new, Mar 2026)",
           "jina-v5-text-small-clustering": "Jina v5 Small, clustering adapter (new, Feb 2026)", "jina-v5-text-small-text-matching": "Jina v5 Small, text-matching adapter (new, Feb 2026)",
           "SciTBERT-2025-CI": "SciTBERT-2025-CI, plain encoder (new, Oct 2026)"}


def read_evidence():
    """score and difference from the benchmark (Qwen3 4B, full text) of every option scored on the GLP-1 labels: {(label, kind): row}"""
    ev = {}
    for line in open(os.path.join(PARENT, "glp1_on_social_media", "comparison.md"), encoding="utf-8"):
        m = re.match(r"\| ([^|]+?)(?: \*\*\(chosen\)\*\*| \(best\))? \| (abstract|full text) \| ([\d.]+) \| [\d.]+ \| [\d.]+ \| ([^|]+) \|", line)
        if not m: continue
        d = re.search(r"([+-][\d.]+) to ([+-][\d.]+)", m.group(4))
        key = (m.group(1), m.group(2))
        ev[key] = {"n": m.group(1), "in": m.group(2), "s": float(m.group(3)), "lo": float(d.group(1)) if d else None, "hi": float(d.group(2)) if d else None,
                   "v": "ref" if key == BENCH else "tie" if "(as good)" in line else "low"}
    res = json.load(open(os.path.join(LOCAL, "results.json")))
    for label, k in NEW.items():
        for kind in ("abstract", "full text"):
            r = res.get(k, {}).get(kind, {})
            if r.get("score") is None: continue
            tie = r.get("low", 1) <= 0 <= r.get("high", -1)
            ev[(label, kind)] = {"n": label, "in": kind, "s": r["score"], "lo": r["low"], "hi": r["high"], "v": "tie" if tie else "low"}
    return ev


def add_decision(cfg, which):
    ev = read_evidence(); b = ev[BENCH]
    best = max(ev.values(), key=lambda r: r["s"])
    rule = ["<b>The rule</b> (the same as in comparison.md, fixed before the newer models were run): an option <i>ties</i> the benchmark when the 95% interval of its difference from the benchmark includes zero; among the options that tie, the thesis map uses the smallest.",
            "<b>The benchmark is Qwen3 4B on the full text.</b> It had the best score of the first comparison, so the others are measured against it. It is not a winner by decree: its own score is in the table, and "
            + (f"{best['n']} ({best['in']}) scores {best['s']:.3f} against its {b['s']:.3f}" if best["n"] != BENCH[0] else "no option scores higher")
            + ", a gap well inside the noise (see the intervals)."]
    if which == "glp1":
        groups = []
        for kind, label in (("full text", "Embeddings made from the full text of the papers"), ("abstract", "Embeddings made from the title and abstract only")):
            rows = sorted((dict(r, n=r["n"] + (" (model used by Soriano et al., 2026)" if r["n"].startswith("distiluse") else "")) for r in ev.values() if r["in"] == kind), key=lambda r: -r["s"])
            groups.append({"label": label, "sub": "", "rows": rows})
        cfg["decision"] = {"title": "Why this embedding model? The evidence", "agree": False, "groups": groups, "rule": rule,
            "intro": ["The score is the same one as on the maps: how well the similarity of two papers' embeddings follows how much their labels overlap (themes and platforms, 0 to 1). Every option appears here with its own score, the benchmark included, so the choice can be checked rather than taken on trust.",
                      "<b>Read the bars on the full 0 to 1 scale.</b> No option gets near 1: the best is about 0.30. Part of that comes from the measure itself (the labels are coarse), so use the score to compare options, not as a grade. It still shows that none of these embeddings follows the labels closely, which is a reason to treat the maps as an exploratory view."],
            "after": ["The intervals come from resampling the 135 papers 500 times, so they show how much a score could move with a different sample of the same size. An option that ties is not proven equal; it is only not shown to be worse."]}
    else:
        agree = {}
        for line in open(os.path.join(MH, "mental_health_agreement.md"), encoding="utf-8"):
            m = re.match(r"\| ([^|]+?) \| ([\d.]+) \| ([\d.]+) \|", line)
            if m: agree[m.group(1).strip()] = float(m.group(3))
        rows = [dict(b, n="Qwen3 4B on the full text (the benchmark; not the input used for these papers)", a=None)]
        for key, label in MH_EVID.items():
            e = ev.get((label, "abstract"))
            if e: rows.append(dict(e, n=MH_LABEL[key], a=agree.get(key)))
        rows.append(dict(ev[("qwen3-embedding:4b", "abstract")], n="Qwen3-Embedding 4B (the reference of the maps below)", a=1.0))
        rows.sort(key=lambda r: -r["s"])
        cfg["decision"] = {"title": "Why this embedding model? The evidence", "agree": True, "rule": rule,
            "intro": ["This topic has <b>no labels</b>, so nothing here can say which model is more accurate. The maps are ordered by how much each model agrees with Qwen3 4B, and that agreement says nothing about quality: Qwen3 4B agrees with itself by definition, so it could never lose.",
                      "The evidence for the choice therefore comes from the labelled GLP-1 test (135 papers). The table repeats those scores for the models run here, on the same kind of input (title and abstract), next to the agreement with Qwen3 4B. A model that scores well on the labels but disagrees with Qwen3 4B gives a different view of the papers, not a wrong one.",
                      "<b>Read the bars on the full 0 to 1 scale.</b> No option gets near 1 (the best is about 0.30), so none of these embeddings follows the labels closely; the maps are an exploratory view."],
            "groups": [{"label": "The models run on these papers", "sub": "Scores from the GLP-1 labelled test, title-and-abstract input; the benchmark row is the full-text one, which the rule uses.", "rows": rows}],
            "after": ["The labelled test is on GLP-1 papers about social media, not on mental-health papers. It is the best evidence available, not a proof that the same ranking holds on this topic."]}


def apply_mh_scores(cfg):
    """mental-health page: each model's tag is its score on the labelled GLP-1 test (an original value, not a value relative to the
    reference), the maps are ordered by it, and each map is coloured by the model's OWN groups (mh_own_groups.json, made by
    own_groups_mental_health.py), not by the reference's"""
    ev = read_evidence(); own = json.load(open(os.path.join(LOCAL, "mh_own_groups.json")))
    lab = {MH_LABEL[k]: v for k, v in MH_EVID.items()}; lab["Qwen3-Embedding 4B (reference)"] = "qwen3-embedding:4b"
    tip = ("Score on the labelled GLP-1 test (135 papers, title and abstract): how well the similarity of two papers' embeddings follows the overlap of their labels, 0 to 1. "
           "This topic has no labels, so this is the nearest evidence of quality, from a different set of papers.")
    for m in cfg["models"]:
        e = ev.get((lab[m["name"]], "abstract")); o = own[m["name"]]
        m["score"] = e["s"]; m["ok"] = e["v"] in ("tie", "ref") or m["name"].startswith("Qwen3-Embedding 4B")
        m["tag"] = {"v": f"{e['s']:.3f}", "cap": "labelled score", "tip": tip}
        m["og"] = o["groups"]; m["k"] = o["k"]
        m["sub"] = ""; m["sil"] = o["silhouette"]; m["foot"] += f" \u00b7 silhouette of its own groups {o['silhouette']:.2f}"
    cfg["models"].sort(key=lambda m: -m["score"])
    cfg["strip"] = {"title": "Maps are ordered by the labelled score, best first",
                    "sub": "Score on the labelled GLP-1 test (title and abstract), the same score as in the Why this model tab; this topic has no labels of its own. 0 = unrelated to the labels, 1 = identical. Each circle is a map; its number is the map's number below.",
                    "axis": "score on the labelled GLP-1 test", "min": 0, "max": 1, "ticks": [0, 0.25, 0.5, 0.75, 1],
                    "items": [{"k": k, "v": m["score"], "ok": m["ok"]} for k, m in enumerate(cfg["models"])],
                    "legend": "Filled circle: not clearly different from Qwen3 4B on full text, the benchmark. Empty circle: clearly lower. Click a circle to open its map."}
    for m in cfg["models"]: del m["score"], m["ok"]
    cfg["ownNote"] = "Each map is coloured by its own best grouping, chosen by the same rule for every model (the number of groups is under the map); group colours are not comparable between maps. Hover a paper to see which papers share its group in each map."
    cfg["how"][1] = ("Each small map is one embedding model, a different way of turning the papers into numbers. The <b>gold tag</b> is the model's score on the labelled GLP-1 test (0 to 1), "
                     "an original value, not a value relative to another model; the maps are ordered by it, best first. This topic has no labels, so the score comes from the GLP-1 papers: the nearest evidence, not a measure on these papers. "
                     "Each map is coloured by the model's <b>own groups</b>, found by the same rule for every model, so the number of groups differs from map to map; the reference's 5 groups are one of the colour options.")


def add_silhouette_glp1(cfg):
    """GLP-1 page: the silhouette of each map's own groups under the map (values of groupings_analysis.md, section 1, made by
    analyse_groupings.py; its rows follow the order of own_groups.json). Only used if the groups on the page are the same ones."""
    own = json.load(open(os.path.expanduser("~/glp1_local/compare/own_groups.json"))); own.pop("papers")
    sil = []
    for line in open(os.path.join(PARENT, "glp1_on_social_media", "groupings_analysis.md"), encoding="utf-8"):
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if line.startswith("| ") and len(c) == 7 and re.search(r"/ (full|abs)$", c[0]): sil.append(float(c[4]))
    assert len(sil) == len(own), "groupings_analysis.md and own_groups.json differ"
    by_key = dict(zip(own, sil))
    for m in cfg["models"]:
        key = m["name"].replace(" (model used by Soriano et al., 2026)", "") + "|" + m["cat"]
        assert own[key] == m["og"], f"groups differ for {key}: rebuild without 'cached'"
        m["sub"] = m["cat"]; m["sil"] = by_key[key]; m["foot"] += f" \u00b7 silhouette of its own groups {by_key[key]:.2f}"


def add_silhouette_ranking(cfg, rank_label):
    """the option 'rank the maps by silhouette' (the models carry m['sil']); the strip gets a second version on the silhouette axis"""
    import math
    sil = [m["sil"] for m in cfg["models"]]; lo = min(0.0, math.floor(min(sil) * 4) / 4); hi = 1.0   # the full scale, as for the score: silhouettes run to 1
    cfg["strip"]["rankLabel"] = rank_label
    cfg["stripSil"] = {"title": "Maps are ordered by the silhouette of their own groups, highest first",
                       "sub": "Silhouette: for each paper, how much closer it is to its own group than to the nearest other group (-1 to 1; about 0.25 or more suggests real structure). Read the bars on the full scale: the best map here is far from 1. "
                              "It describes how clearly the map's own groups are separated; it does not say whether the groups follow the papers' themes or platforms (the score does).",
                       "axis": "silhouette of the map's own groups", "min": lo, "max": hi,
                       "ticks": [round(lo + 0.25 * i, 2) for i in range(int(round((hi - lo) / 0.25)) + 1)],
                       "legend": cfg["strip"].get("legend", "")}


if __name__ == "__main__":
    if "glp1" in WHICH:
        cfg = cached("glp1", build_glp1); add_silhouette_glp1(cfg); add_silhouette_ranking(cfg, "score (agreement with the labels)"); cfg["strip"].update({"axis": "score (0 to 1)", "min": 0, "max": 1, "ticks": [0, 0.25, 0.5, 0.75, 1]}); add_decision(cfg, "glp1")
        write_page("GLP-1 on social media: the 135 core papers by meaning", cfg.pop("_note") + " Titles and labels only (no abstracts). Works offline.", cfg,
                   os.path.join(PARENT, "glp1_on_social_media", "GLP-1 maps.html"))
    if "mh" in WHICH:
        cfg = cached("mh", build_mh); apply_mh_scores(cfg); add_silhouette_ranking(cfg, "labelled score"); add_decision(cfg, "mh")
        write_page("GLP-1, mental health and addiction: the 1,043 papers of the temporary core by meaning", cfg.pop("_note") + " OLD VERSION, built in Oct 2026 on a temporary core that used Claude's retired review; the real core is now 2,414 papers (topic paused). Titles only (no abstracts). Works offline.", cfg,
                   os.path.join(MH, "Mental health maps.html"))
