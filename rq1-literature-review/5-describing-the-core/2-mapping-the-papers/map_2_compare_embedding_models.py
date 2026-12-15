# Name in the author's project: RQ1 - Literature review/5_characterization/compare_embeddings.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
compare_embeddings.py - chooses how to embed the GLP-1 core papers (for the map and the groups) by
how well each option places together the papers that the extraction table says are alike.

Options: ten ways of turning a paper into a vector x two inputs.
  - Models: qwen3-embedding 0.6B, 4B and 8B; embeddinggemma (0.3B); bge-m3 (0.6B); nomic-embed-text (0.1B)
    (all through Ollama); distiluse-base-multilingual-cased-v2, the topic-model embedding of Soriano et al. (2026)
    (sentence-transformers, pieces of 500 characters); SPECTER2 and SciNCL, made for scientific papers
    (embedded by embed_scientific.py in its own environment); and TF-IDF word counts, a baseline without
    a model. embeddinggemma and nomic-embed-text get the clustering prefix their makers prescribe.
  - Inputs: title and abstract (first 2,000 characters, as cluster.py), or the cleaned full text
    (cleaning of cluster_fulltext.py) in pieces of 6,000 characters (about 1,500 tokens, under the
    smallest context, 2,048), a paper being the average of its pieces.

The rule, fixed before the results were seen:
  - Score: for every pair of papers, the cosine similarity of their embeddings is compared with how
    much their labels overlap in the extraction table (Jaccard: shared labels / all labels of the
    two). Spearman correlation, once for the themes and once for the platforms; the score is the
    mean of the two. No parameter to choose.
  - Uncertainty: the papers are resampled 500 times; an option is "as good as the best" when the
    95% interval of its difference from the best contains zero.
  - Choice: among the options as good as the best, the smallest model, then the abstract (cheaper).
  - Also shown: the share of papers whose nearest neighbour shares a theme or a platform.
Caveat: the labels are a model's drafts (Gemma 4 12B), not yet checked; the themes were set from the
abstract and the extracted question and findings, which may favour the abstract input.

Groups (chosen option): Ward clustering for 2 to 20 groups; for each, the silhouette and the
stability (100 subsamples of 80% of the papers, adjusted Rand index between the subsample's groups
and the full run's groups on the same papers; 1 = same groups every time; the same subsamples for
every embedding, so the numbers repeat). The number of groups follows the rule for the models: among
4 or more groups (fewer can't describe a set of about 135 papers; 2-3 are shown in the table), the most stable
number and every number whose stability is within its 95% interval (1.96 standard errors) are "as
stable"; of these, the fewest groups. Each group is described by its share of each platform and theme.

Map: t-SNE of the chosen embeddings (cosine; perplexity 30, the usual default; seed 0), coloured by
group, platform, theme or study type; hover for the title.

Reads: 6_citation_analysis core, 2_clean_and_filter abstracts, the PDFs (local copy in ~/glp1_local/pdfs),
5_characterization/extraction/extraction.csv. Caches texts and embeddings in ~/glp1_local/compare/ (text
stays on this computer). Writes into glp1_on_social_media/: comparison.md, groups.csv, map_first_version.html (titles and labels only).

Usage (from the review folder):  ~/.venvs/glp1_clusters/bin/python 5_characterization/compare_embeddings.py
"""
# Local only: models are read from the files already downloaded, nothing is sent over the network (set
# HF_HUB_OFFLINE=0 in the command only when a new model must be downloaded, with the user's yes).
import os as _os
for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    _os.environ.setdefault(_name, "1")
import csv, html, importlib.util, json, os, re, sys, time, urllib.request
from collections import Counter

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import adjusted_rand_score, silhouette_score

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ft", os.path.join(HERE, "..", "exploration", "glp1_embedding_clusters", "cluster_fulltext.py"))
ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)
sys.path.insert(0, os.path.join(HERE, "extraction"))
from summarize import items   # same label clean-up as the extraction summary

SORIANO = "distiluse-base-multilingual-cased-v2"   # the topic-model embedding of Soriano et al. (ICWSM 2026), sentence-transformers
LOCAL = os.path.expanduser("~/glp1_local/compare")
PDFS = os.path.expanduser("~/glp1_local/pdfs")
TABLE = os.path.join(HERE, "extraction", "extraction.csv")
MODELS = {   # name: (parameters in millions, prefix)
    "tf-idf": (0, ""),       # word counts, no model: shows whether embeddings add anything
    "specter2": (110, ""),   # made for scientific papers; embedded by embed_scientific.py (own environment)
    "scincl": (110, ""),
    SORIANO: (135, ""),
    "nomic-embed-text": (137, "clustering: "),
    "embeddinggemma": (308, "task: clustering | query: "),
    "bge-m3": (567, ""),
    "qwen3-embedding:0.6b": (596, ""),
    "qwen3-embedding:4b": (4000, ""),
    "qwen3-embedding:8b": (7600, ""),
}
for _skip in filter(None, os.environ.get("SKIP_MODELS", "").split(",")):   # an interim run without a slow model (the final run sets none)
    MODELS.pop(_skip, None)
INPUTS = ["abstract", "full text"]
PIECE, BOOT, SUB = 6000, 500, 100
SHORT = 500   # characters per piece for SORIANO, which reads at most 128 tokens (about 500 characters)
_st = {}
rng = np.random.default_rng(0)


def embed(model, texts):
    if model == SORIANO:   # on the CPU (the GPU is Ollama's); fixed, no sampling
        if model not in _st:
            from sentence_transformers import SentenceTransformer
            _st[model] = SentenceTransformer(f"sentence-transformers/{model}", device="cpu")
        return ft.unit(_st[model].encode(texts, batch_size=32))
    out = []
    for start in range(0, len(texts), 4):
        body = json.dumps({"model": model, "input": [MODELS[model][1] + t for t in texts[start:start + 4]],
                           "truncate": True, "keep_alive": "2m", "options": {"num_ctx": 2048}}).encode()
        request = urllib.request.Request(ft.OLLAMA, body, {"Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(request, timeout=900) as response:
                    out += json.load(response)["embeddings"]; break
            except OSError as error:
                print(f"    request failed ({error}); retrying in 30 s", flush=True); time.sleep(30)
        else:
            raise SystemExit("Ollama did not answer after 5 tries")
    return ft.unit(np.array(out, dtype=float))


def texts_of(papers):
    path = os.path.join(LOCAL, "texts.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    for p in papers:
        k = ft.key(p)
        if k not in cache:
            text = ft.body_text(os.path.join(PDFS, ft.file_name(p)))
            cache[k] = text if len(text) >= ft.MIN_TEXT else f"{p['title']}. {p['abstract']}"
    json.dump(cache, open(path, "w"))
    return cache


def embeddings(model, kind, papers, full):
    path = os.path.join(LOCAL, f"emb_{model.replace(':', '_')}_{kind.replace(' ', '_')}.npy")
    if os.path.exists(path):
        keys = path.replace(".npy", "_keys.json")
        if os.path.exists(keys) and json.load(open(keys)) != [ft.key(p) for p in papers]:
            raise SystemExit(f"{path} was made for other papers or another order")
        return np.load(path)
    if model in ("specter2", "scincl"):   # made by embed_scientific.py: wait for it (up to 3 hours)
        for _ in range(180):
            if os.path.exists(path) and os.path.exists(path.replace(".npy", "_keys.json")):
                time.sleep(5)
                return embeddings(model, kind, papers, full)
            print(f"  waiting for embed_scientific.py ({model}, {kind})", flush=True); time.sleep(60)
        raise SystemExit(f"{path} is missing: run 5_characterization/embed_scientific.py first")
    if model == "tf-idf":   # weighted word counts (English stop words removed, words and pairs of words)
        from sklearn.feature_extraction.text import TfidfVectorizer
        docs = [full[ft.key(p)] if kind == "full text" else f"{p['title']}. {p['abstract']}" for p in papers]
        X = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(docs)
        return ft.unit(X.toarray())
    while model != SORIANO:   # a model still downloading: wait for it
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=60) as response:
            if any(m["name"] in (model, model + ":latest") for m in json.load(response)["models"]):
                break
        print(f"  waiting for {model} to finish downloading", flush=True); time.sleep(60)
    start = time.time()
    if model == SORIANO:   # short pieces, averaged, for both inputs
        X = []
        for p in papers:
            text = full[ft.key(p)] if kind == "full text" else f"{p['title']}. {re.sub(r'\s+', ' ', p['abstract'])[:2000]}".strip()
            X.append(embed(model, [text[i:i + SHORT] for i in range(0, len(text), SHORT)]).mean(axis=0))
        X = ft.unit(np.array(X))
    elif kind == "abstract":
        X = embed(model, [f"{p['title']}. {re.sub(r'\s+', ' ', p['abstract'])[:2000]}".strip() for p in papers])
    else:
        X = []
        for p in papers:
            text = full[ft.key(p)]
            X.append(embed(model, [text[i:i + PIECE] for i in range(0, len(text), PIECE)]).mean(axis=0))
        X = ft.unit(np.array(X))
    np.save(path, X)
    print(f"  {model}, {kind}: {time.time() - start:.0f} s", flush=True)
    return X


def jaccard(sets):
    n = len(sets)
    J = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            u = sets[i] | sets[j]
            J[i, j] = len(sets[i] & sets[j]) / len(u) if u else 0
    return J


def pair_score(S, labels, idx):
    """Mean Spearman correlation over the pairs of the (re)sampled papers, a paper never paired with itself."""
    a, b = np.triu_indices(len(idx), 1)
    a, b = idx[a], idx[b]
    keep = a != b
    a, b = a[keep], b[keep]
    return np.mean([spearmanr(S[a, b], J[a, b]).statistic for J in labels])


def nearest_share(S, sets):
    S = S.copy(); np.fill_diagonal(S, -2)
    nn = S.argmax(axis=1)
    return np.mean([bool(sets[i] & sets[nn[i]]) for i in range(len(sets))])


def cut(X, k):
    return ft.cut(X, k)


def stability(X, k):
    """Mean adjusted Rand index over SUB subsamples, and its standard error."""
    full = cut(X, k)
    n, m = len(X), int(0.8 * len(X))
    draw = np.random.default_rng(k)   # the same subsamples for every embedding
    scores = []
    for _ in range(SUB):
        idx = np.sort(draw.choice(n, m, replace=False))
        scores.append(adjusted_rand_score(full[idx], cut(X[idx], k)))
    return float(np.mean(scores)), float(np.std(scores, ddof=1) / np.sqrt(SUB))


def choose_k(stab):
    """Fewest groups (4 or more) as stable as the most stable number."""
    top = max((k for k in stab if k >= 4), key=lambda k: stab[k][0])
    return min(k for k in stab if k >= 4 and stab[k][0] >= stab[top][0] - 1.96 * stab[top][1])


def own_groups(options, papers, full):
    """Each option's own grouping by the same rule (Ward, choose_k from 4 to 20 groups), for the
    comparison pages; cached in LOCAL/own_groups.json for these papers."""
    path, keys = os.path.join(LOCAL, "own_groups.json"), [ft.key(p) for p in papers]
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if cache.get("papers") != keys:
        cache = {"papers": keys}
    for o in options:
        name = f"{o[0]}|{o[1]}"
        if name not in cache:
            X = embeddings(o[0], o[1], papers, full)
            k = choose_k({kk: stability(X, kk) for kk in range(4, 21)})
            cache[name] = cut(X, k).tolist()
            json.dump(cache, open(path, "w"))
            print(f"  own groups: {o}, {k} groups", flush=True)
    return {o: cache[f"{o[0]}|{o[1]}"] for o in options}


def main():
    csv.field_size_limit(10**9)
    os.makedirs(LOCAL, exist_ok=True)
    table = {r["key"]: r for r in ft.read_csv(TABLE)}
    abstracts = {ft.key(p): p for p in ft.read_csv(f"2_clean_and_filter/{ft.TOPIC}_papers.csv")}
    papers = [dict(r, abstract=abstracts[ft.key(r)]["abstract"]) for r in ft.read_csv(ft.CORE)
              if ft.key(r) in table]
    print(f"{len(papers)} papers with a PDF and an extraction row", flush=True)
    full = texts_of(papers)
    rows = [table[ft.key(p)] for p in papers]
    themes = [set(items(r["themes"])) for r in rows]
    platforms = [set(items(r["platforms"])) for r in rows]
    labels = [jaccard(themes), jaccard(platforms)]

    results = {}
    for model in MODELS:
        for kind in INPUTS:
            X = embeddings(model, kind, papers, full)
            results[(model, kind)] = X @ X.T
    n = len(papers)
    boots = [rng.integers(0, n, n) for _ in range(BOOT)]
    whole = np.arange(n)
    table_rows = {}
    for option, S in results.items():
        table_rows[option] = {"theme": pair_score(S, labels[:1], whole), "platform": pair_score(S, labels[1:], whole),
                              "score": pair_score(S, labels, whole),
                              "boot": np.array([pair_score(S, labels, b) for b in boots]),
                              "nn_theme": nearest_share(S, themes), "nn_platform": nearest_share(S, platforms)}
        print(f"  scored {option}", flush=True)
    best = max(table_rows, key=lambda o: table_rows[o]["score"])
    for o, t in table_rows.items():
        diff = t["boot"] - table_rows[best]["boot"]
        t["low"], t["high"] = np.percentile(diff, [2.5, 97.5])
        t["tied"] = t["low"] <= 0 <= t["high"] or o == best
    chosen = min((o for o, t in table_rows.items() if t["tied"]), key=lambda o: (MODELS[o[0]][0], INPUTS.index(o[1])))

    lines = ["# Which embedding describes the GLP-1 core papers best", "",
             f"{n} core papers with a PDF and a row in the extraction table. Score: how well the "
             "similarity of two papers' embeddings follows the overlap of their labels in the extraction table "
             "(Spearman, themes and platforms, mean of the two; 0 = unrelated). The rule is in the script's header.", "",
             "| Model | Input | Score | Themes | Platforms | Difference from the best (95% interval) | Nearest neighbour shares a theme | …a platform |",
             "|---|---|---|---|---|---|---|---|"]
    for o, t in sorted(table_rows.items(), key=lambda x: -x[1]["score"]):
        mark = " **(chosen)**" if o == chosen else (" (best)" if o == best else "")
        lines.append(f"| {o[0]}{mark} | {o[1]} | {t['score']:.3f} | {t['theme']:.3f} | {t['platform']:.3f} | "
                     f"{'—' if o == best else f'{t['low']:+.3f} to {t['high']:+.3f}'}{' (as good)' if t['tied'] and o != best else ''} | "
                     f"{t['nn_theme']:.0%} | {t['nn_platform']:.0%} |")
    lines += ["", f"**Chosen: {chosen[0]}, {chosen[1]}** (the smallest of the options as good as the best).", ""]

    X = embeddings(chosen[0], chosen[1], papers, full)
    lines += ["## Number of groups (Ward)", "", "| Groups | Silhouette | Stability (ARI, 80% subsamples) | Smallest group |", "|---|---|---|---|"]
    stab = {}
    for k in range(2, 21):
        g = cut(X, k)
        stab[k] = stability(X, k)
        lines.append(f"| {k} | {silhouette_score(X, g, metric='cosine'):.3f} | {stab[k][0]:.2f} ± {1.96 * stab[k][1]:.2f} | {min(Counter(g).values())} |")
    k = choose_k(stab)
    groups = cut(X, k)
    top = max((kk for kk in stab if kk >= 4), key=lambda kk: stab[kk][0])
    lines += ["", f"**{k} groups**: the fewest from 4 up as stable as the most stable number ({top} groups, "
              f"{stab[top][0]:.2f} ± {1.96 * stab[top][1]:.2f}); stability {stab[k][0]:.2f}.", ""]

    # The grouping of Soriano et al. (BERTopic's steps: UMAP to 5 dimensions, then HDBSCAN, which leaves
    # unplaced papers out as noise; settings chosen by the highest silhouette, as their Optuna search did,
    # here over a fixed grid), against ours (Ward), on their model and on the chosen one.
    def purity(g):
        """Mean label overlap of two papers in the same group, minus that of any two papers (themes, platforms)."""
        same = (g[:, None] == g[None, :]) & (g[:, None] >= 0)
        np.fill_diagonal(same, False)
        off = ~np.eye(n, dtype=bool)
        return [J[same].mean() - J[off].mean() for J in labels]

    def umap_hdbscan(E):
        import umap
        from sklearn.cluster import HDBSCAN
        best = None
        for nn in (5, 10, 15, 30):          # UMAP neighbours (BERTopic's default 15)
            R = umap.UMAP(n_neighbors=nn, n_components=5, min_dist=0.0, metric="cosine", random_state=0).fit_transform(E)
            for mcs in (5, 10, 15):         # smallest group (BERTopic's default 10)
                g = HDBSCAN(min_cluster_size=mcs).fit_predict(R)
                ok = g >= 0
                if len(set(g[ok])) >= 2:
                    s = silhouette_score(R[ok], g[ok])
                    if best is None or s > best[0]:
                        best = (s, nn, mcs, g, R)
        return best

    sor_kind = max(INPUTS, key=lambda i: table_rows[(SORIANO, i)]["score"])
    # The second embedding: their model, or, when their model is the chosen one, the best other option.
    other = (SORIANO, sor_kind) if chosen[0] != SORIANO else \
        max((o for o in table_rows if o[0] != SORIANO), key=lambda o: table_rows[o]["score"])
    lines += ["## Our grouping and that of Soriano et al. (2026)", "",
              f"Two embeddings, the chosen one and {other[0]} on the {other[1]} "
              f"({'their model, on its better input' if other[0] == SORIANO else 'the best-scoring other option, since their model is the chosen one'}), each grouped "
              "two ways: Ward (ours: the number of groups chosen as above) and UMAP + HDBSCAN (theirs: settings with the "
              "highest silhouette over n_neighbors 5/10/15/30 and smallest group 5/10/15). Silhouette in the original "
              "space for both; for HDBSCAN also in UMAP's space (what they report), without the papers left out. "
              "Label gain: how much more two papers of the same group share labels than any two papers.", "",
              "| Embedding | Grouping | Groups | Papers left out | Silhouette | Silhouette, UMAP space | Label gain, themes | …platforms |",
              "|---|---|---|---|---|---|---|---|"]
    for name, E in ((f"{chosen[0]}, {chosen[1]}", X), (f"{other[0]}, {other[1]}", embeddings(other[0], other[1], papers, full))):
        kw = k if E is X else choose_k({kk: stability(E, kk) for kk in range(4, 21)})
        gw = cut(E, kw)
        pt, pp = purity(gw)
        lines.append(f"| {name} | Ward, {kw} groups | {kw} | 0 | {silhouette_score(E, gw, metric='cosine'):.3f} | — | {pt:+.3f} | {pp:+.3f} |")
        best = umap_hdbscan(E)
        if best is None:
            lines.append(f"| {name} | UMAP + HDBSCAN | no grouping found | | | | | |")
            continue
        s, nn, mcs, gh, R = best
        ok = gh >= 0
        pt, pp = purity(gh)
        lines.append(f"| {name} | UMAP + HDBSCAN (neighbours {nn}, smallest {mcs}) | {len(set(gh[ok]))} | {(~ok).sum()} of {n} | "
                     f"{silhouette_score(E[ok], gh[ok], metric='cosine'):.3f} | {s:.3f} | {pt:+.3f} | {pp:+.3f} |")
    lines.append("")

    tsne = TSNE(2, metric="cosine", perplexity=30, init="pca", random_state=0).fit_transform(X)
    for g in sorted(set(groups)):
        members = [i for i in range(n) if groups[i] == g]
        pc = Counter(x for i in members for x in platforms[i]).most_common(4)
        tc = Counter(x for i in members for x in themes[i]).most_common(4)
        lines += [f"### Group {g}: {len(members)} papers", "",
                  f"- Platforms: {', '.join(f'{x} {c / len(members):.0%}' for x, c in pc)}",
                  f"- Themes: {', '.join(f'{x} {c / len(members):.0%}' for x, c in tc)}"]
        lines += [f"  - {papers[i]['title']} ({papers[i]['year']})" for i in sorted(members, key=lambda i: -(X[i] @ X[members].mean(axis=0)))]
        lines.append("")
    open(os.path.join(HERE, "glp1_on_social_media", "comparison.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")

    with open(os.path.join(HERE, "glp1_on_social_media", "groups.csv"), "w", encoding="utf-8-sig", newline="") as file:
        w = csv.writer(file)
        w.writerow(["group", "title", "year", "doi", "study_type", "platforms", "themes", "map_x", "map_y"])
        for i in sorted(range(n), key=lambda i: groups[i]):
            w.writerow([groups[i], papers[i]["title"], papers[i]["year"], papers[i]["doi"], rows[i]["study_type"],
                        "; ".join(sorted(platforms[i])), "; ".join(sorted(themes[i])), f"{tsne[i, 0]:.2f}", f"{tsne[i, 1]:.2f}"])

    data = [{"t": papers[i]["title"], "y": papers[i]["year"], "d": papers[i]["doi"], "g": int(groups[i]),
             "s": rows[i]["study_type"], "p": sorted(platforms[i]), "th": sorted(themes[i]),
             "x": round(float(tsne[i, 0]), 2), "yy": round(float(tsne[i, 1]), 2)} for i in range(n)]
    page = open(os.path.join(HERE, "templates", "map_template.html"), encoding="utf-8").read()
    page = page.replace("__DATA__", json.dumps(data)).replace("__TITLE__", html.escape(f"{chosen[0]}, {chosen[1]}, {k} groups")).replace(
        "__KEPT__", f"{trustworthiness(X, tsne, n_neighbors=10, metric='cosine'):.0%} of neighbours (PCA: "
        f"{trustworthiness(X, PCA(2).fit_transform(X), n_neighbors=10, metric='cosine'):.0%})")
    open(os.path.join(HERE, "glp1_on_social_media", "map_first_version.html"), "w", encoding="utf-8").write(page)
    print("\n".join(lines[:25]))


if __name__ == "__main__":
    main()
