# Name in the author's project: RQ1 - Literature review/5_characterization/analyse_groupings.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""Analysis of the groupings made by every embedding option for the GLP-1 core (135 papers with a PDF and an extraction row).
For each of the 36 options (model x input) it takes (a) the option's own grouping (stability rule, glp1_local/compare/own_groups.json)
and (b) the Ward tree cut at fixed numbers of groups, so options can be compared at equal k. It measures: group sizes, silhouette,
label gain, how strongly each label (theme, platform, study type, year, drug) lines up with the groups (eta squared minus what a
random grouping of the same sizes gives), agreement between options (adjusted Rand index), and a consensus grouping from how
often two papers share a group. Writes glp1_on_social_media/groupings_analysis.md and consensus_groups.csv (titles, DOIs, labels: no abstracts).
Usage (from the review folder): ~/.venvs/glp1_clusters/bin/python 5_characterization/analyse_groupings.py"""
import csv, importlib.util, json, os
from collections import Counter
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score

B = os.getcwd(); P = os.path.join(B, "5_characterization"); OUT = os.path.join(P, "glp1_on_social_media")
spec = importlib.util.spec_from_file_location("ce", os.path.join(P, "compare_embeddings.py")); ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)
ft = ce.ft; csv.field_size_limit(10**9)
LOCAL = ce.LOCAL; NEWDIR = os.path.expanduser("~/glp1_local/new_models")
own = json.load(open(os.path.join(LOCAL, "own_groups.json"))); keys = own.pop("papers")
table = {r["key"]: r for r in ft.read_csv(ce.TABLE)}
abstracts = {ft.key(p): p for p in ft.read_csv(f"2_clean_and_filter/{ft.TOPIC}_papers.csv")}
papers = [dict(r, abstract=abstracts[ft.key(r)]["abstract"]) for r in ft.read_csv(ft.CORE) if ft.key(r) in table]
assert [ft.key(p) for p in papers] == keys, "paper order differs from own_groups.json"
rows = [table[k] for k in keys]; n = len(keys)
full = json.load(open(os.path.join(LOCAL, "texts.json")))

NEW = {"Harrier-OSS 0.6B (new, Mar 2026)": "harrier-oss-v1-0.6b", "Harrier-OSS 270M (new, Mar 2026)": "harrier-oss-v1-270m",
       "F2LLM-v2-1.7B (new, Mar 2026)": "F2LLM-v2-1.7B", "F2LLM-v2-1.7B + instruction (new)": "F2LLM-v2-1.7B + instruction",
       "Qwen3 4B + instruction (new)": "qwen3-embedding_4b + instruction", "Jina v5 Small, text-matching adapter (new, Feb 2026)": "jina-v5-text-small text-matching",
       "Jina v5 Small, clustering adapter (new, Feb 2026)": "jina-v5-text-small clustering", "SciTBERT-2025-CI, plain encoder (new, Oct 2026)": "SciTBERT-2025-CI"}

def vectors(model, kind):
    k = kind.replace(" ", "_")
    if model in NEW: return np.load(os.path.join(NEWDIR, f"vec_{NEW[model]}_{k}.npy"))
    return ce.embeddings(model, kind, papers, full)

def short(name):
    model, kind = name.split("|")
    for a, b in (("Harrier-OSS ", "Harrier "), (" (new, Mar 2026)", ""), (" (new, Feb 2026)", ""), (" (new, Oct 2026)", ""), (" (new)", ""),
                 ("qwen3-embedding:", "Qwen3 "), ("distiluse-base-multilingual-cased-v2", "distiluse"), (", plain encoder", ""), ("Jina v5 Small, ", "Jina v5 "),
                 (" adapter", ""), ("-2025-CI", "")):
        model = model.replace(a, b)
    return f"{model} / {'full' if kind == 'full text' else 'abs'}"

names = list(own)
X = {k: np.asarray(vectors(*k.split("|")), dtype=float) for k in names}
OWN = {k: np.array(v) for k, v in own.items()}
KFIX = [5, 13]   # 5 = what BGE-M3's rule gave and the user found intuitive; 13 = median of the options' own group counts
med = int(np.median([len(set(g)) for g in OWN.values()]))
FIX = {k: {kk: ce.cut(X[k], kk) for kk in KFIX} for k in names}

# ---- labels --------------------------------------------------------------------------------------------------------
from summarize import items
themes = [set(items(r["themes"])) for r in rows]; plats = [set(items(r["platforms"])) for r in rows]; drugs = [set(items(r["drugs"])) for r in rows]
J = [ce.jaccard(themes), ce.jaccard(plats)]
tcount = Counter(t for s in themes for t in s); pcount = Counter(t for s in plats for t in s)
labels = {}
for t, c in tcount.items():
    if c >= 8: labels[f"theme: {t}"] = np.array([t in s for s in themes], float)
for t, c in pcount.items():
    if c >= 8: labels[f"platform: {t}"] = np.array([t in s for s in plats], float)
labels["study type: review"] = np.array([r["study_type"].strip().lower() == "review" for r in rows], float)
labels["study type: thesis"] = np.array([r["study_type"].strip().lower() == "thesis" for r in rows], float)
labels["year: 2024 or earlier"] = np.array([int(r["year"]) <= 2024 for r in rows], float)
labels["year: 2026"] = np.array([int(r["year"]) == 2026 for r in rows], float)
for d in ("tirzepatide", "liraglutide", "exenatide"):
    labels[f"drug: {d}"] = np.array([d in s for s in drugs], float)
labels["drug: semaglutide not named"] = np.array(["semaglutide" not in s for s in drugs], float)
import re
STOP = set("the and of to in is that for with are was were this by as on from".split())
def english_ratio(k):
    w = re.findall(r"[a-zà-ú]+", full[k].lower()[:20000]); return sum(x in STOP for x in w) / max(len(w), 1)
er = np.array([english_ratio(k) for k in keys])
labels["language: not English (stop-word share below 0.05)"] = (er < 0.05).astype(float)   # clear gap in the data: 0.035 then 0.072
labels["text length (log characters; continuous)"] = np.log([len(full[k]) for k in keys])
labels["one platform only"] = np.array([len(s) == 1 for s in plats], float)

def eta2(y, g):
    v = y.var()   # for 0/1 labels this is p(1-p)
    if v == 0: return 0.0
    return sum((g == c).sum() * (y[g == c].mean() - y.mean()) ** 2 for c in set(g)) / (n * v)

def excess(y, g): return eta2(y, g) - (len(set(g)) - 1) / (n - 1)

def gain(g):
    same = g[:, None] == g[None, :]; np.fill_diagonal(same, False); off = ~np.eye(n, dtype=bool)
    return [j[same].mean() - j[off].mean() for j in J]

def sil(Xm, g): return silhouette_score(Xm, g, metric="cosine") if 1 < len(set(g)) < n else float("nan")

out = ["# How the embeddings group the GLP-1 core: analysis of the groupings", "",
       f"{n} papers (the GLP-1 core with a PDF and a row in the extraction table); {len(names)} options (embedding model x input: abstract or cleaned full text). "
       "Generated by `analyse_groupings.py`; labels come from the extraction table (Gemma 4 12B, checked in aggregate, not paper by paper), so every statement about 'what a group is about' is a description of the labels, not a judgement of the papers.", "",
       "Two kinds of grouping are used. **Own** = the option's Ward tree cut by the stability rule of `compare_embeddings.py` (4 to 20 groups). "
       f"**Fixed** = the same tree cut at {KFIX[0]} groups (what BGE-M3's own rule gave, and what looked intuitive) and at {KFIX[1]} (median of the own counts: {med}), so options can be compared at equal k.", ""]

# ---- 1. per option ---------------------------------------------------------------------------------------------------
out += ["## 1. Each option's own grouping", "", "| Option | Groups | Largest group | Smallest | Silhouette (own) | Silhouette at 5 | Label gain themes / platforms (own) |", "|---|---|---|---|---|---|---|"]
stat = {}
for k in names:
    g = OWN[k]; c = Counter(g); t, p = gain(g)
    stat[k] = dict(k=len(c), big=max(c.values()), small=min(c.values()), sil=sil(X[k], g), sil5=sil(X[k], FIX[k][5]), gt=t, gp=p)
    s = stat[k]; out.append(f"| {short(k)} | {s['k']} | {s['big']} ({s['big']/n:.0%}) | {s['small']} | {s['sil']:.3f} | {s['sil5']:.3f} | {s['gt']:+.3f} / {s['gp']:+.3f} |")
ks = [s["k"] for s in stat.values()]
out += ["", f"Own group counts run from {min(ks)} to {max(ks)} (median {med}). Options with few groups usually have one big catch-all group (largest group 40% or more of the papers); options with many groups have small, tight ones. "
        "The stability rule picks the *fewest* groups as stable as the most stable cut, so a low count means the tree is only stable at a coarse level, not that the embedding saw 'five topics'.", ""]

# ---- 2. agreement -------------------------------------------------------------------------------------------------------
def agree(level):
    return np.array([[ari(level(a), level(b)) for b in names] for a in names])
out += ["## 2. Do the options agree?", "", "Adjusted Rand index between two groupings (1 = identical, 0 = chance). Mean over all pairs of options:", ""]
res = {}
for lab, lv in (("own", lambda k: OWN[k]), (f"fixed {KFIX[0]}", lambda k: FIX[k][5]), (f"fixed {KFIX[1]}", lambda k: FIX[k][13])):
    M = agree(lv); iu = np.triu_indices(len(names), 1); res[lab] = M
    out.append(f"- {lab}: mean {M[iu].mean():.2f}, range {M[iu].min():.2f} to {M[iu].max():.2f}")
M5, M13 = res[f"fixed {KFIX[0]}"], res[f"fixed {KFIX[1]}"]
out += ["", "**Most typical options** (highest mean agreement with the others, at fixed 5 and 13): these are the groupings closest to what most options say, not necessarily the best ones.", "",
        "| Option | mean ARI at 5 | mean ARI at 13 | Silhouette at 5 |", "|---|---|---|---|"]
m5 = (M5.sum(1) - 1) / (len(names) - 1); m13 = (M13.sum(1) - 1) / (len(names) - 1)
for i in np.argsort(-(m5 + m13))[:10]:
    out.append(f"| {short(names[i])} | {m5[i]:.2f} | {m13[i]:.2f} | {stat[names[i]]['sil5']:.3f} |")
out += ["", "**Same model, abstract versus full text** (ARI at 5 / at 13): "]
pairs = []
for k in names:
    m, kind = k.split("|")
    if kind == "abstract" and f"{m}|full text" in names:
        a, b = names.index(k), names.index(f"{m}|full text"); pairs.append((short(k).split(" / ")[0], M5[a, b], M13[a, b]))
out.append(", ".join(f"{a} {x:.2f}/{y:.2f}" for a, x, y in pairs) + f". Mean {np.mean([p[1] for p in pairs]):.2f}/{np.mean([p[2] for p in pairs]):.2f}, "
           f"against {M5[np.triu_indices(len(names),1)].mean():.2f}/{M13[np.triu_indices(len(names),1)].mean():.2f} for any two options: changing the input changes the grouping about as much as changing the model.")

# ---- 3. traits ------------------------------------------------------------------------------------------------------------
out += ["", "## 3. What do the groups line up with?", "",
        "For each label, eta squared of the grouping (share of the label's variance explained by group membership) minus the value a random grouping of the same sizes would give, averaged over the options. "
        "Language and text length come from the cleaned full text the embedding read. Positive = groups concentrate that label. 'Options above chance' = options (of 36) whose excess is above 0.", "",
        "| Label | Papers | mean excess at 5 | mean excess at 13 | mean excess, own | Options above chance (at 13) |", "|---|---|---|---|---|---|"]
trait = []
for lab, y in labels.items():
    e5 = np.mean([excess(y, FIX[k][5]) for k in names]); e13 = [excess(y, FIX[k][13]) for k in names]; eo = np.mean([excess(y, OWN[k]) for k in names])
    trait.append((lab, ('-' if y.max() > 1 else int(y.sum())), e5, np.mean(e13), eo, sum(v > 0 for v in e13)))
for t in sorted(trait, key=lambda t: -t[3]):
    out.append(f"| {t[0]} | {t[1]} | {t[2]:+.3f} | {t[3]:+.3f} | {t[4]:+.3f} | {t[5]} |")

# ---- 4. consensus ---------------------------------------------------------------------------------------------------------------
def coassoc(level):
    C = np.zeros((n, n))
    for k in names:
        g = level(k); C += g[:, None] == g[None, :]
    return C / len(names)
Cown, C5, C13 = coassoc(lambda k: OWN[k]), coassoc(lambda k: FIX[k][5]), coassoc(lambda k: FIX[k][13])
Cmean = (Cown + C5 + C13) / 3
Z = linkage(squareform(1 - Cown, checks=False), "average")
heights = Z[::-1, 2]   # heights[i]: merge that goes from i+2 to i+1 groups
gaps = {k: heights[k - 2] - heights[k - 1] for k in range(2, 16)}   # gap when leaving k groups for k-1... larger = k groups are well separated
kcons = max((k for k in gaps if k >= 3), key=lambda k: gaps[k])
cons = fcluster(Z, kcons, "maxclust")
out += ["", "## 4. Consensus: which papers are put together by most options?", "",
        f"Co-association = share of the {len(names)} options (own groupings) that put two papers in the same group. Average-linkage tree on 1 - co-association. "
        f"The number of consensus groups is where the tree's merge height falls most steeply between neighbouring cuts (3 or more groups): **{kcons} groups**. "
        "Gaps by number of groups: " + ", ".join(f"{k}: {gaps[k]:.3f}" for k in range(3, 16)) + ". The gaps are all small (the tree has no sharp level), so the consensus groups are a description, not a finding that there are exactly this many topics.", ""]

order = sorted(set(cons), key=lambda c: -(cons == c).sum())
rank = {c: i + 1 for i, c in enumerate(order)}
cgroup = np.array([rank[c] for c in cons])
def top(sets, idx, k=4, minshare=0.0):
    cnt = Counter(t for i in idx for t in sets[i]); allc = Counter(t for s in sets for t in s)
    return "; ".join(f"{t} {c/len(idx):.0%} (all {allc[t]/n:.0%})" for t, c in cnt.most_common(k))
for c in range(1, kcons + 1):
    idx = [i for i in range(n) if cgroup[i] == c]
    inner = Cown[np.ix_(idx, idx)]; inner = (inner.sum() - len(idx)) / max(len(idx) * (len(idx) - 1), 1)
    out += [f"### Consensus group {c} ({len(idx)} papers, mean co-association inside {inner:.2f})", "",
            f"- Platforms: {top(plats, idx)}", f"- Themes: {top(themes, idx, 5)}",
            f"- Study types: {', '.join(f'{t} {v}' for t, v in Counter(rows[i]['study_type'].strip().lower() for i in idx).most_common(3))}; years: {', '.join(f'{y} {v}' for y, v in sorted(Counter(rows[i]['year'] for i in idx).items()))}",
            f"- Drugs named: {top(drugs, idx, 3)}", "- Papers most typical of the group (highest mean co-association with the rest of it): " + "; ".join(
                rows[i]["title"][:90] for i in sorted(idx, key=lambda i: -Cown[i, idx].mean())[:5]), ""]

# bridges: papers whose co-association with their own group is not clearly above that with the best other group
bridge = []
for i in range(n):
    own_c = np.mean([Cown[i, j] for j in range(n) if j != i and cgroup[j] == cgroup[i]]) if (cgroup == cgroup[i]).sum() > 1 else 0
    other = max((np.mean(Cown[i, cgroup == c]) for c in set(cgroup) if c != cgroup[i]), default=0)
    bridge.append((own_c - other, i))
bridge.sort()
out += ["### Papers the options do not agree about (smallest margin between their own consensus group and the nearest other one)", ""]
out += [f"- {rows[i]['title'][:100]} ({rows[i]['year']}; group {cgroup[i]}; margin {m:+.2f})" for m, i in bridge[:8]]

# tight nuclei: pairs together in at least 90% of own groupings
tight = (Cown >= 0.9); np.fill_diagonal(tight, False)
from scipy.sparse.csgraph import connected_components
nc, lab = connected_components(tight, directed=False)
big = [c for c in range(nc) if (lab == c).sum() >= 3]
out += ["", f"### Tight nuclei: papers put together by at least 90% of the options ({len(big)} sets of 3 or more)", ""]
for c in sorted(big, key=lambda c: -(lab == c).sum()):
    idx = [i for i in range(n) if lab[i] == c]
    out.append(f"- {len(idx)} papers, consensus group {Counter(cgroup[idx]).most_common(1)[0][0]}; platforms {top(plats, idx, 2)}; themes {top(themes, idx, 2)}; e.g. " + "; ".join(rows[i]["title"][:70] for i in idx[:3]))


# ---- 5. separation without label agreement ------------------------------------------------------------------------------------
out += ["", "## 5. Options that separate the papers clearly but not along the labels", "",
        "Silhouette (how far each paper is from the next group relative to its own) against label gain: the options with the highest silhouette at 5 groups are not the ones whose groups follow themes and platforms. "
        "For each, what the 5 groups are over-represented in (labels where a group holds at least 2x the overall share, with at least 4 papers):", ""]
cont = {"short text (shortest quarter of the cleaned texts)": (np.array([len(full[k]) for k in keys]) < np.percentile([len(full[k]) for k in keys], 25)).astype(float)}
allb = dict(labels); allb.update(cont)
for k in sorted(names, key=lambda k: -stat[k]["sil5"])[:6]:
    g = FIX[k][5]; out.append(f"- **{short(k)}** (silhouette {stat[k]['sil5']:.3f}, label gain at 5: themes {gain(g)[0]:+.3f}, platforms {gain(g)[1]:+.3f}); group sizes {sorted(Counter(g).values(), reverse=True)}:")
    for c in sorted(set(g), key=lambda c: -(g == c).sum()):
        m = g == c; hits = [(lab, int((y[m] > 0).sum() if lab in cont or y.max() <= 1 else 0), (y[m].mean() / y.mean()) if y.mean() else 0) for lab, y in allb.items() if y.max() <= 1]
        hits = [h for h in hits if h[1] >= 4 and h[2] >= 2]
        out.append(f"  - {m.sum()} papers: " + ("; ".join(f"{l} ({c_} of {int(allb[l].sum())})" for l, c_, _ in sorted(hits, key=lambda h: -h[2])[:3]) or "no label at 2x"))

open(os.path.join(OUT, "groupings_analysis.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
with open(os.path.join(OUT, "consensus_groups.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["consensus_group", "key", "title", "year", "platforms", "themes", "mean_coassociation_inside"])
    for i in sorted(range(n), key=lambda i: (cgroup[i], -Cown[i, cgroup == cgroup[i]].mean())):
        w.writerow([cgroup[i], keys[i], rows[i]["title"], rows[i]["year"], rows[i]["platforms"], rows[i]["themes"], f"{(Cown[i, cgroup == cgroup[i]].sum() - 1) / max((cgroup == cgroup[i]).sum() - 1, 1):.2f}"])
print("done:", kcons, "consensus groups")
