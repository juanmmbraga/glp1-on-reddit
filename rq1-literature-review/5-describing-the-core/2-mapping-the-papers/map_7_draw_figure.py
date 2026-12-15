# Name in the author's project: RQ1 - Literature review/5_characterization/make_map_figure.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""The thesis map as a figure for the final report (Appendix C), drawn in TikZ so it needs no plotting library.

Reads the map page's data (~/glp1_local/new_models/page_data_glp1.json, written by new_models/build_maps.py):
the 2D t-SNE positions of Qwen3-Embedding 4B on the full text, its own groups (Ward, stability rule) and the
platform labels of the extraction form. The map is turned a quarter turn to fit a column (a t-SNE map's
orientation means nothing). Two versions:

  platforms  one marker per paper, coloured by platform (colour-blind-safe Okabe-Ito colours) and with one shape
             per platform, so it reads in black and white; each group's number in grey at the centre of its papers.
  groups     one marker per paper in its group's colour (the map page's colours) and one of five shapes, cycled so
             that each group has its own colour and shape; each group's number in a small box at the centre of its
             papers, and the groups' names under the map, in two columns of one line each (short names). Each name
             comes from the form's labels by the rule in group_names().

Usage (from the review folder):
  ~/.venvs/glp1_review_pipeline/bin/python 5_characterization/make_map_figure.py OUT.tex [platforms|groups]
  MAP_FINAL=1 for the map of the papers left after the reading (30 Nov 2026; data from make_core_map_final.py)
"""
import json, os, sys

FINAL = os.environ.get("MAP_FINAL") == "1"   # 30 Nov 2026: the map of the papers left after the reading (make_core_map_final.py)
DATA = os.path.expanduser("~/glp1_local/new_models/page_data_glp1_final.json" if FINAL else "~/glp1_local/new_models/page_data_glp1.json")
OWN = os.path.expanduser("~/glp1_local/compare/own_groups_final.json" if FINAL else "~/glp1_local/compare/own_groups.json")
MODEL, INPUT = "qwen3-embedding:4b", "full text"
MODE = sys.argv[2] if len(sys.argv) > 2 else "platforms"
COLOURS = {   # Okabe-Ito; "other sources only" is grey so that the four named platforms stand out
    "Reddit": "D55E00", "TikTok": "0072B2", "Google Trends": "E69F00", "X/Twitter": "009E73",
    "several of these four": "CC79A7", "other sources only": "999999"}
SHAPES = {"Reddit": "circle", "TikTok": "square", "Google Trends": "triangle", "X/Twitter": "diamond",
          "several of these four": "down", "other sources only": "small"}
ORDER = ["Reddit", "TikTok", "Google Trends", "X/Twitter", "several of these four", "other sources only"]
LEGEND = {"several of these four": "several of the four", "other sources only": "other sources"}
GROUP_COLOURS = ["1f77b4", "ff7f0e", "2ca02c", "d62728", "9467bd", "8c564b", "e377c2", "17becf", "bcbd22", "7f7f7f",
                 "393b79", "ad494a", "637939", "7b4173", "3182bd", "e6550d", "31a354", "756bb1", "636363", "843c39"]   # the map page's colours
SCALE = 3.9   # cm per unit: the positions lie in about -1..1, so the map is about 7.8 cm wide (one column)
R = 2.7 / 28.45 / SCALE   # marker radius: 2.7 pt, in map units (1.9 pt until 30 Nov 2026)

d = json.load(open(DATA))
m = next(x for x in d["models"] if x["name"] == MODEL and x["sub"] == INPUT)
plat = next(c for c in d["colorings"] if c["label"] == "Platform")
groups, cats, idx = m["og"], plat["cats"], plat["idx"]
xy = [(y, -x) for x, y in m["xy"]]   # a quarter turn
assert len(xy) == len(groups) == len(idx) == len(d["titles"]), "page data lengths differ"
cname = lambda c: "map" + "".join(ch for ch in c if ch.isalnum())


def marker(x, y, shape, colour, r=R):
    """A filled marker with a thin dark outline (so light colours still show in grey)."""
    style = r"fill=%s,draw=black!75,line width=0.25pt" % colour
    if shape in ("circle", "small"):
        return r"\filldraw[%s] (%.3f,%.3f) circle[radius=%.4f];" % (style, x, y, r * (0.7 if shape == "small" else 1))
    pts = {"square": [(-.88, -.88), (.88, -.88), (.88, .88), (-.88, .88)],
           "triangle": [(0, 1.25), (1.1, -.72), (-1.1, -.72)],
           "down": [(0, -1.25), (1.1, .72), (-1.1, .72)],
           "diamond": [(0, 1.3), (1.05, 0), (0, -1.3), (-1.05, 0)]}[shape]
    return r"\filldraw[%s] " % style + " -- ".join("(%.4f,%.4f)" % (x + a * r, y + b * r) for a, b in pts) + " -- cycle;"


THEME_SHORT = {   # short names, so that each group's name fits one line in two columns under the map
    "methods for analysing online data (AI, NLP)": "Methods", "public interest and search trends": "Searches",
    "information quality and misinformation": "Misinformation", "advertising, marketing and influencers": "Advertising",
    "side effects and safety": "Side effects", "body image, stigma and weight norms": "Body image",
    "off-label or cosmetic use": "Off-label use", "alcohol and substance use": "Substance use",
    "aesthetic and dermatologic effects": "Aesthetics", "sexual and reproductive health": "Sexual health",
    "patient experiences and adherence": "Experiences", "mental health and eating disorders": "Mental health",
    "cost, access and shortages": "Cost, access", "compounded or grey-market drugs": "Compounded drugs"}
PLATFORM_SHORT = {"FAERS or other adverse-event reports": "FAERS", "Online forums": "forums", "Other search data": "other search data"}


def group_names():
    """A name for each group, by a fixed rule on the extraction form's labels: the theme, and then the platform, held
    by the most papers of the group among the labels that are both held by at least half of its papers and more common
    in it than in the whole core (ties broken by how much more common). A group with no such platform is named by its
    theme alone. Reads own_groups.json (the paper order of the map) and consensus_groups.csv (each paper's labels)."""
    import csv
    from collections import Counter
    own = json.load(open(OWN))
    assert own[f"{MODEL}|{INPUT}"] == groups, "own_groups.json and the page data give different groups"
    rows = {r["key"]: r for r in csv.DictReader(open("5_characterization/glp1_on_social_media/consensus_groups.csv", encoding="utf-8-sig"))}
    papers = [rows[k] for k in own["papers"]]
    assert all(p["title"].strip().lower()[:40] == t.strip().lower()[:40] for p, t in zip(papers, d["titles"])), "paper order differs"
    split = lambda s: {t.strip() for t in s.split(";") if t.strip()}
    names = {}
    for col, short in (("themes", THEME_SHORT), ("platforms", PLATFORM_SHORT)):
        sets = [split(p[col]) for p in papers]
        overall = Counter(t for s in sets for t in s)
        for g in sorted(set(groups)):
            members = [i for i, gg in enumerate(groups) if gg == g]
            here = Counter(t for i in members for t in sets[i])
            cands = [(here[t], here[t] / len(members) / (overall[t] / len(papers)), t) for t in here
                     if here[t] / len(members) >= 0.5 and here[t] / len(members) > overall[t] / len(papers)]
            if cands:
                t = max(cands)[2]
                names[g] = (names[g] + r" $\cdot$ " if g in names else "") + short.get(t, t)
    return names


out = [f"% Made by 5_characterization/make_map_figure.py ({MODE}) from {os.path.basename(DATA)}: {MODEL}, {INPUT}, "
       f"{len(xy)} papers, {len(set(groups))} groups. Do not edit by hand.",
       r"\begin{tikzpicture}[x=%.2fcm,y=%.2fcm]" % (SCALE, SCALE)]
# a thin frame around the map, so its edges are clear (padding: 0.06 map units, about 2.3 mm)
FX0, FX1 = min(p[0] for p in xy) - 0.06, max(p[0] for p in xy) + 0.06
FY0, FY1 = min(p[1] for p in xy) - 0.06, max(p[1] for p in xy) + 0.06
out.append(r"\draw[black!45,line width=0.4pt] (%.3f,%.3f) rectangle (%.3f,%.3f);" % (FX0, FY0, FX1, FY1))
centres = {}
for g in sorted(set(groups)):
    pts = [p for p, gg in zip(xy, groups) if gg == g]
    centres[g] = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts), pts)

if MODE == "platforms":
    for name, hexc in COLOURS.items():
        out.append(r"\definecolor{%s}{HTML}{%s}" % (cname(name), hexc))
    for c in ["other sources only", "several of these four", "X/Twitter", "Google Trends", "TikTok", "Reddit"]:   # named platforms on top
        k = cats.index(c)
        out += [marker(x, y, SHAPES[c], cname(c)) for (x, y), i in zip(xy, idx) if i == k]
    for g, (cx, cy, _) in centres.items():
        out.append(r"\node[text=black!65,fill=white,fill opacity=0.75,text opacity=1,inner sep=0.8pt,font=\scriptsize\bfseries] at (%.3f,%.3f) {%d};" % (cx, cy, g))
    legend = [(LEGEND.get(c, c), SHAPES[c], cname(c)) for c in ORDER]
else:
    for g in sorted(set(groups)):
        out.append(r"\definecolor{grp%d}{HTML}{%s}" % (g, GROUP_COLOURS[(g - 1) % len(GROUP_COLOURS)]))
    GSHAPE = ["circle", "square", "triangle", "diamond", "down"]   # cycled, so each group has its own colour and shape
    gshape = lambda g: GSHAPE[(g - 1) % len(GSHAPE)]
    for (x, y), g in zip(xy, groups):   # one marker per paper, in its group's colour and shape
        out.append(marker(x, y, gshape(g), "grp%d" % g))
    for g, (cx, cy, _) in centres.items():   # each group's number at the centre of its papers
        out.append(r"\node[text=black,fill=white,fill opacity=0.85,text opacity=1,draw=grp%d,line width=0.4pt,rounded corners=1pt,inner sep=1pt,font=\small\bfseries] at (%.3f,%.3f) {%d};" % (g, cx, cy, g))
    names = group_names()
    legend = [(r"\textbf{%d} %s" % (g, names[g]), gshape(g), "grp%d" % g) for g in sorted(set(groups))]

# legend: platforms below the map, in two rows of three; groups to the right of the map, numbered down each column
ymin, x0 = FY0 - 0.14, FX0
if MODE == "platforms":
    for n, (label, shape, colour) in enumerate(legend):
        col, row = n % 3, n // 3
        x, y = x0 + col * 0.72, ymin - row * 0.13
        out.append(marker(x, y, shape, colour, R * 1.15))
        out.append(r"\node[anchor=west,font=\scriptsize,inner sep=1pt] at (%.2f,%.2f) {%s};" % (x + 0.035, y, label))
else:   # the group names under the map, centred on it, in two left-aligned columns of one line each, numbered down each column
    inline = lambda shape, colour: r"\tikz[baseline=-0.55ex,x=%.2fcm,y=%.2fcm]{%s}" % (SCALE, SCALE, marker(0, 0, shape, colour, R * 1.1))
    cell = lambda e: r"%s\,%s" % (inline(e[1], e[2]), e[0])
    rows = (len(legend) + 1) // 2
    lines = [cell(legend[r]) + " & " + (cell(legend[r + rows]) if r + rows < len(legend) else "") + r" \\" for r in range(rows)]
    out.append(r"\node[anchor=north,inner sep=0pt,font=\scriptsize] at (%.3f,%.2f) {\renewcommand{\arraystretch}{1.15}"
               r"\begin{tabular}{@{}l@{\hspace{0.35cm}}l@{}}" % ((FX0 + FX1) / 2, FY0 - 0.05) + "\n".join(lines) + r"\end{tabular}};")
out.append(r"\end{tikzpicture}")
open(sys.argv[1], "w").write("\n".join(out) + "\n")
print(f"wrote {sys.argv[1]} ({MODE}): {len(xy)} papers, {len(set(groups))} groups")
