# Name in the author's project: RQ1 - Literature review/5_characterization/extraction/summarize.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
summarize.py - joins the extraction table with the groups by meaning and counts what the GLP-1 core
papers did: platforms, themes, methods, drugs, study types, years, and the papers under each.

A paper with several platforms or themes counts under each (that is the point of the table).
Platform and theme names are taken as the model wrote them, after small spelling merges
(for example "Tik Tok" and "TikTok").

Reads 5_characterization/extraction/extraction.csv and
exploration/glp1_embedding_clusters/fulltext_clusters.csv.
Writes 5_characterization/extraction/table_summary.md and table_with_groups.csv (no abstracts or full text).

Usage (from the review folder):  ~/.venvs/glp1_clusters/bin/python 5_characterization/extraction/summarize.py
"""
import csv, os, re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
GROUPS = os.path.join(HERE, "..", "..", "exploration", "glp1_embedding_clusters", "fulltext_clusters.csv")
MERGE = {"tiktok": "TikTok", "tik tok": "TikTok", "twitter": "X/Twitter", "x": "X/Twitter", "x (twitter)": "X/Twitter",
         "google": "Google Trends", "google trends": "Google Trends", "youtube": "YouTube", "reddit": "Reddit",
         "instagram": "Instagram", "facebook": "Facebook",
         # brand names and misspellings the model left in the drugs column, merged into the generic name
         "saxenda": "liraglutide", "victoza": "liraglutide", "liraglutide (class)": "liraglutide",
         "trizepatide": "tirzepatide", "semaglutin": "semaglutide", "xenical": "orlistat", "alli": "orlistat",
         "orlistate": "orlistat", "belviq": "lorcaserin", "contrave": "bupropion-naltrexone",
         "phentermine-topiramate": "phentermine/topiramate"}


def items(value):
    out = []
    for item in (value or "").split("; "):
        item = item.strip()
        if item and item.lower() not in ("not stated", "none", "[]"):
            out.append(MERGE.get(item.lower(), item.lower() if item[:1].islower() or item.lower() in MERGE.values() else item))
    return list(dict.fromkeys(out))


def main():
    csv.field_size_limit(10**9)
    rows = list(csv.DictReader(open(os.path.join(HERE, "extraction.csv"), encoding="utf-8-sig")))
    groups = {r["doi"] or r["title"]: r["fulltext_group"] for r in csv.DictReader(open(GROUPS, encoding="utf-8-sig"))}
    for r in rows:
        r["fulltext_group"] = groups.get(r["doi"] or r["title"], "")
    lines = ["# GLP-1 on social media: what the core papers did (extraction table, exploration)", "",
             f"{len(rows)} papers with a PDF, read by Gemma 4 12B on this computer. A paper with several platforms or "
             "themes counts under each. These are a model's drafts: check them while reading.", ""]
    for field, title in (("study_type", "Study type"), ("platforms", "Platforms and data sources"),
                         ("themes", "Themes"), ("drugs", "Drugs"), ("methods", "Methods")):
        count = Counter(i for r in rows for i in (items(r[field]) if field != "study_type" else [r[field]]))
        shown = count.most_common(25 if field != "methods" else 30)
        lines += [f"## {title}", "", "| | Papers |", "|---|---|"] + [f"| {k} | {n} |" for k, n in shown]
        if len(count) > len(shown):
            lines.append(f"| ({len(count) - len(shown)} others, each in fewer papers) | |")
        lines.append("")
    by_year = Counter(r["year"] for r in rows)
    lines += ["## Years", "", ", ".join(f"{y}: {n}" for y, n in sorted(by_year.items())), ""]
    pair = Counter((p, t) for r in rows for p in items(r["platforms"]) for t in items(r["themes"]))
    lines += ["## Platform × theme (the 25 most common pairs)", "", "| Platform | Theme | Papers |", "|---|---|---|"]
    lines += [f"| {p} | {t} | {n} |" for (p, t), n in pair.most_common(25)] + [""]
    multi = sum(len(items(r["platforms"])) > 1 for r in rows)
    lines += [f"Papers with more than one platform or data source: {multi} of {len(rows)}.", ""]
    lines += ["## Papers by theme", ""]
    by_theme = defaultdict(list)
    for r in rows:
        for t in items(r["themes"]) or ["(no theme)"]:
            by_theme[t].append(r)
    for t, members in sorted(by_theme.items(), key=lambda x: -len(x[1])):
        lines += [f"### {t} ({len(members)})", ""]
        lines += [f"- {r['title']} ({r['year']}) — {'; '.join(items(r['platforms'])) or 'no platform'}; "
                  f"{r['sample_size']}" for r in sorted(members, key=lambda r: r["year"])]
        lines.append("")
    open(os.path.join(HERE, "table_summary.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    cols = ["fulltext_group"] + [c for c in rows[0] if c not in ("fulltext_group", "key")]
    with open(os.path.join(HERE, "table_with_groups.csv"), "w", encoding="utf-8-sig", newline="") as file:
        w = csv.DictWriter(file, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (int(r["fulltext_group"] or 99), r["title"])))
    print("\n".join(lines[:60]))


if __name__ == "__main__":
    main()
