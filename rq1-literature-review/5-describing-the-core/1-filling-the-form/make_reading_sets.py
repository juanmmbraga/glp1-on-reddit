# Name in the author's project: RQ1 - Literature review/7_human_review/check_exclusions.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""Human review of a platform reading set: checks <folder>/exclusions.csv and writes the final set.
Folders: one per platform label of the extraction table (see PLATFORM below), and no_full_text for the core papers without a full text. Input set = core papers (4_full_text_screening/glp1_on_social_media_core.csv)
whose platform column in the extraction table (5_characterization/extraction/extraction.csv) includes the platform; frozen in <folder>/input_set.csv.
<folder>/exclusions.csv, or exclusions_PROPOSED.csv until the author has reviewed the papers and renamed it (by hand; only papers a person confirmed to remove): doi, title, entered_core_at (title and abstract / full text / author;
checked against the core file), removed_from ('core', or '<platform> set' = stays in the core but is not a study of that platform), reason.
A core paper without an extraction row (no full text) may also be listed: it is not in the input set and is counted apart.
A DOI cited inside a reason is looked up and reported (in the core? in the set?); nothing about it is stored.
Writes <folder>/final_set.csv (input set minus exclusions) and counts.csv. Usage (from the review folder): python3 7_human_review/check_exclusions.py reddit"""
import csv, os, re, sys
csv.field_size_limit(10**9)
# folder: (name shown in removed_from, platform labels of the extraction table; None = core papers without an extraction row, that is, without a full text)
PLATFORM = {"reddit": ("Reddit", ["Reddit"]), "x_twitter": ("X/Twitter", ["X/Twitter"]), "google_trends": ("Google Trends", ["Google Trends"]),
            "literature": ("Literature", ["Literature"]), "tiktok": ("TikTok", ["TikTok"]), "youtube": ("YouTube", ["YouTube"]),
            "online_forums": ("Online forums", ["Online forums"]), "instagram": ("Instagram", ["Instagram"]), "facebook": ("Facebook", ["Facebook"]),
            "faers": ("FAERS", ["FAERS or other adverse-event reports"]), "other_search_data": ("Other search data", ["Other search data"]),
            "bilibili": ("Bilibili", ["Bilibili"]), "pubmed": ("PubMed", ["PubMed"]),
            "other_platforms": ("other platforms", ["Rednote", "Douyin", "ProQuest", "LinkedIn", "Telegram", "Blogs", "Kwai", "Weibo", "Online news media", "Wikipedia", "Google Scholar", "Scielo", "Bluesky", "GitHub"]),
            "no_full_text": ("no full text", None)}
folder = sys.argv[1] if len(sys.argv) > 1 else "reddit"; plat, LABELS = PLATFORM[folder]
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder); B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(B, "5_characterization/extraction"))
from summarize import items
def rd(p): return list(csv.DictReader(open(p, encoding="utf-8-sig")))
# a paper is identified by its DOI, or by its title when it has none (the extraction table keys no-DOI papers by title; the core file keys them by a title-year code)
core = {(r["doi"] or r["title"]): r for r in rd(os.path.join(B, "4_full_text_screening/glp1_on_social_media_core.csv"))}
STAGE = {"screening": "title and abstract", "full text, both models include": "full text", "your review": "author"}
inp = os.path.join(HERE, "input_set.csv")
if not os.path.exists(inp):
    table = rd(os.path.join(B, "5_characterization/extraction/extraction.csv"))
    if LABELS is None:
        have = {r["key"] for r in table}; rows = [(k, r["title"]) for k, r in core.items() if k not in have]
    else:
        rows = [(r["key"], r["title"]) for r in table if set(LABELS) & set(items(r["platforms"])) and r["key"] in core]
    with open(inp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["doi", "title"]); w.writerows(rows)
S = rd(inp); in_set = {r["doi"] for r in S}
# exclusions.csv (reviewed by the author) is used when it exists; until then the proposals in exclusions_PROPOSED.csv
EXC = os.path.join(HERE, "exclusions.csv") if os.path.exists(os.path.join(HERE, "exclusions.csv")) else os.path.join(HERE, "exclusions_PROPOSED.csv")
print("exclusions read from", os.path.basename(EXC))
E = rd(EXC); bad = []; seen = set()
for r in E:
    d = r["doi"].strip()
    if d not in core: bad.append(f"{d}: not in the core")
    elif r["entered_core_at"].strip() != STAGE[core[d]["selected_by"]]: bad.append(f"{d}: entered_core_at should be '{STAGE[core[d]['selected_by']]}'")
    if d in seen: bad.append(f"{d}: listed twice")
    seen.add(d)
    if r["removed_from"].strip() not in (("core",) if LABELS is None else ("core", f"{plat} set")): bad.append(f"{d}: removed_from must be 'core'" + ("" if LABELS is None else f" or '{plat} set'"))
    if not r["reason"].strip(): bad.append(f"{d}: reason is empty")
for r in E:
    for c in sorted(set(x.rstrip(".") for x in re.findall(r"10\.\d{4,9}/[^\s,;)\]]+", r["reason"]))):
        print(f"cited in the reason for {r['doi']}: {c}: " + ("in the core" if c in core else "NOT in the core") + (", in the set" if c in in_set else ", not in the set"))
final = [r for r in S if r["doi"] not in seen]
with open(os.path.join(HERE, "final_set.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["doi", "title"]); w.writerows([(r["doi"], r["title"]) for r in final])
outside = sum(r["doi"].strip() not in in_set for r in E); stage = lambda s: sum(r["entered_core_at"].strip() == s for r in E)
with open(os.path.join(HERE, "counts.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["input_set", "removed_from_core", "removed_from_set_only", "final_set", "removed_that_entered_at_title_and_abstract", "removed_that_entered_at_full_text", "removed_core_papers_outside_input_set"])
    w.writerow([len(S), sum(r["removed_from"].strip() == "core" for r in E), sum(r["removed_from"].strip() != "core" for r in E), len(final), stage("title and abstract"), stage("full text"), outside])
print(f"{plat}: input {len(S)}, removed from the core {sum(r['removed_from'].strip() == 'core' for r in E)}, from the set only {sum(r['removed_from'].strip() != 'core' for r in E)}, final {len(final)}")
if bad: print("PROBLEMS:\n " + "\n ".join(bad)); sys.exit(1)
