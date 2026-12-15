# Name in the author's project: RQ1 - Literature review/4_full_text_screening/read_with_models/cut_counts.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""cut_counts.py - where could the 40,000-character cut of the full-text step matter?

For each paper read on the full text (glp1_on_social_media_full_text_results.csv, full_text_read=yes), counts
GLP-1 drug names and platform words (Reddit, TikTok, social media...) in the text before and after the cut
that screen_fulltext.py applies. A paper is relevant only if it meets both the drug and the online-content
criteria, so drug names after the cut matter only where platform words come with them.

Run from the review folder:
  ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/read_with_models/cut_counts.py .
Writes 4_full_text_screening/read_with_models/cut_counts.csv (counts only, no text) and prints the long texts.
(Written 15 Nov 2026 for the final report's Appendix A-F; the earlier counts in texts_check.csv used another
term list and an older set of texts.)"""
import csv, os, re, sys, unicodedata
ROOT = sys.argv[1]
CUT = 40000
def norm(s): return re.sub(r"\W+", " ", unicodedata.normalize("NFKD", s.lower()).encode("ascii","ignore").decode()).strip()
DRUG = re.compile(r"\b(semaglutid[ea]?|tirzepatid[ea]?|liraglutid[ea]?|dulaglutid[ea]?|exenatid[ea]?|retatrutid[ea]?|cagrisema|ozempic|wegovy|mounjaro|zepbound|rybelsus|saxenda|victoza|trulicity|glp-?1)\b", re.I)
PLAT = re.compile(r"\b(reddit|subreddits?|tiktok|instagram|facebook|twitter|tweets?|youtube|social media|redes sociais|redes sociales|reseaux sociaux|online forums?|hashtags?|google trends)\b", re.I)
res = list(csv.DictReader(open(f"{ROOT}/4_full_text_screening/glp1_on_social_media_full_text_results.csv", encoding="utf-8-sig")))
files = list(csv.DictReader(open(f"{ROOT}/4_full_text_screening/get_full_texts/files_check.csv", encoding="utf-8-sig")))
by_doi = {f["doi"].lower(): f for f in files if f["doi"] and f["file"]}
by_title = {norm(f["title"])[:40]: f for f in files if f["file"]}
rows, missing = [], []
for r in res:
    if r["full_text_read"] != "yes": continue
    f = by_doi.get(r["doi"].lower()) if r["doi"] else None
    f = f or by_title.get(norm(r["title"])[:40])
    path = f and f"{ROOT}/4_full_text_screening/private_do_not_publish/texts/{os.path.splitext(os.path.basename(f['file']))[0]}.txt"
    if not path or not os.path.exists(path): missing.append(r["title"][:60]); continue
    t = open(path, encoding="utf-8").read()
    a, b = t[:CUT], t[CUT:]
    rows.append({"title": r["title"][:70], "chars": len(t), "outcome": r["outcome"],
                 "g": r["gemma4_12b"], "o": r["gpt-oss_20b"],
                 "drug_before": len(DRUG.findall(norm(a))), "drug_after": len(DRUG.findall(norm(b))),
                 "plat_before": len(PLAT.findall(norm(a))), "plat_after": len(PLAT.findall(norm(b)))})
print("read:", len(rows), "missing text:", len(missing), missing)
with open(f"{ROOT}/4_full_text_screening/read_with_models/cut_counts.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
long = [x for x in rows if x["chars"] > CUT]
print("longer than the cut:", len(long))
print(f"{'chars':>7} {'drug b/a':>9} {'plat b/a':>9} outcome  title")
for x in sorted(long, key=lambda x: -x["chars"]):
    print(f"{x['chars']:>7} {x['drug_before']:>4}/{x['drug_after']:<4} {x['plat_before']:>4}/{x['plat_after']:<4} {x['outcome']:<8} {x['g'][:3]}/{x['o'][:3]} {x['title']}")
for k in ("drug", "plat"):
    most = [x for x in long if x[k+"_after"] > x[k+"_before"]]
    none_before = [x for x in long if x[k+"_before"] == 0 and x[k+"_after"] > 0]
    print(f"{k}: most mentions after the cut in {len(most)}; none before but some after in {len(none_before)}: {[x['title'][:40] for x in none_before]}")
