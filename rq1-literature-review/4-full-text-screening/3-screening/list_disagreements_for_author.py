# Name in the author's project: RQ1 - Literature review/4_full_text_screening/read_with_models/make_review_file.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
make_review_file.py - builds disagreements_for_author_review.csv: the papers on which gpt-oss 20B and Gemma 4 12B
disagree on the full text, with the abstract (from 2_clean_and_filter/), both models' evidence, E4B's verdict and Claude's reading.

Columns you and Claude fill by hand (your_decision, your_reasoning, claude_reading, claude_reasoning,
claude_temporary_decision) are kept from the existing file; the other columns are rebuilt from the data.
Abstracts are matched by DOI, or by exact title when the paper has no DOI; an empty DOI or title never matches,
and a title shared by several records stops the script.

Usage (from the review folder): ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/read_with_models/make_review_file.py [--out PATH]
"""
import argparse
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PRIVATE = os.path.join(ROOT, "4_full_text_screening", "private_do_not_publish")
OUT = os.path.join(ROOT, "4_full_text_screening", "disagreements_for_author_review.csv")
MANUAL = ["your_earlier_answer", "claude_reading", "claude_reasoning", "claude_temporary_decision", "your_decision", "your_reasoning"]
FIELDS = ["file", "doi", "title", "your_earlier_answer", "gpt_oss", "gemma12b", "e4b", "claude_reading", "claude_reasoning",
          "claude_temporary_decision", "abstract", "gpt_oss_evidence", "gemma12b_evidence", "your_decision", "your_reasoning"]
csv.field_size_limit(10**9)


def answers(name):
    return {json.loads(l)["file"]: json.loads(l) for l in open(os.path.join(PRIVATE, "answers", name), encoding="utf-8")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=OUT)
    args = parser.parse_args()
    gpt, gemma, e4b = answers("fulltext_answers_gpt_oss.jsonl"), answers("gemma4_12b_off.jsonl"), answers("fulltext_answers_gemma4_e4b_on.jsonl")
    old = {r["file"]: r for r in csv.DictReader(open(args.out, encoding="utf-8-sig"))} if os.path.exists(args.out) else {}
    papers = list(csv.DictReader(open(os.path.join(ROOT, "2_clean_and_filter", "glp1_on_social_media_papers.csv"), encoding="utf-8-sig")))
    by_doi = {p["doi"].lower(): p for p in papers if p["doi"]}
    by_title = {}
    for p in papers:
        if p["title"].strip():
            by_title.setdefault(p["title"].strip().lower(), []).append(p)
    rows = []
    for name in sorted(gpt):
        a, b = gpt[name], gemma[name]
        if a["decision"] == b["decision"]:
            continue
        paper = by_doi.get(a["doi"].lower()) if a["doi"] else None
        if paper is None:
            found = by_title.get(a["title"].strip().lower(), [])
            if len(found) != 1:
                raise SystemExit(f"{name}: {len(found)} records for the title; cannot pick the abstract")
            paper = found[0]
        row = {"file": name, "doi": a["doi"], "title": a["title"], "your_earlier_answer": a["your_decision"],
               "gpt_oss": a["decision"], "gemma12b": b["decision"], "e4b": e4b.get(name, {}).get("decision", ""),
               "abstract": paper["abstract"].strip() or "(no abstract in our records)",
               "gpt_oss_evidence": a["evidence"], "gemma12b_evidence": b["evidence"]}
        for column in MANUAL:
            row.setdefault(column, old.get(name, {}).get(column, ""))
        rows.append(row)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "papers written to", args.out)


if __name__ == "__main__":
    main()
