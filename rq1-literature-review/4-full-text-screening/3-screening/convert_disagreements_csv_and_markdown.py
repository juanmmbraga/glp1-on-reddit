# Name in the author's project: RQ1 - Literature review/4_full_text_screening/read_with_models/review_markdown.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
review_markdown.py - the full-text tie-break review as a readable Markdown file, and back.

  review_markdown.py            writes disagreements_for_author_review.md from the CSV (first copying any answers
                                already typed into the Markdown to the CSV, so nothing is overwritten)
  review_markdown.py --read     reads your answers from the Markdown into the CSV (your_decision, your_reasoning)

In the Markdown, fill the two lines under each paper: `Your decision:` (yes, no or unsure) and `Your reasoning:`
(one short line). The line `<!-- file: ... -->` identifies the paper; do not edit it.
Usage (from the review folder): ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/read_with_models/review_markdown.py [--read]
"""
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = os.path.join(HERE, "..")
CSV = os.path.join(STEP, "disagreements_for_author_review.csv")
MD = os.path.join(STEP, "disagreements_for_author_review.md")
csv.field_size_limit(10**9)


def write():
    if os.path.exists(MD):   # never overwrite answers typed into the Markdown: copy them to the CSV first
        read()
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    rows.sort(key=lambda r: (bool(r["your_decision"]), r["title"].lower()))   # papers without your answer first
    done = sum(1 for r in rows if r["your_decision"])
    out = ["# Full-text tie-break: where gpt-oss and Gemma 12B disagree", "",
           f"{len(rows)} papers; {done} answered. Papers you have not answered come first. Both models read the first 40,000 characters of the full text; "
           "Claude read the paper. Fill `Your decision` (yes, no or unsure) and, in one short line, `Your reasoning`. "
           "Then run `review_markdown.py --read`. A paper both models include is already in the core; these are the ones they split on.", ""]
    for n, r in enumerate(rows, 1):
        out += [f"## {n}. {r['title']}", "", f"<!-- file: {r['file']} -->",
                f"DOI: {r['doi'] or 'none'} · your earlier answer (from the abstract): {r['your_earlier_answer'] or 'none'}", "",
                f"**gpt-oss:** {r['gpt_oss']} · **Gemma 12B:** {r['gemma12b']} · **Gemma E4B:** {r['e4b'] or 'no answer'}", "",
                "**Abstract**", "", f"> {r['abstract']}", ""] + (
               ["**Abstract in English** (translation by Claude)", "", f"> {r['abstract_english']}", ""] if r.get("abstract_english") else []) + [
               
                f"**gpt-oss said:** {r['gpt_oss_evidence']}", "", f"**Gemma 12B said:** {r['gemma12b_evidence']}", "",
                f"**Claude's reading: {r['claude_temporary_decision'] or r['claude_reading']}.** {r['claude_reasoning']}", "",
                f"**Your decision:** {r['your_decision']}", "", f"**Your reasoning:** {r['your_reasoning']}", "", "---", ""]
    open(MD, "w", encoding="utf-8").write("\n".join(out))
    print(f"{len(rows)} papers written to {MD}")


def read():
    text = open(MD, encoding="utf-8").read()
    answers = {}
    for block in text.split("\n## ")[1:]:
        file = re.search(r"<!-- file: (.*?) -->", block).group(1)
        decision = re.search(r"\*\*Your decision:\*\*[ \t]*([^\n]*)", block).group(1).strip().lower()
        reasoning = re.search(r"\*\*Your reasoning:\*\*[ \t]*([^\n]*)", block).group(1).strip()
        if decision not in ("", "yes", "no", "unsure"):
            raise SystemExit(f"{file}: 'Your decision' must be yes, no, unsure or empty, not {decision!r}")
        answers[file] = (decision, reasoning)
    rows = list(csv.DictReader(open(CSV, encoding="utf-8-sig")))
    fields = list(rows[0])
    missing = set(answers) ^ {r["file"] for r in rows}
    if missing:
        raise SystemExit(f"the Markdown and the CSV list different papers: {sorted(missing)[:3]}")
    for r in rows:
        r["your_decision"], r["your_reasoning"] = answers[r["file"]]
    with open(CSV, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(sum(1 for r in rows if r["your_decision"]), "of", len(rows), "answered; CSV updated")


if __name__ == "__main__":
    read() if "--read" in sys.argv else write()
