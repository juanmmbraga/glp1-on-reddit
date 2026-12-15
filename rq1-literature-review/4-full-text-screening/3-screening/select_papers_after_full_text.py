# Name in the author's project: RQ1 - Literature review/4_full_text_decisions.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
4_full_text_decisions.py - step 4: the core of each topic, after the full-text screening.

Step 3 left every paper kept, dropped or in doubt (to_review). For the topic with a full-text round
(GLP-1 on social media) the papers in doubt were read again on their full text by the same two models
(4_full_text_screening/read_with_models/). This script applies the rule and writes the result: the core.

The rule, for each paper step 3 left in doubt (to_review):

  full text read, both models include      core (also over an earlier "no" of the author)
  full text read, both models drop         out
  full text read, the models disagree      the author decides (disagreements_for_author_review.csv):
                                           yes = core; no or unsure = out; blank = still to decide
  no full text could be obtained           "not retrieved": out, with no exception (author, 15 Nov 2026:
                                           an earlier yes of the author no longer keeps a paper)

and for the other papers: kept in step 3 = core; an "audit" paper the author marked yes = core.

A paused topic (mental health, methods, clinical background) gets the same rule as soon as its full-text answers
exist (they are copied to 4_full_text_screening/private_do_not_publish/answers/<topic>/ by the run). Until then
its core is only the papers both models included on the abstract: papers in doubt are not in it (nobody has read them yet).
For such a topic the disagreements for the author are written to
private_do_not_publish/<topic>_disagreements_for_author_review.csv/.md (they quote the texts: never shared).

Reads:   3_abstract_screening/<topic>_decisions.csv, <topic>_review.csv, checks/<topic>_audit.csv
         4_full_text_screening/private_do_not_publish/answers/ (the two models' full-text answers)
         4_full_text_screening/disagreements_for_author_review.csv (the author's answers)
Writes, in 4_full_text_screening/:
  <topic>_core.csv                the core: one row per paper and how it got in (selected_by)
  <topic>_full_text_results.csv   only for a topic with a full-text round: every paper in doubt,
                                  what each reader said and the outcome
  counts.csv                      the counts per topic (the numbers of the flow diagram)

Usage (from the project folder):
  python 4_full_text_decisions.py
"""

import csv
import glob
import json
import os
import re
import sys

import yaml

STEP3 = "3_abstract_screening"
STEP4 = "4_full_text_screening"
SCREENING_SETTINGS = "3_abstract_screening.yaml"
ANSWERS_DIR = os.path.join(STEP4, "private_do_not_publish", "answers")
# the topics that have a full-text round, with the file of each reader's answers (same order as the
# models of step 3: gemma4_12b, gpt-oss_20b)
FULL_TEXT_TOPICS = {
    "glp1_on_social_media": {"gemma4_12b": "gemma4_12b_off.jsonl", "gpt-oss_20b": "fulltext_answers_gpt_oss.jsonl"},
}
# a paused topic: the answer files of each reader (several when the run was shared between copies) in ANSWERS_DIR/<topic>/
OTHER_TOPIC_PATTERNS = {"gemma4_12b": "*gemma4*.jsonl", "gpt-oss_20b": "*gpt_oss*.jsonl"}
DISAGREEMENTS = os.path.join(STEP4, "disagreements_for_author_review.csv")
# --preliminary: a temporary run (8 Nov 2026). The disagreements the author has not answered take the answer of a
# preliminary reading by Claude subagents (private_do_not_publish/<topic>_PRELIMINARY_subagent_decisions.csv), so the
# later steps can be looked at before the author's own answers. Everything is written with a _PRELIMINARY name; the
# author's disagreement files and the real cores are never touched. The author's own answer always wins.
PRELIM = "--preliminary" in sys.argv
SUFFIX = "_PRELIMINARY" if PRELIM else ""


def preliminary_answers(topic):
    path = os.path.join(STEP4, "private_do_not_publish", f"{topic}_PRELIMINARY_subagent_decisions.csv")
    if not (PRELIM and os.path.exists(path)):
        return {}
    return {r["file"]: ("yes" if r["preliminary_decision"] == "include" else "no") for r in read_csv(path)}


def answer_files(topic, model):
    if topic in FULL_TEXT_TOPICS:
        return [os.path.join(ANSWERS_DIR, FULL_TEXT_TOPICS[topic][model])]
    return sorted(glob.glob(os.path.join(ANSWERS_DIR, topic, OTHER_TOPIC_PATTERNS[model])))


def models(topic):
    return list(FULL_TEXT_TOPICS.get(topic, OTHER_TOPIC_PATTERNS))


def has_full_text_round(topic):
    """GLP-1 always; a paused topic once the answers of both readers are in the private folder."""
    return topic in FULL_TEXT_TOPICS or all(answer_files(topic, m) for m in models(topic))


def disagreements_path(topic):
    if topic == "glp1_on_social_media":
        return DISAGREEMENTS
    return os.path.join(STEP4, "private_do_not_publish", f"{topic}_disagreements_for_author_review.csv")


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, columns):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def paper_key(paper):
    """Two records are the same paper if they share a DOI, or (without DOI) title and year.
    The same function is in every step's script; it must stay identical."""
    if paper.get("doi"):
        return paper["doi"]
    title = re.sub(r"[^a-z0-9]", "", str(paper.get("title", "")).lower())
    return f"{title}-{paper.get('year')}"


def screened_topics():
    with open(SCREENING_SETTINGS, encoding="utf-8") as file:
        topics = yaml.safe_load(file)["topics"]
    return [n for n, t in topics.items() if t.get("model_screening", True)]


def answer(value):
    return (value or "").strip().lower()


def resolve_key(row, known):
    """The paper's key among the keys of step 3. An answer file keeps a cut-off title for a paper without
    DOI, so a key made of title and year is matched by its beginning; it must match exactly one paper."""
    key = paper_key(row)
    if key in known:
        return key
    title = re.sub(r"[^a-z0-9]", "", str(row.get("title", "")).lower())
    found = [k for k in known if k.startswith(title) and k.endswith(f"-{row.get('year')}") and not k.startswith("10.")]
    if not found:
        return None      # no longer a paper of step 3 (removed in step 2, e.g. as a conference abstract): its answer is ignored
    if len(found) != 1:
        raise SystemExit(f"{row.get('file')}: its key matches {len(found)} papers of step 3")
    return found[0]


def full_text_answers(topic, known):
    """({model: {key: decision}}, {file name: key}, {model: {key: evidence}}) from the two readers' answer files;
    each paper read by both. An answer that failed (no decision) is not an answer: the paper counts as unread by
    that reader, which the check below refuses."""
    found, file_key, evidence = {}, {}, {}
    ignored = set()
    for model in models(topic):
        decisions, said = {}, {}
        for path in answer_files(topic, model):
            with open(path, encoding="utf-8") as file:
                for line in file:
                    row = json.loads(line)
                    if not row.get("decision"):
                        continue
                    key = resolve_key(row, known)
                    file_key[row["file"]] = key
                    if key is None:
                        ignored.add(row["file"])
                        continue
                    # one paper can appear twice in a list; fine when the answers agree
                    if key in decisions and decisions[key] != row["decision"]:
                        raise SystemExit(f"{path}: {key} answered twice with different decisions")
                    decisions[key] = row["decision"]
                    said[key] = row.get("evidence", "")
        found[model], evidence[model] = decisions, said
    if ignored:
        print(f"{topic}: {len(ignored)} answered paper(s) are no longer in step 3 and are ignored: {sorted(ignored)}")
    return found, file_key, evidence


def decide_with_full_text(topic, decisions, review):
    """The outcome of each paper in doubt: (outcome, selected_by, why). Returns also the table rows."""
    readers, file_key, evidence = full_text_answers(topic, {r["key"] for r in decisions})
    names = models(topic)
    if set(readers[names[0]]) != set(readers[names[1]]):
        only = set(readers[names[0]]) ^ set(readers[names[1]])
        if PRELIM:                       # temporary run: a paper only one reader answered is left out of both (counted as not retrieved)
            print(f"preliminary run: {len(only)} paper(s) answered by one reader only are left out of both: {sorted(only)}")
            for m in names:
                readers[m] = {k: v for k, v in readers[m].items() if k not in only}
        else:
          raise SystemExit(f"the two readers did not answer the same papers ({len(only)} differ): rerun the missing ones")
    author, reasons = {}, {}
    path = disagreements_path(topic)
    for row in (read_csv(path) if os.path.exists(path) else []):
        if row["file"] in file_key and file_key[row["file"]] is None:
            continue         # the paper left step 3 (removed in step 2)
        key = file_key.get(row["file"])
        if key is None:
            raise SystemExit(f"{path}: {row['file']} is not among the papers the readers answered")
        if key in author:
            raise SystemExit(f"{path}: {key} appears twice")
        author[key] = answer(row.get("your_decision"))
        reasons[key] = (row.get("your_reasoning") or "").strip()
    prelim_keys = set()
    for file_name, said_prelim in preliminary_answers(topic).items():
        key = file_key.get(file_name)
        if key is not None and not author.get(key):
            author[key] = said_prelim
            prelim_keys.add(key)
    earlier = {r["key"]: answer(r["your_decision"]) for r in review}
    table, outcome = [], {}
    for row in decisions:
        if row["status"] != "to_review":
            continue
        key = row["key"]
        said = {m: readers[m].get(key, "") for m in names}
        if not said[names[0]]:
            result = ("not_retrieved", "", "no full text could be obtained")   # no exception (15 Nov 2026)
        elif all(d == "include" for d in said.values()):
            result = ("core", "full text, both models include", "")
        elif all(d == "exclude" for d in said.values()):
            result = ("out", "", "both models drop it on the full text")
        else:
            mine = author.get(key, "")
            who = "a preliminary subagent reading said" if key in prelim_keys else "the author said"
            if mine == "yes":
                result = ("core", "preliminary subagent reading" if key in prelim_keys else "your review",
                          f"the models disagree on the full text; {who} yes")
            elif mine in ("no", "unsure"):
                result = ("out", "", f"the models disagree on the full text; {who} {mine}")
            else:
                result = ("to_decide", "", "the models disagree on the full text; the author has not answered")
        outcome[key] = result
        table.append({"key": key, "doi": row["doi"], "title": row["title"], "year": row["year"],
                      "your_answer_on_abstract": earlier.get(key, ""),
                      "full_text_read": "yes" if said[names[0]] else "no",
                      **{m: said[m] for m in names},
                      "your_answer_on_disagreement": author.get(key, ""),
                      "outcome": result[0], "why": result[2]})
    if topic != "glp1_on_social_media" and not PRELIM:
        write_disagreements(topic, table, file_key, evidence, names, author, reasons)
    return outcome, table, names


def write_disagreements(topic, table, file_key, evidence, names, author, reasons=None):
    """The papers the two readers disagree on, for the author: a CSV to fill (kept when it is written again) and a
    Markdown to read. Private: the evidence quotes the texts."""
    by_key = {k: f for f, k in file_key.items()}
    rows = []
    for t in table:
        if t["full_text_read"] == "yes" and len({t[m] for m in names}) > 1:
            k = t["key"]
            rows.append({"file": by_key.get(k, ""), "doi": t["doi"], "title": t["title"], "year": t["year"],
                         **{m: t[m] for m in names}, **{f"evidence_{m}": evidence[m].get(k, "") for m in names},
                         "your_decision": author.get(k, ""), "your_reasoning": (reasons or {}).get(k, "")})
    path = disagreements_path(topic)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_csv(path, rows, ["file", "doi", "title", "year"] + names + [f"evidence_{m}" for m in names] + ["your_decision", "your_reasoning"])
    with open(path[:-4] + ".md", "w", encoding="utf-8") as file:
        file.write(f"# {topic}: papers the two readers disagree on after the full text ({len(rows)})\n\n"
                   "Answer in the CSV (`your_decision`: yes, no or unsure; `your_reasoning`: one short note in your own words, never a quotation: it is published, the rest of this file is private).\n\n")
        for n, r in enumerate(rows, 1):
            file.write(f"## {n}. {r['title']} ({r['year']})\n\nDOI: {r['doi']}  \nfile: {r['file']}\n\n")
            for m in names:
                file.write(f"- **{m}: {r[m]}**: {r['evidence_' + m]}\n")
            file.write(f"\nYour decision: {r['your_decision'] or '____'}  \nYour reasoning (a short note in your own words, not a quote; it is published): {r['your_reasoning'] or '____'}\n\n")


def core_rows(topic, decisions, review, audit, outcome):
    """The core, in the order of the decisions file. selected_by says how a paper got in."""
    answers = {r["key"]: answer(r["your_decision"]) for r in review if answer(r["your_decision"]) in ("yes", "no", "unsure")}
    audit_yes = {r["key"] for r in audit if answer(r["your_decision"]) == "yes"}
    core = []
    for row in decisions:
        key, status = row["key"], row["status"]
        how = ""
        if has_full_text_round(topic):
            if status == "kept":
                how = "screening"
            elif status == "to_review" and outcome[key][0] == "core":
                how = outcome[key][1]
            elif key in audit_yes:
                how = "your review"
        else:                                            # a paused topic whose papers in doubt have not been read yet
            if status == "kept":
                how = "screening"
        if how:
            core.append({"key": key, "doi": row["doi"], "title": row["title"], "year": row["year"], "selected_by": how})
    return core


def main():
    csv.field_size_limit(10**9)
    counts = []
    for topic in screened_topics():
        decisions = read_csv(os.path.join(STEP3, f"{topic}_decisions.csv"))
        review = read_csv(os.path.join(STEP3, f"{topic}_review.csv"))
        audit = read_csv(os.path.join(STEP3, "checks", f"{topic}_audit.csv"))
        if not decisions:
            continue
        outcome, table, readers = {}, [], []
        if has_full_text_round(topic):
            outcome, table, readers = decide_with_full_text(topic, decisions, review)
            write_csv(os.path.join(STEP4, f"{topic}_full_text_results{SUFFIX}.csv"), table,
                      ["key", "doi", "title", "year", "your_answer_on_abstract", "full_text_read"] + readers
                      + ["your_answer_on_disagreement", "outcome", "why"])
        core = core_rows(topic, decisions, review, audit, outcome)
        write_csv(os.path.join(STEP4, f"{topic}_core{SUFFIX}.csv"), core, ["key", "doi", "title", "year", "selected_by"])
        row = {"topic": topic, "papers_in_step_3": len(decisions),
               "kept_in_step_3": sum(r["status"] == "kept" for r in decisions),
               "in_doubt_after_step_3": sum(r["status"] == "to_review" for r in decisions)}
        if has_full_text_round(topic):
            for name in ("core", "out", "not_retrieved", "to_decide"):
                row[f"doubts_{name}"] = sum(o[0] == name for o in outcome.values())
        row["core"] = len(core)
        counts.append(row)
        print(f"{topic:32} core {len(core):5}" + (f"  (doubts: " + ", ".join(
            f"{n} {sum(o[0] == n for o in outcome.values())}" for n in ("core", "out", "not_retrieved", "to_decide")) + ")"
            if has_full_text_round(topic) else ""))
    columns = []
    for row in counts:
        columns += [c for c in row if c not in columns]
    write_csv(os.path.join(STEP4, f"counts{SUFFIX}.csv"), counts, columns)


if __name__ == "__main__":
    main()
