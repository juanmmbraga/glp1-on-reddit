# Name in the author's project: RQ1 - Literature review/3_abstract_decisions.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
3_abstract_decisions.py - step 3, second part: one decision per paper from the two models, and the papers you decide.

Reads each topic's research papers (2_clean_and_filter/) and the decisions of the two models that
decide, Gemma 4 12B and gpt-oss-20b (3_abstract_screening/tables/<topic>_<model>.csv, for each paper's current
text). "Keeps" means include or uncertain. The rule that combines them:

  kept        both models include it
  to_review   you decide: the models disagree (one keeps it, the other drops it), or both keep it
              but at least one only as uncertain (information missing, so no one has read it).
              A paper you answer "unsure" (and don't settle by outside research) stays out of the core.
  excluded    both models drop it
  audit       dropped by both, and drawn for your audit (50 per topic, by a fixed fingerprint of
              each paper, so the sample doesn't change when more papers are screened)
  waiting     a model has not judged it yet (only while a model's run is unfinished)
  not_screened  no model has judged it yet

Writes, in 3_abstract_screening/:
  <topic>_decisions.csv   every paper with each model's decision and the status
  <topic>_review.csv      the papers in doubt (to_review), with an empty column your_decision
                          (yes or no); your answers are kept on every run. Step 4 reads the full text
                          of these papers (4_full_text_screening/), so for the topic with a full-text
                          round the answers here only count where no full text could be obtained
  counts.csv              the counts per topic
and, in 3_abstract_screening/checks/ (checks on the method, not decisions):
  <topic>_audit.csv       the papers both models dropped and drawn for your audit, with your_decision
  <topic>_second_reviewer_sample.csv   with --validation: a random sample to label without seeing the
                          models' answers; run it again to see how often each model agreed

Usage:
  python 3_abstract_decisions.py
  python 3_abstract_decisions.py --markdown glp1_on_social_media
  python 3_abstract_decisions.py --validation glp1_on_social_media

--markdown writes the papers of <topic>_review.csv and of checks/<topic>_audit.csv as two files to read
and answer, one thing at a time: 3_abstract_screening/<topic>_review_disagreements.md (the models disagree,
or kept a paper only as uncertain) and 3_abstract_screening/checks/<topic>_audit.md (papers both models
dropped, drawn for the audit). Each file has two sections: A, papers with a real abstract, and B, papers with no abstract or
with a text the abstract check (Plan A.5) judged not to be an abstract, to research online; in each
part the papers not yet read come first. Each paper has the title, the abstract, what each model said and why, and a line
"Decision (yes/no):" to fill in. Every run of this script copies the answers in those files back
into the CSV (the CSV stays the single record the later steps read); running --markdown again
keeps your answers and only adds what is new.
"""

import argparse
import csv
import hashlib
import os
import random
import re

import yaml

PAPERS_DIR = "2_clean_and_filter"
SCREENING_DIR = "3_abstract_screening"
OUT_DIR = SCREENING_DIR
CHECKS_DIR = os.path.join(SCREENING_DIR, "checks")
SCREENING_SETTINGS = "3_abstract_screening.yaml"
# The models that decide, in this order of columns. A model counts once its decision table
# exists (3_abstract_screening/tables/<topic>_<model>.csv); until both exist, the script says so.
MODELS = ["gemma4_12b", "gpt-oss_20b"]
TEXT_CHECK = "exploration/abstract_check/answers_gemma4_e4b_kind.jsonl"   # Plan, Appendix A.5
TEXT_KINDS = {"fragment": "a fragment, not a summary", "webpage_text": "text copied from a web page",
              "other_work": "a summary of another work"}
AUDIT_SIZE = 50
VALIDATION_SIZE = 100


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


def kept(decision):
    return decision in ("include", "uncertain")


def screened_topics():
    with open(SCREENING_SETTINGS, encoding="utf-8") as file:
        topics = yaml.safe_load(file)["topics"]
    return [n for n, t in topics.items() if t.get("model_screening", True)]


def model_decisions(topic):
    """{model: {key: row}} for every model with a decision table for the topic."""
    found = {}
    for model in MODELS:
        rows = read_csv(os.path.join(SCREENING_DIR, "tables", f"{topic}_{model}.csv"))
        if rows:
            found[model] = {r["key"]: r for r in rows if r.get("decision")}
    return found


def decide_topic(topic):
    papers = read_csv(os.path.join(PAPERS_DIR, f"{topic}_papers.csv"))
    models = model_decisions(topic)
    rows = []
    for paper in papers:
        key = paper_key(paper)
        answers = {m: d[key] for m, d in models.items() if key in d}
        votes = [kept(a["decision"]) for a in answers.values()]
        if not answers:
            status = "not_screened"
        elif len(answers) < len(models):
            status = "waiting"
        elif all(a["decision"] == "include" for a in answers.values()):
            status = "kept"
        elif all(votes):
            status = "to_review"            # kept only as uncertain: a person decides
        elif any(votes):
            status = "to_review"
        else:
            status = "excluded"
        row = {"status": status, "title_rule": paper["title_rule"], "near_miss": paper["near_miss"],
               "title": paper["title"], "year": paper["year"], "doi": paper["doi"],
               "abstract": paper.get("abstract", ""), "key": key,
               "agreement": f"{sum(kept(a['decision']) for a in answers.values())} of {len(answers)}" if answers else ""}
        for model in models:
            row[model] = answers.get(model, {}).get("decision", "")
            row[f"{model}_evidence"] = answers.get(model, {}).get("evidence", "")
        rows.append(row)
    excluded = sorted((r for r in rows if r["status"] == "excluded"),
                      key=lambda r: hashlib.sha1(r["key"].encode()).hexdigest())
    for row in excluded[:AUDIT_SIZE]:
        row["status"] = "audit"
    return rows, list(models)


def normalize(row):
    """Give a review row its two answers: abstract_decision (from the title and abstract the models
    read) and outside_decision (after looking beyond them); your_decision is the one that counts:
    the outside answer if there is one, else the abstract answer."""
    if "abstract_decision" not in row:                      # a file from before the two answers
        row["abstract_decision"] = row.get("your_decision", "")
    row.setdefault("outside_decision", "")
    row.setdefault("note", "")
    row.pop("outside_info", None)
    row["abstract_decision"] = row["abstract_decision"].strip().lower()
    row["outside_decision"] = row["outside_decision"].strip().lower()
    row["your_decision"] = row["outside_decision"] or row["abstract_decision"]
    return row


def read_answer(text):
    """yes, no, unsure or '' from what was typed after a decision line; None if not understood."""
    tokens = re.findall(r"[a-z?]+", text.lower())
    if not tokens:
        return ""
    if tokens[0] in ("unsure", "u", "?", "skip", "maybe"):
        return "unsure"
    if tokens[0] in ("yes", "y"):
        return "yes"
    if tokens[0] in ("no", "n"):
        return "no"
    return None


def review_files(topic):
    """The (markdown, csv) pairs: the disagreements and the audit, each with the CSV that keeps its answers."""
    return [(os.path.join(OUT_DIR, f"{topic}_review_disagreements.md"), os.path.join(OUT_DIR, f"{topic}_review.csv")),
            (os.path.join(CHECKS_DIR, f"{topic}_audit.md"), os.path.join(CHECKS_DIR, f"{topic}_audit.csv"))]


def import_markdown(topic):
    """Copy the answers typed in the topic's review .md files into their CSVs. A blank line never
    overwrites an answer. Returns the number of papers changed, or None if no .md exists."""
    changed, found_any = 0, False
    for md_path, csv_path in review_files(topic):
        if not os.path.exists(md_path) or not os.path.exists(csv_path):
            continue
        found_any = True
        answers, notes = {}, {}
        key = None
        with open(md_path, encoding="utf-8") as file:
            for number, line in enumerate(file, 1):
                found = re.match(r"<!-- key: (.*) -->\s*$", line)
                if found:
                    key = found.group(1)
                    continue
                found = re.match(r"Note\b[^:]*:(.*)$", line)
                if found and key is not None:
                    notes[key] = found.group(1).strip()
                    continue
                found = re.match(r"\W*Decision\b[^:]*:(.*)$", line, re.IGNORECASE)
                if found and key is not None:
                    answer = read_answer(found.group(1))
                    field = "outside_decision" if re.search(r"outside", line.split(":")[0], re.IGNORECASE) else "abstract_decision"
                    if answer is None:
                        print(f"  {md_path} line {number}: '{found.group(1).strip()}' is not yes, no or unsure; ignored")
                    elif answer:
                        if field == "outside_decision" and answer == "unsure":
                            print(f"  {md_path} line {number}: the outside decision is yes or no; ignored")
                        else:
                            answers.setdefault(key, {})[field] = answer
        rows = [normalize(r) for r in read_csv(csv_path)]
        done = 0
        for row in rows:
            new = dict(answers.get(row["key"], {}))
            if row["key"] in notes and notes[row["key"]] != row["note"]:
                new["note"] = notes[row["key"]]             # a note is copied even when emptied
            if any(row[f] != v for f, v in new.items()):
                row.update(new)
                normalize(row)
                done += 1
        if done or "note" not in read_csv(csv_path)[0]:
            write_csv(csv_path, rows, list(rows[0]))
        changed += done
    return changed if found_any else None


def prompt_criteria(topic):
    """[(name, definition)] from the criteria block of the topic's screening prompt, and the
    text of the whole block (topic line, criteria, examples that do not fit)."""
    path = os.path.join(SCREENING_DIR, "prompts", f"{topic}_prompt.txt")
    if not os.path.exists(path):
        return [], ""
    with open(path, encoding="utf-8") as file:
        text = file.read()
    block = text.split("Topic:", 1)[-1].split("\nFor each criterion", 1)[0]
    block = "Topic:" + block
    criteria = re.findall(r"^- (\w+): (.*)$", block.split("Examples of papers")[0], re.MULTILINE)
    return criteria, block.strip()


_text_check = None


def text_check():
    """{paper key: kind} from the abstract check (Plan, Appendix A.5); empty if it wasn't run."""
    global _text_check
    if _text_check is None:
        _text_check = {}
        if os.path.exists(TEXT_CHECK):
            import json
            with open(TEXT_CHECK, encoding="utf-8") as file:
                for line in file:
                    answer = json.loads(line)
                    _text_check[answer["key"]] = answer.get("kind", "")
    return _text_check


def paper_block(row, number, total, models, criteria, answers):
    """One paper as Markdown: title, models' answers and reasons, criteria table, abstract, decision line."""
    lines = [f"\n---\n\n### {number} of {total}. {row['title']} ({row['year']})\n",
             f"<!-- key: {row['key']} -->"]
    if row["doi"]:
        link = f"DOI: https://doi.org/{row['doi']}"
    elif row.get("url"):
        link = f"No DOI. Record: {row['url']}"
    else:
        link = "No DOI and no link in the record."
    details = "; ".join(x for x in (row.get("authors"), row.get("venue")) if x)
    lines.append(link + (f"  \n{details}" if details else "") + "\n")
    for model in models:
        reason = " ".join(row[f"{model}_evidence"].split())
        lines.append(f"- **{model}**: {row[model] or '-'}. {reason}")
    if criteria:
        given = {m: dict(part.strip().split("=", 1) for part in
                         answers.get(m, {}).get(row["key"], {}).get("criteria", "").split(";") if "=" in part)
                 for m in models}
        lines.append("\n| Criterion | " + " | ".join(models) + " |\n|---|" + "---|" * len(models))
        for name, definition in criteria:
            short = re.split(r"(?<=\.) ", definition)[0].replace("|", "/")
            lines.append(f"| **{name}**: {short} | " + " | ".join(given[m].get(name, "-") for m in models) + " |")
    abstract = " ".join(row["abstract"].split()) or "*(no abstract)*"
    flag = TEXT_KINDS.get(text_check().get(row["key"], ""))
    if flag and row["abstract"]:
        lines.append(f"\n*Text check (Plan A.5): a small model judged this text to be {flag}; it may not describe the paper.*")
    lines.append(f"\n> {abstract}\n")
    lines.append(f"Decision from the title and abstract (yes / no / unsure): {row['abstract_decision']}")
    lines.append(f"\nDecision after outside research, if any (yes / no): {row['outside_decision']}")
    lines.append(f"\nNote (optional, a short reason or what you looked at): {row['note']}")
    return "\n".join(lines)

def write_markdown(topic):
    """Write the review and audit .md files from their CSVs, keeping the answers already given."""
    import_markdown(topic)                      # answers typed in the .md are not lost
    rows = [normalize(r) for _, path in review_files(topic) for r in read_csv(path)]
    if not rows:
        print(f"No {topic}_review.csv yet; run 3_abstract_decisions.py first.")
        return
    models = [c[:-len("_evidence")] for c in rows[0] if c.endswith("_evidence")]
    criteria, block = prompt_criteria(topic)
    answers = model_decisions(topic)
    info = {paper_key(p): p for p in read_csv(os.path.join(PAPERS_DIR, f"{topic}_papers.csv"))}
    for row in rows:
        paper = info.get(row["key"], {})
        row.update({f: paper.get(f, "") for f in ("url", "authors", "venue")})
    waiting = lambda r: r["abstract_decision"] == "unsure" and not r["outside_decision"]
    instructions = ("Read from the top: in each part, the papers not yet read come first. Each paper has two answer lines and a note.\n\n"
                    "1. **Decision from the title and abstract**: `yes` or `no` (is it relevant to this topic?), judging "
                    "only from the title and abstract the models read. If they don't give enough information, `unsure`: "
                    "the paper moves to the end of the file the next time you run `--markdown`. Leave blank to come back later.\n"
                    "2. **Decision after outside research**: leave blank, unless you looked beyond the title and abstract "
                    "(full text, web). Then give `yes` or `no` here and leave line 1 as it was. This answer counts, "
                    "and the abstract-only answer stays on record for comparing with the models.\n\n"
                    "3. **Note**: optional, one line: why you decided so, or what outside information you used.\n\n"
                    "Save the file, then run `python 3_abstract_decisions.py`: your answers go into the CSV.\n")
    asked = ("\n## What the models were asked\n\nThe models read only the title and abstract, answered each "
             "criterion with met, not_met or unclear, and decided: include if every criterion is met, "
             "uncertain if none is not_met but one is unclear, exclude if one is not_met.\n\n"
             + "\n".join("> " + line for line in block.splitlines()) + "\n") if block else ""
    dropped_by_one = lambda r: any(r.get(m) == "exclude" for m in models)
    # A real abstract: some text, not flagged by the abstract check (Plan A.5) as a fragment, web-page text
    # or another work's summary. The others are judged mostly from the title, so they need research online.
    has_abstract = lambda r: bool(r["abstract"].strip()) and not TEXT_KINDS.get(text_check().get(r["key"], ""))
    files = (
        (os.path.join(OUT_DIR, f"{topic}_review_disagreements.md"), "Disagreements", "to_review",
         "Papers the two models did not agree to keep. A `yes` brings a paper into the core.",
         (("Part 1: the models disagree", "One model kept the paper and the other dropped it.", dropped_by_one),
          ("Part 2: kept only as uncertain", "Neither model dropped these, but at least one was unsure (often no abstract).",
           lambda r: not dropped_by_one(r)))),
        (os.path.join(CHECKS_DIR, f"{topic}_audit.md"), "Audit", "audit",
         "A random sample of papers both models dropped (a fixed fingerprint of each paper, so the sample "
         "doesn't change). A `yes` here means the models missed a relevant paper; the count of `yes` "
         "bounds how many relevant papers were lost (Plan, stage 4).",
         (("Papers both models dropped", "", lambda r: True),)))
    for path, title, status, intro, sections in files:
        mine = [r for r in rows if r["status"] == status]
        yes, no = (sum(r["your_decision"] == v for r in mine) for v in ("yes", "no"))
        outside, unsure = sum(bool(r["outside_decision"]) for r in mine), sum(map(waiting, mine))
        parts = [f"# Your review, {title.lower()}: {topic}\n\n{intro}\n\n"
                 f"{len(mine)} papers: {yes} yes, {no} no ({outside} of them after outside research), "
                 f"{unsure} unsure, {len(mine) - yes - no - unsure} not yet read.\n\n" + instructions, asked]
        for letter, label, guide, test_text in (
                ("A", "With an abstract",
                 "Papers with a real abstract: decide from the title and abstract.", has_abstract),
                ("B", "No real abstract: research online",
                 "Papers with no abstract, or whose text the abstract check (Plan A.5) judged not to be an abstract "
                 "(a fragment, web-page text or another work's summary). The models judged these mostly from the title; "
                 "look the paper up (DOI link, publisher page, full text) and answer on the second line, "
                 "`Decision after outside research`.", lambda r: not has_abstract(r))):
            chunk = [(heading, note, sorted((r for r in mine if not waiting(r) and test(r) and test_text(r)),
                                            key=lambda r: bool(r["your_decision"])))      # not yet read first
                     for heading, note, test in sections]
            total = sum(len(g) for _, _, g in chunk)
            if not total:
                continue
            todo = sum(not r["your_decision"] for _, _, g in chunk for r in g)
            parts.append(f"\n---\n\n# Section {letter}. {label} ({total} papers, {todo} not yet read)\n\n{guide}\n")
            for heading, note, group in chunk:
                if group:
                    parts.append(f"\n## {letter}. {heading} ({len(group)})\n\n{note}\n")
                    parts += [paper_block(row, number, len(group), models, criteria, answers) for number, row in enumerate(group, 1)]
        later = [r for r in mine if waiting(r)]
        if later:
            parts.append(f"\n---\n\n# Unsure, not enough information ({len(later)})\n\n"
                         "Research these after the rest: fill the second line, `Decision after outside research`, with `yes` or `no`. "
                         "While they stay unsure, they are left out of the core.\n")
            parts += [paper_block(row, number, len(later), models, criteria, answers) for number, row in enumerate(later, 1)]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(parts) + "\n")
        print(f"Wrote {path} ({len(mine)} papers, {yes + no} already answered).")


def main_decide():
    summary = []
    missing = [m for m in MODELS if not any(os.path.exists(os.path.join(SCREENING_DIR, "tables", f"{t}_{m}.csv"))
                                            for t in screened_topics())]
    if missing:
        print(f"Note: no decisions yet from {', '.join(missing)}; papers are combined from the models that have answered.")
    print(f"{'topic':30} {'papers':>7} {'kept':>6} {'to_review':>9} {'audit':>6} {'excluded':>9}  models")
    for topic in screened_topics():
        rows, models = decide_topic(topic)
        model_columns = [c for m in models for c in (m, f"{m}_evidence")]
        write_csv(os.path.join(OUT_DIR, f"{topic}_decisions.csv"), rows,
                  ["status", "agreement"] + models + ["title_rule", "near_miss", "title", "year", "doi"]
                  + [f"{m}_evidence" for m in models] + ["key"])
        path = os.path.join(OUT_DIR, f"{topic}_review.csv")
        audit_path = os.path.join(CHECKS_DIR, f"{topic}_audit.csv")
        copied = import_markdown(topic)
        if copied:
            print(f"{topic}: {copied} answers copied from the review .md files")
        previous = {r["key"]: normalize(r) for r in read_csv(path) + read_csv(audit_path)}
        review = [normalize(dict(r, **{f: previous.get(r["key"], {}).get(f, "")
                                       for f in ("abstract_decision", "outside_decision", "note")}))
                  for r in rows if r["status"] in ("to_review", "audit")]
        review_columns = (["your_decision", "abstract_decision", "outside_decision", "note", "status", "title_rule", "near_miss", "title", "year", "doi",
                           "abstract"] + model_columns + ["key"])
        write_csv(path, [r for r in review if r["status"] == "to_review"], review_columns)
        write_csv(audit_path, [r for r in review if r["status"] == "audit"], review_columns)
        count = {s: sum(r["status"] == s for r in rows)
                 for s in ("kept", "to_review", "audit", "excluded", "waiting", "not_screened")}
        pending = sum(r["your_decision"].strip().lower() not in ("yes", "no") for r in review)
        summary.append({"topic": topic, "papers": len(rows), **count, "models": "; ".join(models),
                        "review_pending": pending})
        print(f"{topic:30} {len(rows):7} {count['kept']:6} {count['to_review']:9} {count['audit']:6} "
              f"{count['excluded']:9}  {', '.join(models)}"
              + (f"  ({count['waiting']} waiting for a model)" if count["waiting"] else "")
              + (f"  ({count['not_screened']} not screened)" if count["not_screened"] else ""))
    write_csv(os.path.join(OUT_DIR, "counts.csv"), summary, list(summary[0]))


def validation(topic):
    """Create a blind random sample of screened papers, or compare your labels with each model."""
    path = os.path.join(CHECKS_DIR, f"{topic}_second_reviewer_sample.csv")
    sample = read_csv(path)
    models = model_decisions(topic)
    if not sample:
        papers = {paper_key(p): p for p in read_csv(os.path.join(PAPERS_DIR, f"{topic}_papers.csv"))}
        keys = sorted(k for k in papers if any(k in d for d in models.values()))
        random.Random(1).shuffle(keys)
        rows = [{**papers[k], "key": k, "your_label": ""} for k in keys[:VALIDATION_SIZE]]
        write_csv(path, rows, ["your_label", "title", "abstract", "key"])
        print(f"Created {path} with {len(rows)} papers. Fill your_label with yes or no, without looking at the\n"
              "models' answers, then run this command again to see the agreement.")
        return
    labels = {r["key"]: r["your_label"].strip().lower() for r in sample
              if r["your_label"].strip().lower() in ("yes", "no")}
    if not labels:
        print(f"No labels yet in {path}.")
        return
    print(f"{topic}: {len(labels)} papers labelled, {sum(v == 'yes' for v in labels.values())} relevant")
    for model, decisions in models.items():
        judged = {k: v for k, v in labels.items() if k in decisions}
        if not judged:
            continue
        said = {k: "yes" if kept(decisions[k]["decision"]) else "no" for k in judged}
        agree = sum(said[k] == v for k, v in judged.items())
        relevant = [k for k, v in judged.items() if v == "yes"]
        line = f"  {model}: agreement {agree} of {len(judged)} ({100 * agree / len(judged):.0f}%)"
        if relevant:
            line += f" | relevant papers kept (sensitivity) {sum(said[k] == 'yes' for k in relevant)} of {len(relevant)}"
        print(line)


def main():
    parser = argparse.ArgumentParser(description="Combine the models' decisions; list the papers you decide.")
    parser.add_argument("--markdown", metavar="TOPIC", help="write the review of a topic as a Markdown file to read and answer")
    parser.add_argument("--validation", metavar="TOPIC", help="create or check the validation sample of a topic")
    args = parser.parse_args()
    csv.field_size_limit(10**9)
    if args.markdown:
        write_markdown(args.markdown)
    elif args.validation:
        validation(args.validation)
    else:
        main_decide()


if __name__ == "__main__":
    main()
