# Name in the author's project: RQ1 - Literature review/2_clean_and_filter.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
2_clean_and_filter.py - step 2: from search results to the research papers of each topic.

For each topic of 2_clean_and_filter.yaml, joins the papers of its searches (1_search/), and:
  1. merges duplicates: the same DOI, or the same title and year (a preprint and its
     published version, a record without a DOI);
  2. removes records that aren't research papers (not_papers in 2_clean_and_filter.yaml): titles that
     start with words such as erratum, correction or retracted; publication types such as
     editorial, letter, comment, book review or news (and Scopus's codes ed, le, no, er);
     spam titles such as pirate-movie streaming pages;
  3. marks each paper with the topic's title rule (title_rule) and near misses (near_miss),
     using the word lists of 1_search.yaml. The marks don't remove anything.

A paper's title and abstract, once written here, are kept on later runs: when the databases
give another version of the same paper (other capitalization, another database's abstract),
the earlier text stays, so a new search doesn't change what the models read. Only an empty
abstract is filled when one is found; that paper is then screened again (step 3).

Writes, in 2_clean_and_filter/:
  <topic>_papers.csv    the research papers, with title_rule and near_miss
  <topic>_removed.csv   every removed record, with the reason
  counts.csv      per topic: records, removed by kind, papers, without abstract, title-rule marks

Usage:
  python 2_clean_and_filter.py
"""

import collections
import csv
import os
import re

import yaml

SEARCH_SETTINGS = "1_search.yaml"
SETTINGS = "2_clean_and_filter.yaml"
IN_DIR = "1_search"
OUT_DIR = "2_clean_and_filter"
COLUMNS = [
    "short_citation", "title", "authors", "year", "publication_date", "venue", "doi", "url",
    "citations", "citations_per_year", "access", "open_pdf_url", "abstract", "abstract_source",
    "publication_type", "language", "pmid", "openalex_id", "found_by", "referenced_works", "reference_source",
]
OUT_COLUMNS = ["title_rule", "near_miss"] + COLUMNS
KEPT_TEXT = ("title", "abstract")      # fields kept from the earlier version of a paper
REJECTED = os.path.join("1_search", "abstract_rejected.csv")   # texts step 1 removed as not abstracts


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, columns):
    with open(path, "w", encoding="utf-8-sig", newline="") as file:   # utf-8-sig opens well in Excel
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


def merge_sources(*values):
    sources = [s for value in values for s in str(value).split("; ") if s]
    return "; ".join(dict.fromkeys(sources))


def terms_regex(terms):
    """A pattern matching any of the terms, ignoring case. A term must start at the
    beginning of a word; '*' allows any ending."""
    parts = []
    for term in dict.fromkeys(terms):
        regex = re.escape(term).replace(r"\*", r"\w*")
        parts.append(r"\b" + regex + (r"\b" if re.search(r"\w$", term) else ""))
    return re.compile("|".join(parts), re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. Duplicates
# ---------------------------------------------------------------------------

def load_searches(names):
    """All papers of the given searches, without duplicates."""
    papers = {}
    for name in names:
        path = os.path.join(IN_DIR, f"{name}.csv")
        if not os.path.exists(path):
            print(f"  missing {path} (run 1_search.py first)")
            continue
        for row in read_csv(path):
            key = paper_key(row)
            if key in papers:
                papers[key]["found_by"] = merge_sources(papers[key]["found_by"], row["found_by"])
            else:
                papers[key] = row
    return merge_same_titles(list(papers.values()))


PREPRINT = re.compile(r"arxiv|medrxiv|biorxiv|psyarxiv|osf|ssrn|research square|preprint|authorea|techrxiv", re.IGNORECASE)


def is_preprint(row):
    """A preprint server in the venue, or a preprint server's DOI."""
    return bool(PREPRINT.search(f"{row.get('venue', '')} {row.get('doi', '')}"))


def merge_same_titles(rows):
    """Records with the same title and year are one paper (with and without a DOI, or a
    preprint and its published version): merged, keeping the one with a DOI; among those
    the published version, not a preprint; then the one with an abstract; among preprints
    the latest version (v2 over v1); any other tie goes to the first record found. A field the kept record lacks (an abstract) is filled
    from the others. Before 6 Nov 2026 a tie went to the first record found, so a preprint
    could replace its published version (found in the Reddit review).
    Very short titles are left alone, since different papers can share them."""
    groups = {}
    for row in rows:
        title = re.sub(r"[^a-z0-9]", "", row.get("title", "").lower())
        key = (title, row.get("year")) if len(title) >= 20 else id(row)
        groups.setdefault(key, []).append(row)
    merged = []
    for group in groups.values():
        group.sort(key=lambda r: (bool(r.get("doi")), not is_preprint(r), bool(r.get("abstract")), (r.get("publication_date") or "") if is_preprint(r) else ""), reverse=True)
        base = group[0]
        for other in group[1:]:
            for field, value in other.items():
                if value and not base.get(field):
                    base[field] = value
            base["found_by"] = merge_sources(base["found_by"], other["found_by"])
        merged.append(base)
    return merged


def rejected_texts():
    """The texts step 1 removed from the abstract field (placeholders, the title repeated...),
    by paper: they must not come back as a paper's earlier text."""
    found = set()
    for row in read_csv(REJECTED):
        text = " ".join((row.get("abstract_text") or "").split())
        for key in (row.get("doi"), re.sub(r"[^a-z0-9]", "", (row.get("title") or "").lower())):
            if key:
                found.add((key, text))
    return found


def keep_earlier_text(rows, earlier):
    """The title and abstract a paper had in the earlier run stay; an empty abstract is filled.
    An earlier abstract that step 1 has since removed as not an abstract is not brought back."""
    changed = 0
    rejected = rejected_texts()
    for row in rows:
        old = earlier.get(paper_key(row))
        if not old:
            continue
        for field in KEPT_TEXT:
            if field == "abstract" and old.get(field):
                text = " ".join(old[field].split())
                keys = (old.get("doi"), re.sub(r"[^a-z0-9]", "", (old.get("title") or "").lower()))
                if any(k and (k, text) in rejected for k in keys):
                    continue
            if old.get(field) and row.get(field) != old[field]:
                row[field] = old[field]
        if row.get("abstract") and not old.get("abstract"):
            changed += 1
    return changed


# ---------------------------------------------------------------------------
# 2. Non-papers
# ---------------------------------------------------------------------------

def reason_not_paper(row, rules, patterns):
    """Why a record isn't a research paper, or '' if it is one."""
    title = " ".join(row.get("title", "").lower().split())
    for word in rules.get("title_starts_with", []):
        if title.startswith(word):
            return f"title starts with '{word}'"
    for pattern in patterns:
        if pattern.search(title):
            return "spam title"
    kinds = [kind.strip().lower() for kind in row.get("publication_type", "").split(";")]
    for kind in kinds:
        if kind in rules.get("publication_type_values", []):
            return f"conference abstract (publication type '{kind}')"
        if kind in rules.get("publication_type_codes", []):
            return f"publication type '{kind}'"
        for word in rules.get("publication_types", []):
            if word in kind:
                return f"publication type '{kind}'"
    return ""


# ---------------------------------------------------------------------------
# 3. Title rules
# ---------------------------------------------------------------------------

def terms_pattern(blocks, block_names):
    terms = []
    for name in block_names:
        if name not in blocks:
            raise SystemExit(f"Unknown block '{name}' (not in {SEARCH_SETTINGS})")
        terms += blocks[name].get("core", [])
    return terms_regex(terms)


def words_pattern(words):
    if not words:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)


def apply_rules(topic, rows, blocks):
    """Mark title_rule and near_miss: the rule passes when every 'title' line is in the title
    and every 'title_or_abstract' line is in the title or abstract; a near miss fails only one
    'title' line, which is still in the abstract."""
    title_lines = [terms_pattern(blocks, line) for line in topic.get("title", [])]
    text_lines = [terms_pattern(blocks, line) for line in topic.get("title_or_abstract", [])]
    exclude = words_pattern(topic.get("exclude_if_title_has", []))
    for row in rows:
        title = row.get("title", "")
        text = title + " " + row.get("abstract", "")
        in_title = [bool(line.search(title)) for line in title_lines]
        in_text = [bool(line.search(text)) for line in title_lines]
        allowed = all(line.search(text) for line in text_lines) and not (exclude and exclude.search(title))
        passes = allowed and all(in_title)
        near = allowed and not passes and all(in_text) and sum(in_title) >= len(title_lines) - 1
        row["title_rule"] = "yes" if passes else "no"
        row["near_miss"] = "yes" if near else "no"


def main():
    csv.field_size_limit(10**9)
    with open(SEARCH_SETTINGS, encoding="utf-8") as file:
        blocks = yaml.safe_load(file)["term_blocks"]
    with open(SETTINGS, encoding="utf-8") as file:
        config = yaml.safe_load(file)
    rules = config.get("not_papers", {})
    patterns = [re.compile(p) for p in rules.get("title_patterns", [])]
    os.makedirs(OUT_DIR, exist_ok=True)

    summary = []
    for name, topic in config["topics"].items():
        rows = load_searches(topic["files"])
        earlier = {paper_key(r): r for r in read_csv(os.path.join(OUT_DIR, f"{name}_papers.csv"))
                   + read_csv(os.path.join(OUT_DIR, f"{name}_removed.csv"))}
        filled = keep_earlier_text(rows, earlier)
        papers, removed = [], []
        for row in rows:
            reason = reason_not_paper(row, rules, patterns)
            (removed if reason else papers).append(dict(row, reason=reason) if reason else row)
        apply_rules(topic, papers, blocks)
        write_csv(os.path.join(OUT_DIR, f"{name}_papers.csv"), papers, OUT_COLUMNS)
        write_csv(os.path.join(OUT_DIR, f"{name}_removed.csv"), removed, ["reason"] + COLUMNS)

        kinds = collections.Counter("spam" if r["reason"] == "spam title" else
                                    "retracted" if "retract" in r["reason"] else
                                    "conference_abstract" if r["reason"].startswith("conference abstract") else "other" for r in removed)
        no_abstract = sum(1 for p in papers if not p.get("abstract", "").strip())
        line = {"topic": name, "records": len(rows), "spam": kinds["spam"], "retracted": kinds["retracted"],
                "conference_abstracts": kinds["conference_abstract"], "other_non_papers": kinds["other"], "papers": len(papers), "without_abstract": no_abstract,
                "share_without_abstract": f"{100 * no_abstract / len(papers):.0f}%" if papers else "",
                "title_rule_yes": sum(p["title_rule"] == "yes" for p in papers),
                "near_misses": sum(p["near_miss"] == "yes" for p in papers)}
        summary.append(line)
        print(f"{name}: {len(rows)} records, {len(removed)} not papers, {len(papers)} papers "
              f"({no_abstract} without abstract), {line['title_rule_yes']} pass the title rule, "
              f"{line['near_misses']} near misses" + (f"; {filled} abstracts found since the last run" if filled else ""))
    write_csv(os.path.join(OUT_DIR, "counts.csv"), summary, list(summary[0]))


if __name__ == "__main__":
    main()
