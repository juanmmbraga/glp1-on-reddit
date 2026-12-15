# Name in the author's project: RQ1 - Literature review/3_abstract_screening/choosing_the_models/model_choice.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
model_choice.py - choose the screening models by testing them on papers with a known answer.

The question: which open models should screen the papers? To answer it we need papers whose
relevance is known, so we can count how many relevant papers each model keeps. The known
answer comes from a strong reference model (Claude Opus 5.5) that reads each paper twice.

Run from the project folder, one step at a time (settings: model_choice.yaml):

  python 3_abstract_screening/choosing_the_models/model_choice.py draw
      1. Takes the topic's papers that pass the title rule or miss it by one part, puts them
         in one list, shuffled with a fixed seed.
      2. Fetches each paper's abstract from open sources only (OpenAlex, then PubMed) and
         writes candidates.csv. A paper with no abstract there stays in the list, with its
         title only: the models read it that way in the real screening too.
      3. Cuts the list into batches for the reference reader (to_label/).
  -> the reference reader (Claude Opus) labels the batches, see to_label/instructions.md

  python 3_abstract_screening/choosing_the_models/model_choice.py select
      Reads the labels, turns each paper's answers into yes / borderline / no, and takes the
      first papers of each group in list order: the test set (test_set_ids.csv, test_set_texts.csv).

  python 3_abstract_screening.py --model gemma4:12b --model-choice        (once per model, see README)
      The models read the test set. Answers already given for the same text are reused.

  python 3_abstract_screening/choosing_the_models/model_choice.py score
      Counts, per model, how many relevant papers it kept and how many irrelevant ones it
      dropped, and compares the models two by two -> results.md.

Files, in 3_abstract_screening/choosing_the_models/:
  model_choice.yaml     the settings
  candidates.csv        the list, with the open text of each paper (private: abstracts)
  to_label/             the batches and instructions given to the reference reader (private)
  opus_answers/        the reference reader's raw answers: criteria met / not_met / unclear (private)
  reference_labels.csv  the same answers as a table, one row per paper and pass
  selection.md          what the list and the labels look like, and the size of the test set
  test_set_ids.csv      the test set without text: group, pile, source of the text
  test_set_texts.csv    the test set with text, read by 3_abstract_screening.py (private: abstracts)
  results.md            the models' scores
"""

import argparse
import collections
import csv
import datetime
import glob
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
import xml.etree.ElementTree as ET

import requests
import yaml

FOLDER = "3_abstract_screening/choosing_the_models"
SETTINGS_FILE = os.path.join(FOLDER, "model_choice.yaml")
CANDIDATES = os.path.join(FOLDER, "candidates.csv")
LABELLING = os.path.join(FOLDER, "to_label")
LABELS = os.path.join(FOLDER, "opus_answers")
GROUPS = ("yes", "borderline", "no")      # borderline: a judgement call (a criterion unclear in at least one pass)

spec = importlib.util.spec_from_file_location("screen", "3_abstract_screening.py")      # the screening code
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)
screen_csv = screen.read_csv
csv.field_size_limit(10**9)


def settings():
    with open(SETTINGS_FILE, encoding="utf-8") as file:
        return yaml.safe_load(file)


def write_csv(path, rows, columns):
    screen.write_csv(path, rows, columns)


# ---------------------------------------------------------------------------
# draw: the list and its open texts
# ---------------------------------------------------------------------------

def abstract_from_openalex(word_positions):
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not word_positions:
        return ""
    by_position = {pos: word for word, positions in word_positions.items() for pos in positions}
    return " ".join(by_position[pos] for pos in sorted(by_position))


def not_an_abstract(text, title):
    """The rules of step 1 (1_search.py, not_an_abstract): no letters, a placeholder such as
    'None' or 'No abstract available', or the title repeated."""
    plain = re.sub(r"^[\W_]+|[\W_]+$", "", text)
    if not re.search(r"[^\W\d_]", text):
        return True
    if re.fullmatch(r"(none|n/?a|nil|null|not available|unavailable|not applicable)", plain, re.I):
        return True
    if re.match(r"(no abstract|abstract\s+(is\s+)?(not\s+|un)available|abstract\s+not\s+provided)", plain, re.I):
        return True
    squash = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    return squash(text) == squash(title)


def get(url, params):
    for attempt in range(4):
        try:
            response = requests.get(url, params=params, headers={"User-Agent": "thesis-literature-review"}, timeout=60)
            if response.status_code == 200:
                return response
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f"cannot reach {url}")


def fetch_openalex(papers):
    """{paper index: abstract} for the papers OpenAlex has an abstract for (by OpenAlex id, else DOI)."""
    found, key = {}, os.environ.get("OPENALEX_API_KEY")
    by_id = {p["openalex_id"]: i for i, p in enumerate(papers) if p["openalex_id"]}
    by_doi = {p["doi"].lower(): i for i, p in enumerate(papers) if p["doi"] and not p["openalex_id"]}
    for lookups, field in ((list(by_id), "openalex_id"), (list(by_doi), "doi")):
        for start in range(0, len(lookups), 50):
            chunk = lookups[start:start + 50]
            value = "|".join(chunk) if field == "openalex_id" else "|".join(f"https://doi.org/{d}" for d in chunk)
            params = {"filter": f"{field}:{value}", "select": "id,doi,abstract_inverted_index", "per-page": 50}
            if key:
                params["api_key"] = key
            for work in get("https://api.openalex.org/works", params).json().get("results", []):
                short = work["id"].rsplit("/", 1)[-1]
                doi = (work.get("doi") or "").replace("https://doi.org/", "").lower()
                index = by_id.get(short, by_doi.get(doi))
                if index is not None:
                    found[index] = abstract_from_openalex(work.get("abstract_inverted_index"))
            time.sleep(0.3)
    return found


def fetch_pubmed(papers, wanted):
    """{paper index: abstract} from PubMed for the papers in `wanted` that have a PubMed id."""
    found, by_pmid = {}, {papers[i]["pmid"]: i for i in wanted if papers[i]["pmid"]}
    ids = list(by_pmid)
    for start in range(0, len(ids), 100):
        params = {"db": "pubmed", "id": ",".join(ids[start:start + 100]), "retmode": "xml", "tool": "thesis_literature_review"}
        root = ET.fromstring(get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi", params).content)
        for article in root.iter("PubmedArticle"):
            pmid = article.findtext(".//MedlineCitation/PMID")
            text = " ".join("".join(part.itertext()).strip() for part in article.iter("AbstractText"))
            if pmid in by_pmid:
                found[by_pmid[pmid]] = text
        time.sleep(0.4)
    return found


def instructions(topic):
    """What the reference reader is told: the same criteria the models read."""
    criteria = "\n".join(f"- {name}: {text}" for name, text in screen.criteria_of(topic).items())
    exclusions = "\n".join(f"- {e}" for e in topic.get("model_exclusions") or [])
    names = list(screen.criteria_of(topic))
    form = ", ".join(f'"{n}": "met, not_met or unclear"' for n in names)
    return f"""# Instructions for the reference reader

You are the reference reader of a test that compares screening models. For each paper in your
batch file (one JSON object per line: id, title, abstract), decide whether it belongs to this
topic: {topic['description']}

Check each criterion below as `met`, `not_met` or `unclear`, using only the paper's title and
abstract. Answer `not_met` only when the text clearly shows the criterion is not met; answer
`unclear` when the text does not settle it. Where a paper has no abstract, judge from the title
alone. Judge every paper on its own, independently of the others.

Criteria:
{criteria}

Examples of papers that do not fit:
{exclusions}

Write your answers to the answers file named in your task: one JSON object per line, one line
per paper, in the same order as the batch file, in exactly this form:

{{"id": "<the paper's id>", "criteria": {{{form}}}, "text_is_abstract": "yes or no"}}

`text_is_abstract` is `no` if the abstract field holds something that is not a paper's abstract
(a web page, a fragment, another work's summary), and `yes` otherwise, including when there is no
abstract.

Use only the batch file. Do not open any other file of the project, do not search the web, and do
not add anything else to the answers file.
"""


def draw(args):
    if os.path.exists(CANDIDATES) and not args.again:
        raise SystemExit(f"{CANDIDATES} exists. The list is fixed once drawn; use --again to draw it anew "
                         "(the labels would have to be made again).")
    config = settings()
    topics = screen.load_topics()
    topic = topics[config["topic"]]
    papers = [p for p in screen_csv(os.path.join(screen.PAPERS_DIR, f"{config['topic']}_papers.csv"))
              if "yes" in (p["title_rule"], p["near_miss"])]
    papers.sort(key=screen.paper_key)
    random.Random(config["seed"]).shuffle(papers)
    print(f"{len(papers)} papers pass the title rule or miss it by one part")

    texts, source = {}, {}
    for name in config["text_sources"]:
        wanted = [i for i in range(len(papers)) if i not in texts]
        found = fetch_openalex(papers) if name == "openalex" else fetch_pubmed(papers, wanted)
        for i, text in found.items():
            if i not in texts and text and not not_an_abstract(text, papers[i]["title"]):
                texts[i], source[i] = text, name
        print(f"  {name}: {len(texts)} papers with a usable abstract so far")

    today = datetime.date.today().isoformat()
    rows = []
    for i, p in enumerate(papers):
        rows.append({"id": f"{i + 1:03d}", "key": screen.paper_key(p),
                     "pile": "title_rule" if p["title_rule"] == "yes" else "near_miss",
                     "title": p["title"], "year": p["year"], "doi": p["doi"], "openalex_id": p["openalex_id"],
                     "pmid": p["pmid"], "abstract": texts.get(i, ""), "abstract_source": source.get(i, "none"),
                     "input_kind": "title_and_abstract" if i in texts else "title_only", "fetched_on": today})
    write_csv(CANDIDATES, rows, list(rows[0]))

    os.makedirs(LABELLING, exist_ok=True)
    with open(os.path.join(LABELLING, "instructions.md"), "w", encoding="utf-8") as file:
        file.write(instructions(topic))
    for number in range(1, config["passes"] + 1):          # each pass cuts the list in different batches
        order = list(rows)
        if number > 1:
            random.Random(config["seed"] + number - 1).shuffle(order)
        for batch, start in enumerate(range(0, len(order), config["batch_size"]), 1):
            path = os.path.join(LABELLING, f"pass{number}_batch{batch:02d}.jsonl")
            with open(path, "w", encoding="utf-8") as file:
                for r in order[start:start + config["batch_size"]]:
                    file.write(json.dumps({"id": r["id"], "title": r["title"],
                                           "abstract": r["abstract"] or "(no abstract available)"},
                                          ensure_ascii=False) + "\n")
    counts = collections.Counter((r["pile"], r["input_kind"]) for r in rows)
    print(f"{len(rows)} papers in {CANDIDATES}:", dict(counts))
    print(f"batches for the reference reader in {LABELLING}/ ({config['passes']} passes)")


# ---------------------------------------------------------------------------
# select: the test set
# ---------------------------------------------------------------------------

def read_labels(config, criteria_names):
    """{pass: {id: (label, flag, criteria values)}} from opus_answers/pass<k>_batch<nn>.jsonl."""
    result = {}
    for number in range(1, config["passes"] + 1):
        result[number] = {}
        for path in sorted(glob.glob(os.path.join(LABELS, f"pass{number}_batch*.jsonl"))):
            with open(path, encoding="utf-8") as file:
                for line in file:
                    if not line.strip():
                        continue
                    answer = json.loads(line)
                    values = [str((answer.get("criteria") or {}).get(n, "")).lower() for n in criteria_names]
                    if not all(v in screen.ANSWERS for v in values):
                        raise SystemExit(f"{path}: unusable criteria for paper {answer.get('id')}: {values}")
                    label = "no" if "not_met" in values else "yes" if all(v == "met" for v in values) else "borderline"
                    result[number][answer["id"]] = (label, str(answer.get("text_is_abstract", "")).lower(), values)
    return result


def select(args):
    config = settings()
    topic = screen.load_topics()[config["topic"]]
    candidates = screen_csv(CANDIDATES)
    labels = read_labels(config, list(screen.criteria_of(topic)))
    missing = {k: [c["id"] for c in candidates if c["id"] not in labels[k]] for k in labels}
    if any(missing.values()):
        raise SystemExit("labels are missing: " + "; ".join(f"pass {k}: {len(v)} papers" for k, v in missing.items() if v))

    for c in candidates:             # the label is the passes' common answer; if they differ, borderline
        passes = [labels[k][c["id"]][0] for k in sorted(labels)]
        c["passes"] = "/".join(passes)
        c["label"] = passes[0] if len(set(passes)) == 1 else "borderline"
        c["text_flags"] = sum(labels[k][c["id"]][1] == "no" for k in labels)
        if c["input_kind"] == "title_and_abstract" and c["text_flags"]:
            c["input_kind"] = "flagged_text"      # the text stays as it is (the models read it so in the real screening)
    available = collections.Counter(c["label"] for c in candidates)
    size = min(config["group_size"], *(available[g] for g in GROUPS))
    chosen = []
    for group in GROUPS:
        chosen += [c for c in candidates if c["label"] == group][:size]
    chosen.sort(key=lambda c: c["id"])

    names = list(screen.criteria_of(topic))
    write_csv(os.path.join(FOLDER, "reference_labels.csv"),       # the reference reader's answers as a table (publishable: no text)
              [dict(zip(["id", "pass"] + names + ["flagged_text"], [c["id"], k] + labels[k][c["id"]][2] +
                        ["yes" if labels[k][c["id"]][1] == "no" else "no"]))
               for c in candidates for k in sorted(labels)], ["id", "pass"] + names + ["flagged_text"])
    write_csv(os.path.join(FOLDER, "test_set_ids.csv"), chosen,
              ["id", "label", "passes", "pile", "input_kind", "abstract_source", "text_flags", "key"])
    write_csv(os.path.join(FOLDER, "test_set_texts.csv"), chosen,
              ["label", "id", "pile", "input_kind", "key", "title", "abstract"])

    clash = sum(set(c["passes"].split("/")) == {"yes", "no"} for c in candidates)
    lines = [f"# Selection of the test set", "",
             f"Topic `{config['topic']}`; {len(candidates)} papers in the list (title rule or one part missed).", "",
             "## Texts", "", "Kinds of text: an abstract; text the reference reader flagged as not an abstract in at least one "
             "pass (a web page, a fragment; kept as it is, since the real screening reads it too); title only (no open abstract).", "",
             "| Pile | Papers | Abstract | Text flagged | Title only |", "|---|---|---|---|---|"]
    for pile in ("title_rule", "near_miss"):
        rows = [c for c in candidates if c["pile"] == pile]
        lines.append(f"| {pile} | {len(rows)} | {sum(c['input_kind'] == 'title_and_abstract' for c in rows)} | "
                     f"{sum(c['input_kind'] == 'flagged_text' for c in rows)} | {sum(c['input_kind'] == 'title_only' for c in rows)} |")
    sources = collections.Counter(c["abstract_source"] for c in candidates)
    lines += ["", "Sources of the abstracts: " + ", ".join(f"{k} {v}" for k, v in sources.most_common()) + ".", "",
              "## Labels of the reference reader", "",
              f"Each paper was read in two passes; it is borderline if at least one pass left a criterion unclear. "
              f"Passes that gave a yes against a no: {clash}.", "",
              "| Label | Papers | Abstract | Text flagged | Title only |", "|---|---|---|---|---|"]
    for group in GROUPS:
        rows = [c for c in candidates if c["label"] == group]
        lines.append(f"| {group} | {len(rows)} | " + " | ".join(
            str(sum(c["input_kind"] == k for c in rows)) for k in ("title_and_abstract", "flagged_text", "title_only")) + " |")
    lines += ["", "## Test set", "",
              f"{size} papers per group (the setting is {config['group_size']}; the smallest group in the list has "
              f"{min(available[g] for g in GROUPS)}). Per group, the first papers in list order.", ""]
    chosen_counts = collections.Counter((c["label"], c["pile"]) for c in chosen)
    lines += ["| Group | title_rule | near_miss | Abstract | Text flagged | Title only |", "|---|---|---|---|---|---|"]
    for group in GROUPS:
        lines.append(f"| {group} | {chosen_counts[(group, 'title_rule')]} | {chosen_counts[(group, 'near_miss')]} | " + " | ".join(
            str(sum(c["label"] == group and c["input_kind"] == k for c in chosen))
            for k in ("title_and_abstract", "flagged_text", "title_only")) + " |")
    with open(os.path.join(FOLDER, "selection.md"), "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ---------------------------------------------------------------------------
# score: how the models did
# ---------------------------------------------------------------------------

def mcnemar(a, b):
    """Exact two-sided p-value of a paired comparison: a and b are lists of True/False per paper."""
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return 1.0, only_a, only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return min(1.0, 2 * tail), only_a, only_b


GRADE = {"yes": 2, "borderline": 1, "no": 0}          # the reference labels
ANSWER = {"include": 2, "uncertain": 1, "exclude": 0}  # what a model (or a pair) says


def pair_answer(x, y):
    """What the screening does with two answers: both include = include, both exclude = exclude,
    anything else (a disagreement, or an uncertain) goes to the author = uncertain."""
    return x if x == y else "uncertain"


def weighted_kappa(reference, answers):
    """Cohen's weighted kappa (quadratic weights) between two lists of grades 0/1/2."""
    n, k = len(reference), 3
    obs = [[0] * k for _ in range(k)]
    for r, a in zip(reference, answers):
        obs[r][a] += 1
    row = [sum(obs[i]) for i in range(k)]
    col = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    weight = lambda i, j: ((i - j) / (k - 1)) ** 2
    seen = sum(weight(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    expected = sum(weight(i, j) * row[i] * col[j] for i in range(k) for j in range(k)) / n ** 2
    return 1 - seen / expected if expected else 0.0


def pair_ranking(config, ran, papers, group, kept, level, with_big=False):
    """The chosen metrics for every pair of models that are small enough, best first (see Methods Study Guide A2b).
    with_big=True ranks every pair of the models run, the large ones too, and marks the pairs that were not
    eligible; ties are still counted against the best eligible pair, as in the choice."""
    big = set(config.get("too_big", []))
    tie = config.get("kappa_tie", 0.015)
    reference = [GRADE[p["label"]] for p in papers]
    rows = []
    models = ran if with_big else [m for m in ran if m not in big]
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            answer = [ANSWER[pair_answer(level[a][p["id"]], level[b][p["id"]])] for p in papers]
            lost = sum(not kept[a][p["id"]] and not kept[b][p["id"]] for g in ("yes", "borderline") for p in group[g])
            relevant = len(group["yes"]) + len(group["borderline"])
            no_both = sum(not kept[a][p["id"]] and not kept[b][p["id"]] for p in group["no"])
            rows.append((weighted_kappa(reference, answer), 1 - lost / relevant, no_both, a, b))
    rows.sort(key=lambda r: -r[0])
    eligible = lambda a, b: a not in big and b not in big
    best = max(r[0] for r in rows if eligible(r[3], r[4]))
    if with_big:
        lines = ["", "## The chosen metrics, every pair including the large models, best first", "",
                 f"For reading only: the choice ranked only the pairs without {', '.join(sorted(big))}, left out for size "
                 "and time before the pairs were scored. Same measures as the table below; a pair is tied when it is "
                 f"eligible and its kappa is within {tie} of the best eligible pair ({best:.3f}).", "",
                 "| Rank | Model A | Model B | Weighted kappa (higher is better) | Recall of relevant papers (higher is better) | No dropped by both, of "
                 f"{len(group['no'])} (higher is better) | Eligible | Tied with the best |", "|---|---|---|---|---|---|---|---|"]
        for rank, (kappa, recall, no_both, a, b) in enumerate(rows, 1):
            ok = eligible(a, b)
            lines.append(f"| {rank} | {a} | {b} | {kappa:.3f} | {recall:.0%} | {no_both} | {'yes' if ok else 'no'} | "
                         f"{'yes' if ok and best - kappa <= tie else ''} |")
        return lines
    lines = ["", "## The chosen metrics, pairs of the smaller models, best first", "",
             f"Left out for size and time: {', '.join(sorted(big)) or 'none'}. Weighted kappa (quadratic weights) compares the pair's "
             "answer (both include = include, both exclude = exclude, anything else = uncertain) with the reference "
             f"(yes / borderline / no). A pair is tied with the best when its kappa is within {tie} of it "
             f"(best {best:.3f}; about three papers of the 150 moving one level).", "",
             "| Rank | Model A | Model B | Weighted kappa (higher is better) | Recall of relevant papers (higher is better) | No dropped by both, of "
             f"{len(group['no'])} (higher is better) | Tied with the best |", "|---|---|---|---|---|---|---|"]
    for rank, (kappa, recall, no_both, a, b) in enumerate(rows, 1):
        lines.append(f"| {rank} | {a} | {b} | {kappa:.3f} | {recall:.0%} | {no_both} | {'yes' if best - kappa <= tie else ''} |")
    return lines


def score(args):
    config = settings()
    topic = screen.load_topics()[config["topic"]]
    papers = screen_csv(os.path.join(FOLDER, "test_set_texts.csv"))
    kept = {}                                   # model -> {paper id: kept? or None if not run}
    level = {}                                  # model -> {paper id: include / uncertain / exclude}
    for model in config["models"]:
        answers = screen.load_answers(model)
        kept[model] = {}
        for p in papers:
            text_id = screen.text_id(screen.prompt_for(topic, p["title"], p["abstract"]))
            row = answers.get((config["topic"], p["key"], text_id, "model_choice")) or \
                answers.get((config["topic"], p["key"], text_id, "papers"))
            decision = (screen.decide(row["response"], topic) or {}).get("decision") if row else None
            kept[model][p["id"]] = None if decision is None else decision != "exclude"
            level.setdefault(model, {})[p["id"]] = decision
    ran = [m for m in config["models"] if all(v is not None for v in kept[m].values())]
    lines = ["# Results of the model-choice test", "",
             f"{len(papers)} papers: " + ", ".join(f"{g} {sum(p['label'] == g for p in papers)}" for g in GROUPS) + ". "
             "A model keeps a paper when it answers include or uncertain. Not run on every paper: "
             + (", ".join(m for m in config["models"] if m not in ran) or "none") + ".", "",
             "## Papers kept (relevant) and dropped (no)", "",
             "| Model | yes kept (higher is better) | borderline kept (higher is better) | no dropped (higher is better) | Recall, yes + borderline (higher is better) | Precision (higher is better) | F2 (higher is better) |",
             "|---|---|---|---|---|---|---|"]
    group = {g: [p for p in papers if p["label"] == g] for g in GROUPS}
    for model in ran:
        k = kept[model]
        tp = sum(k[p["id"]] for g in ("yes", "borderline") for p in group[g])
        fp = sum(k[p["id"]] for p in group["no"])
        relevant = len(group["yes"]) + len(group["borderline"])
        recall, precision = tp / relevant, (tp / (tp + fp) if tp + fp else 0)
        f2 = 5 * precision * recall / (4 * precision + recall) if precision + recall else 0
        lines.append(f"| {model} | {sum(k[p['id']] for p in group['yes'])}/{len(group['yes'])} | "
                     f"{sum(k[p['id']] for p in group['borderline'])}/{len(group['borderline'])} | "
                     f"{sum(not k[p['id']] for p in group['no'])}/{len(group['no'])} | {recall:.0%} | {precision:.0%} | {f2:.2f} |")
    lines += ["", "Precision and F2 depend on the mix of the test set (equal groups), so use them to compare models, "
                  "not as the models' real precision.", "",
              "## By kind of text and pile (relevant papers kept / relevant papers; no dropped / no)", "",
              "| Model | Part | Relevant kept (higher is better) | No dropped (higher is better) |", "|---|---|---|---|"]
    parts = [("abstract", lambda p: p["input_kind"] == "title_and_abstract"), ("text flagged", lambda p: p["input_kind"] == "flagged_text"),
             ("title only", lambda p: p["input_kind"] == "title_only"),
             ("title_rule", lambda p: p["pile"] == "title_rule"), ("near_miss", lambda p: p["pile"] == "near_miss")]
    for model in ran:
        for name, test in parts:
            rel = [p for p in papers if test(p) and p["label"] != "no"]
            non = [p for p in papers if test(p) and p["label"] == "no"]
            lines.append(f"| {model} | {name} | {sum(kept[model][p['id']] for p in rel)}/{len(rel)} | "
                         f"{sum(not kept[model][p['id']] for p in non)}/{len(non)} |")
    lines += ["", "## Two models compared on the same papers (exact McNemar test)", "",
              "| Model A | Model B | Relevant papers only A keeps | only B keeps | p | No papers only A drops | only B drops | p |",
              "|---|---|---|---|---|---|---|---|"]
    relevant = [p for p in papers if p["label"] != "no"]
    for i, a in enumerate(ran):
        for b in ran[i + 1:]:
            p1, a1, b1 = mcnemar([kept[a][p["id"]] for p in relevant], [kept[b][p["id"]] for p in relevant])
            p2, a2, b2 = mcnemar([not kept[a][p["id"]] for p in group["no"]], [not kept[b][p["id"]] for p in group["no"]])
            lines.append(f"| {a} | {b} | {a1} | {b1} | {p1:.3f} | {a2} | {b2} | {p2:.3f} |")
    # The screening works with two models: a paper is dropped only when both drop it, left in when both keep
    # it, and the disagreements go to the author. So the number that matters is what a pair loses.
    lines += ["", "## Pairs, as in the screening (dropped only when both models drop it)", "",
              "Lost = relevant papers both models drop (never seen by a person). To read = papers the two models "
              "disagree on (the author decides them). No left in = no papers at least one model keeps.", "",
              "| Model A | Model B | yes lost (lower is better) | borderline lost (lower is better) | Relevant kept, recall of the pair (higher is better) | No dropped by both (higher is better) | To read, models disagree (lower is less work) | No left in (lower is better) |",
              "|---|---|---|---|---|---|---|---|"]
    n_rel = len(relevant)
    for i, a in enumerate(ran):
        for b in ran[i + 1:]:
            yes_lost = sum(not kept[a][p["id"]] and not kept[b][p["id"]] for p in group["yes"])
            bor_lost = sum(not kept[a][p["id"]] and not kept[b][p["id"]] for p in group["borderline"])
            no_both = sum(not kept[a][p["id"]] and not kept[b][p["id"]] for p in group["no"])
            differ = sum(kept[a][p["id"]] != kept[b][p["id"]] for p in papers)
            no_in = len(group["no"]) - no_both
            lines.append(f"| {a} | {b} | {yes_lost}/{len(group['yes'])} | {bor_lost}/{len(group['borderline'])} | "
                         f"{1 - (yes_lost + bor_lost) / n_rel:.0%} | {no_both}/{len(group['no'])} | {differ} | {no_in} |")
    lines += pair_ranking(config, ran, papers, group, kept, level)
    lines += pair_ranking(config, ran, papers, group, kept, level, with_big=True)
    with open(os.path.join(FOLDER, "results.md"), "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Choose the screening models (see the top of this file).")
    parser.add_argument("action", choices=["draw", "select", "score"])
    parser.add_argument("--again", action="store_true", help="draw: draw the list anew even if it exists")
    args = parser.parse_args()
    {"draw": draw, "select": select, "score": score}[args.action](args)


if __name__ == "__main__":
    main()
