# Name in the author's project: RQ1 - Literature review/8_checks/recheck_on_another_machine.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
recheck_on_another_machine.py - are the screening decisions the same when the models run again elsewhere?

The 150 papers of the model-choice test (3_abstract_screening/choosing_the_models/) were answered by
both screening models (Gemma 4 12B, gpt-oss-20b) on a rented graphics card on 3 Nov 2026. Two more
sets of answers to exactly the same prompts exist or can be made:
  - another rented machine: 128 of the 150 papers had already been answered during the screening
    itself, with the same prompt, same model builds and same Ollama version, on another machine;
  - the author's computer: both models answer the 150 again there, with the same code, prompts,
    settings and builds (3_abstract_screening.py --model-choice --recheck DIR; see
    recheck_on_mac.sh).
The decision of each answer is worked out exactly as in the screening (read_answer in
3_abstract_screening.py), and the decisions are compared with the 3 Nov answers.

Run from the project folder:
  ~/.venvs/glp1_review_pipeline/bin/python 8_checks/recheck_on_another_machine.py [DIR=LABEL ...]
Each DIR holds the answers of one rerun (3_abstract_screening.py --model-choice --recheck DIR); LABEL says
where it ran, for example "another RTX A6000" or "the author's computer (MacBook Air M4)". Without
arguments: ~/glp1_local/recheck_mac, "the author's computer". The screening's own answers (only the
papers whose text did not change) are always compared too, as a record.

Writes, in 8_checks/:
  recheck_on_another_machine.md    the counts
  recheck_on_another_machine.csv   one row per paper and model: the decisions only (no text)
"""
import csv
import glob
import importlib.util
import json
import os
import sys

spec = importlib.util.spec_from_file_location("screen", "3_abstract_screening.py")    # the screening code
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)

MODELS = ["gemma4:12b", "gpt-oss:20b"]
NAMES = {"gemma4:12b": "Gemma 4 12B", "gpt-oss:20b": "gpt-oss-20b"}
REFERENCE_RUN = "2026-11-03_194-68-245-84"          # the model-choice run on the rented card
OUT = "8_checks/recheck_on_another_machine"


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as file:
        for line in file:
            try:
                row = json.loads(line)
            except ValueError:
                continue                            # a line cut short when a run stopped
            if row.get("response") is not None:
                rows.append(row)
    return rows


def decision(row, topics):
    try:
        return screen.read_answer(json.loads(row["response"]), topics[row["topic"]])["decision"]
    except (ValueError, KeyError, TypeError):
        return "no answer"


def pair_status(a, b):
    """The screening's rule for two models."""
    if a == b == "include":
        return "core"
    if a == b == "exclude":
        return "out"
    return "full text"


def compare(pairs):
    """pairs: [(reference decision, other decision)] -> (same, changes by kind)."""
    same = sum(a == b for a, b in pairs)
    kinds = {}
    for a, b in pairs:
        if a != b:
            kind = " / ".join(sorted((a, b)))
            kinds[kind] = kinds.get(kind, 0) + 1
    return same, kinds


def main():
    """Arguments: one or more reruns as DIR or DIR=LABEL (a DIR holds <model>/*.jsonl and runs.csv from
    3_abstract_screening.py --recheck). Without arguments: ~/glp1_local/recheck_mac, "the author's computer"."""
    reruns = []
    for arg in sys.argv[1:] or ["~/glp1_local/recheck_mac=the author's computer"]:
        d, _, label = arg.partition("=")
        reruns.append((os.path.expanduser(d), label or "the author's computer"))
    topics = screen.load_topics()
    places = {"other_rented_machine": "another rented machine (the screening; only papers with the same text there)"}
    for n, (d, label) in enumerate(reruns, 1):
        places[f"rerun_{n}"] = label
    rows, decisions = [], {}                        # decisions[(model, place)][key] = decision
    for model in MODELS:
        folder = os.path.join(screen.ANSWERS_DIR, screen.model_file(model))
        reference = {(r["key"], r["text_id"]): r for r in read_rows(os.path.join(folder, REFERENCE_RUN + ".jsonl"))
                     if r.get("set") == "model_choice"}
        found = {"other_rented_machine": {}}
        for path in sorted(glob.glob(os.path.join(folder, "*.jsonl"))):
            if os.path.basename(path).startswith(REFERENCE_RUN):
                continue
            for r in read_rows(path):
                ident = (r["key"], r["text_id"])
                if ident in reference and ident not in found["other_rented_machine"]:
                    found["other_rented_machine"][ident] = r
        for n, (d, label) in enumerate(reruns, 1):
            got = found.setdefault(f"rerun_{n}", {})
            for path in sorted(glob.glob(os.path.join(d, screen.model_file(model), "*.jsonl"))):
                for r in read_rows(path):
                    got.setdefault((r["key"], r["text_id"]), r)
            unmatched = len(set(got) - set(reference))
            if unmatched:
                print(f"{model}: {unmatched} answers in {d} have no matching prompt in the 3 Nov run (ignored)")
        for ident, ref in sorted(reference.items()):
            row = {"key": ident[0], "model": model, "reference": decision(ref, topics)}
            for place in places:
                row[place] = decision(found[place][ident], topics) if ident in found[place] else ""
            rows.append(row)
            for place in ["reference", *places]:
                if row[place]:
                    decisions.setdefault((model, place), {})[ident[0]] = row[place]

    with open(OUT + ".csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["key", "model", "reference", *places])
        writer.writeheader()
        writer.writerows(rows)
    with open(OUT + "_places.csv", "w", encoding="utf-8", newline="") as file:
        csv.writer(file).writerows([["column", "where"], ["reference", f"the model-choice run {REFERENCE_RUN}"],
                                    *[[k, v] for k, v in places.items()]])

    lines = ["# Are the decisions the same on another machine?", "",
             "Written by `8_checks/recheck_on_another_machine.py`. The reference is the model-choice run on a "
             f"rented card (`{REFERENCE_RUN}`, RTX A6000, 150 papers, both models). Each other answer used exactly the "
             "same prompt (same `text_id`). Decisions are worked out from the criteria as in the screening.", "",
             "| Model | Compared with | Papers | Same decision | Changes |", "|---|---|---|---|---|"]
    totals = {}
    for place, label in places.items():
        for model in MODELS:
            ref, oth = decisions.get((model, "reference"), {}), decisions.get((model, place), {})
            pairs = [(ref[k], oth[k]) for k in oth if k in ref]
            if not pairs:
                continue
            same, kinds = compare(pairs)
            t = totals.setdefault(place, [0, 0, {}])
            t[0] += len(pairs)
            t[1] += same
            for kind, n in kinds.items():
                t[2][kind] = t[2].get(kind, 0) + n
            changes = "; ".join(f"{kind}: {n}" for kind, n in sorted(kinds.items())) or "none"
            lines.append(f"| {NAMES[model]} | {label} | {len(pairs)} | {same} | {changes} |")
    lines.append("")
    for place, (n, same, kinds) in totals.items():
        firm = sum(v for k, v in kinds.items() if k == "exclude / include")
        label = places[place]
        lines.append(f"- **{label[0].upper() + label[1:]}:** {same} of {n} decisions the same; "
                     f"{firm} changed between include and exclude.")
        ref_a = decisions.get(("gemma4:12b", "reference"), {})
        ref_b = decisions.get(("gpt-oss:20b", "reference"), {})
        oth_a = decisions.get(("gemma4:12b", place), {})
        oth_b = decisions.get(("gpt-oss:20b", place), {})
        keys = [k for k in ref_a if k in ref_b and k in oth_a and k in oth_b]
        moved = [(pair_status(ref_a[k], ref_b[k]), pair_status(oth_a[k], oth_b[k])) for k in keys]
        moved = [m for m in moved if m[0] != m[1]]
        if keys:
            kinds_moved = {}
            for a, b in moved:
                kinds_moved[f"{a} -> {b}"] = kinds_moved.get(f"{a} -> {b}", 0) + 1
            lines.append(f"  Under the screening's rule for the pair (core / full text / out), {len(moved)} of "
                         f"{len(keys)} papers answered by both models there would have a different result"
                         + (f" ({'; '.join(f'{k}: {v}' for k, v in sorted(kinds_moved.items()))})." if moved else "."))
    for n, (d, label) in enumerate(reruns, 1):
        if f"rerun_{n}" not in totals:
            lines += ["", f"No answers from {label} yet (looked in `{d}`)."]
            continue
        runs = os.path.join(d, "runs.csv")
        if os.path.exists(runs):
            lines += ["", f"Runs on {label} (model, build, Ollama version, settings):", ""]
            with open(runs, encoding="utf-8-sig") as file:
                for r in csv.DictReader(file):
                    lines.append(f"- {r['started']}: {r['model']}, build {r['digest'][:12]}, Ollama "
                                 f"{r['ollama_version']}, {r['parallel']} at a time, options {r['options']}, "
                                 f"think {r['think']}, {r['answered']} answers")
    with open(OUT + ".md", "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
