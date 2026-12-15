# Name in the author's project: RQ1 - Literature review/4_full_text_screening/read_with_models/screen_fulltext.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
screen_fulltext.py - step 6 of the full-text tie-break (see Plan.md): gpt-oss 20B (local, Ollama) reads the
text of each "to review" GLP-1 paper and answers with the same three criteria as the title-and-abstract
screening. The criteria and the examples are read from 3_abstract_screening/glp1_on_social_media_prompt.txt, word
for word, so they cannot drift; only the instructions around them change (full text instead of abstract).

Text longer than MAX_CHARS is cut at that length (the start of the paper, where the aim and the methods
usually are); the answer records that. Papers with no full text are not asked: they are "no full text".

Writes fulltext_answers.jsonl (one line per paper, resumable) and a run record in fulltext_run.json.

Usage (from the review folder):
  ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/read_with_models/screen_fulltext.py --pilot 6
  ~/.venvs/glp1_review_pipeline/bin/python 4_full_text_screening/read_with_models/screen_fulltext.py
"""

import argparse
import csv
import json
import os
import re
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
URL = "http://localhost:11434/api/generate"
BASE = "http://localhost:11434"
MAX_CHARS = 40000   # about 10,000 tokens: with the prompt and the reasoning it fits the 16,384-token context
ANSWERS = ["met", "not_met", "unclear"]

HEAD = """You are deciding whether a paper belongs in a literature review. Earlier, two models screened this paper from its title and abstract alone and could not agree, or were not sure. You now have the paper's text (its reference list has been removed). Judge from what the paper actually does, mainly its aims, methods and data, not from its introduction or the way it frames the topic. Use only the text below, not outside knowledge. The paper may be in any language.

"""

TAIL = """
For each criterion, answer "met", "not_met" or "unclear". Use "not_met" when the text shows that the criterion is not satisfied. Use "unclear" only when the text, read as a whole, still does not settle it; do not use "unclear" just because the abstract was short.
Then give the evidence in a few short sentences, with a brief quote from the text (in the original language) for each criterion, including those that are met (for online_content, quote where the paper says what data it collected and analysed), and decide:
- "include" if every criterion is met
- "uncertain" if no criterion is not_met but at least one is unclear
- "exclude" if at least one criterion is not_met
Finally, give a score from 0 to 100 for how well the paper fits the topic.

Title: {title}
{note}Text:
{text}

Answer only with JSON in this form:
{{"criteria": {{"glp1_drugs": "met, not_met or unclear", "online_content": "met, not_met or unclear", "research": "met, not_met or unclear"}}, "evidence": "...", "decision": "include, uncertain or exclude", "score": 0}}"""

SCHEMA = {"type": "object", "properties": {
    "criteria": {"type": "object", "properties": {k: {"type": "string", "enum": ANSWERS} for k in ("glp1_drugs", "online_content", "research")},
                 "required": ["glp1_drugs", "online_content", "research"]},
    "evidence": {"type": "string"}, "decision": {"type": "string", "enum": ["include", "uncertain", "exclude"]},
    "score": {"type": "integer"}}, "required": ["criteria", "evidence", "decision", "score"]}


def criteria_block():
    text = open(f"{ROOT}/3_abstract_screening/prompts/glp1_on_social_media_prompt.txt", encoding="utf-8").read()
    start, end = text.index("Topic:"), text.index("For each criterion, answer")
    return text[start:end].rstrip() + "\n"


def swap_mb():
    import subprocess
    found = re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout)
    return round(float(found.group(1))) if found else None


def read_csv(path):
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def ask(prompt, model, think, options, keep_alive="30m"):
    body = json.dumps({"model": model, "prompt": prompt, "format": SCHEMA, "stream": False, "think": think,
                       "keep_alive": keep_alive, "options": options}).encode()
    for attempt in range(3):   # Ollama restarts itself after an update; a refused connection is retried, the answer is not affected
        try:
            with urllib.request.urlopen(urllib.request.Request(URL, body, {"Content-Type": "application/json"}), timeout=900) as r:
                return json.load(r)
        except urllib.error.URLError as problem:
            if attempt == 2 or isinstance(getattr(problem, "reason", None), TimeoutError):
                raise
            time.sleep(60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, help="only the first N papers, picked across the user's answers")
    parser.add_argument("--only", help="CSV with a 'file' column: screen only those papers (the comparison sample)")
    parser.add_argument("--tag", default="", help="added to the output file name")
    parser.add_argument("--reload", action="store_true", help="unload the model after every paper (keeps memory flat; about 11 s slower per paper)")
    parser.add_argument("--model", default="gpt-oss:20b")
    parser.add_argument("--think", default="medium", help="gpt-oss: low/medium/high; Gemma: true (it has no levels)")
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--num-predict", type=int, default=4000, help="output tokens, thinking included")
    args = parser.parse_args()
    think = {"true": True, "false": False}.get(args.think, args.think)
    options = {"temperature": 0, "seed": 1, "num_ctx": args.num_ctx, "num_predict": args.num_predict}
    slug = re.sub(r"\W+", "_", args.model.split(":")[0])
    summary = {r["file"]: r for r in read_csv(f"{HERE}/texts_summary.csv")}
    audit = read_csv(f"{ROOT}/4_full_text_screening/get_full_texts/files_check.csv")
    papers = [r for r in audit if r["file"] and os.path.basename(r["file"]) in summary]
    if args.pilot:   # a spread: some of each of the user's answers, and the longest text
        picks = []
        for decision in ("yes", "no", "unsure", ""):
            picks += [r for r in papers if r["your_decision"] == decision][:2 if decision != "" else 1]
        picks.append(max(papers, key=lambda r: int(summary[os.path.basename(r["file"])]["characters"])))
        papers = picks[:args.pilot]
    # written outside the synced folder (Proton Drive can stall long writes); copied back by hand at the end
    os.makedirs(os.path.expanduser("~/glp1_local"), exist_ok=True)
    if args.only:
        wanted = {x["file"] for x in read_csv(args.only)}
        papers = [p for p in papers if os.path.basename(p["file"]) in wanted]
    out_path = os.path.expanduser(f"~/glp1_local/fulltext_answers_{slug}{args.tag}{'_pilot' if args.pilot else ''}.jsonl")
    done = {json.loads(l)["file"] for l in open(out_path)} if os.path.exists(out_path) else set()
    criteria = criteria_block()
    for number, r in enumerate(papers, 1):
        name = os.path.basename(r["file"])
        if name in done:
            continue
        text = open(f"{ROOT}/4_full_text_screening/private_do_not_publish/texts/{os.path.splitext(name)[0]}.txt", encoding="utf-8").read()
        cut = len(text) > MAX_CHARS
        note = f"(Only the first {MAX_CHARS:,} characters of a longer text are shown.)\n" if cut else ""
        prompt = HEAD + criteria + TAIL.format(title=r["title"], note=note, text=text[:MAX_CHARS])
        started = time.time()
        try:
            answer = ask(prompt, args.model, think, options, 0 if args.reload else "30m")
            result = json.loads(answer["response"])
            error = ""
        except Exception as problem:   # a failed call is recorded, not hidden
            answer, result, error = {}, {}, f"{type(problem).__name__}: {problem}"
        row = {"file": name, "doi": r["doi"], "title": r["title"], "year": r["year"], "your_decision": r["your_decision"],
               "text_characters": len(text), "text_cut": cut, "decision": result.get("decision", ""),
               "criteria": result.get("criteria", {}), "evidence": result.get("evidence", ""), "score": result.get("score", ""),
               "prompt_tokens": answer.get("prompt_eval_count"), "output_tokens": answer.get("eval_count"),
               "thinking_chars": len(answer.get("thinking") or ""), "done_reason": answer.get("done_reason", ""),
               "model": args.model, "num_predict": args.num_predict, "reload": args.reload, "swap_used_mb": swap_mb(), "seconds": round(time.time() - started, 1), "error": error}
        with open(out_path, "a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{number}/{len(papers)} {row['decision'] or 'ERROR'} (you: {row['your_decision'] or '-'}) {row['seconds']}s "
              f"{row['prompt_tokens']} in / {row['output_tokens']} out  {r['title'][:50]} {error[:80]}", flush=True)
    version = json.load(urllib.request.urlopen(f"{BASE}/api/version")).get("version", "")
    digest = next((m.get("digest", "") for m in json.load(urllib.request.urlopen(f"{BASE}/api/tags")).get("models", [])
                   if m.get("name") == args.model), "")
    json.dump({"model": args.model, "digest": digest, "ollama_version": version, "think": think, "options": options,
               "max_chars": MAX_CHARS, "criteria_from": "3_abstract_screening/glp1_on_social_media_prompt.txt",
               "ran": time.strftime("%Y-%m-%d")}, open(f"{HERE}/runs/fulltext_run_{slug}{args.tag}.json", "w"), indent=1)
    # free the memory: the next model (or the user) needs it
    urllib.request.urlopen(urllib.request.Request(URL, json.dumps({"model": args.model, "keep_alive": 0}).encode(),
                                                  {"Content-Type": "application/json"}))


if __name__ == "__main__":
    main()
