# Name in the author's project: RQ1 - Literature review/5_characterization/extraction/extract.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
extract.py - an exploration: a local model reads each GLP-1 core paper (full text, cleaned as in
cluster_fulltext.py) and fills a fixed table, so papers can be sorted and grouped by what they did
(a paper can have several platforms, drugs or methods). Drafts for the reading notes, not decisions.

Model: gemma4:12b through Ollama on this computer (nothing leaves it), temperature 0, seed 1,
answers forced into a JSON form. A text longer than 40,000 characters (about 10,000 tokens; context 16,384) keeps its first 28,000
characters (abstract, introduction, methods, results) and its last 12,000 (discussion, conclusion).
Lists use fixed names for platforms and themes where they fit, so papers can be grouped; repeated
items are removed.

Usage (from the review folder):
  ~/.venvs/glp1_clusters/bin/python 5_characterization/extraction/extract.py --pilot 5   # first 5 of a fixed order
  ~/.venvs/glp1_clusters/bin/python 5_characterization/extraction/extract.py             # every paper with a PDF
Writes 5_characterization/extraction/extraction.csv (one line per paper; answers already given are kept).
"""
import csv, hashlib, importlib.util, json, os, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ft", os.path.join(HERE, "..", "..", "exploration", "glp1_embedding_clusters", "cluster_fulltext.py"))
ft = importlib.util.module_from_spec(spec); spec.loader.exec_module(ft)
MODEL, MAX_CHARS = "gemma4:12b", 40000
# Proton Drive can stall or cancel reads and writes during a long run (it did, at paper 52): the
# PDFs are read from a local copy and the table is written locally, then copied into the project.
LOCAL = os.path.expanduser("~/glp1_local")
PDFS = os.path.join(LOCAL, "pdfs") if os.path.isdir(os.path.join(LOCAL, "pdfs")) else ft.PDFS
OUT, FINAL = os.path.join(LOCAL, "extraction.csv"), os.path.join(HERE, "extraction.csv")
PLATFORMS = ["Reddit", "TikTok", "YouTube", "Instagram", "Facebook", "X/Twitter", "Telegram", "Weibo", "Bilibili",
             "Douyin", "Kwai", "Online forums", "Google Trends", "Other search data", "FAERS or other adverse-event reports",
             "Prescription or sales data", "Survey or interviews", "Literature"]
THEMES = ["side effects and safety", "information quality and misinformation", "off-label or cosmetic use",
          "cost, access and shortages", "body image, stigma and weight norms", "advertising, marketing and influencers",
          "mental health and eating disorders", "alcohol and substance use", "sexual and reproductive health",
          "public interest and search trends", "patient experiences and adherence", "compounded, counterfeit or grey-market drugs",
          "methods for analysing online data (AI, NLP)"]
FIELDS = {
    "study_type": "one of: original study, review, letter or commentary, conference abstract, thesis, other",
    "platforms": f"every data source analysed, using these names where they fit: {', '.join(PLATFORMS)}; any other by its usual English name",
    "drugs": "every drug the paper names, by its generic English name (semaglutide, not Ozempic or semaglutida); only if it names none, 'GLP-1 receptor agonists (class)'",
    "data_unit": "what was analysed: posts, comments, videos, search volumes, reports, articles...",
    "sample_size": "number of items analysed with its unit, as written (e.g. '250 posts'), or 'not stated'",
    "time_period": "period the data cover, as written, or 'not stated'",
    "region_or_language": "country, region or language of the content analysed, or 'not stated'",
    "methods": "every analysis method, each listed once (e.g. manual content analysis, thematic analysis, topic modelling, sentiment analysis, LLM classification, DISCERN, time-series statistics)",
    "themes": f"the one to three themes that are the focus of the research question and findings (not themes only mentioned), from this list: {'; '.join(THEMES)}; 'methods for analysing online data' only when the paper builds or tests an AI or NLP method; add another short theme only if none fits",
    "research_question": "one sentence",
    "main_findings": "two sentences at most, with the key numbers",
    "limitations": "one sentence: the main limitation the authors state, or 'not stated'",
}
PROMPT = ("You are extracting data from a research paper for a literature review. Use only the text below, which may be "
          "in any language; answer in English. The text may be shortened in the middle, marked [...]. If something is "
          "not in the text, write 'not stated' (or [] for a list). Do not repeat items in a list.\n\nFill these fields:\n"
          + "\n".join(f"- {k}: {v}" for k, v in FIELDS.items()) + "\n\nPaper title: {title}\n\nPaper text:\n{text}")
LISTS = ("platforms", "drugs", "methods", "themes")
SCHEMA = {"type": "object", "required": list(FIELDS), "properties": {
    k: ({"type": "array", "items": {"type": "string"}} if k in LISTS else {"type": "string"})
    for k in FIELDS}}


def ask(prompt):
    body = json.dumps({"model": MODEL, "prompt": prompt, "stream": False, "format": SCHEMA, "think": False,
                       "options": {"temperature": 0, "seed": 1, "num_ctx": 16384, "num_predict": 1000}}).encode()
    request = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
    for attempt in range(5):        # Ollama can restart (an update, for example): wait and ask again
        try:
            with urllib.request.urlopen(request, timeout=900) as response:
                r = json.load(response)
            return json.loads(r["response"]), r
        except (OSError, ValueError) as error:
            print(f"    request failed ({error}); retrying in 60 s", flush=True)
            time.sleep(60)
    raise SystemExit("Ollama did not answer after 5 tries")


def main():
    csv.field_size_limit(10**9)
    papers = {ft.key(p): p for p in ft.read_csv(f"2_clean_and_filter/{ft.TOPIC}_papers.csv")}
    core = [dict(r, abstract=papers[ft.key(r)]["abstract"]) for r in ft.read_csv(ft.CORE)]
    todo = sorted((p for p in core if os.path.exists(os.path.join(PDFS, ft.file_name(p)))),
                  key=lambda p: hashlib.sha1(ft.key(p).encode()).hexdigest())     # fixed order, mixes the groups
    if "--pilot" in sys.argv:
        todo = todo[:int(sys.argv[sys.argv.index("--pilot") + 1])]
    done = {r["key"]: r for r in ft.read_csv(OUT)} if os.path.exists(OUT) else {}
    cols = ["key", "title", "year", "doi", "text_characters", "seconds", "prompt_tokens"] + list(FIELDS)
    cols += [c for c in next(iter(done.values()), {}) if c not in cols]   # keep later columns (themes_first_pass)
    for n, p in enumerate(todo, 1):
        if ft.key(p) in done:
            continue
        text = ft.body_text(os.path.join(PDFS, ft.file_name(p)))
        if len(text) < ft.MIN_TEXT:
            text = p["abstract"]
        start = time.time()
        if len(text) > MAX_CHARS:
            text_in = text[:28000] + " [...] " + text[-12000:]
        else:
            text_in = text
        answer, raw = ask(PROMPT.replace("{title}", p["title"]).replace("{text}", text_in))
        row = {"key": ft.key(p), "title": p["title"], "year": p["year"], "doi": p["doi"], "text_characters": len(text),
               "seconds": round(time.time() - start, 1), "prompt_tokens": raw.get("prompt_eval_count", "")}
        row.update({k: "; ".join(dict.fromkeys(i.strip() for i in v if i.strip())) if isinstance(v, list) else v
                    for k, v in answer.items()})
        done[row["key"]] = row
        with open(OUT, "w", encoding="utf-8-sig", newline="") as file:
            w = csv.DictWriter(file, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(done.values())
        print(f"{n} of {len(todo)}: {row['seconds']} s, {row['prompt_tokens']} tokens, {len(text):,} characters | {p['title'][:60]}", flush=True)


if __name__ == "__main__":
    main()
    import shutil
    shutil.copyfile(OUT, FINAL)
    print(f"Table copied to {FINAL}")
