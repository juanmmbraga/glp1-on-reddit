# Name in the author's project: RQ1 - Literature review/5_characterization/extraction/themes.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
themes.py - a second pass for the themes of the extraction table.

Why: in the full run (extract.py), the model chose themes from one long list and favoured its first
items: it never chose "alcohol and substance use" or "sexual and reproductive health", even for
papers titled on them, gave "methods for analysing online data" to 53 papers, and more than three
themes to 24. Here the model answers yes or no for every theme separately (all answers required),
so no theme depends on its place in a list.

Input per paper (short, so about 10-20 s each): title, abstract, and the research question and main
findings the full run extracted from the full text. A theme is "yes" when it is a focus of the
research question or the findings, not a mention.

"methods for analysing online data (AI, NLP)" is not asked: it comes from the extracted methods by a
rule (the paper uses machine learning, NLP, topic modelling, named-entity recognition, sentiment
analysis by software, or a language model).

Model: gemma4:12b, local, temperature 0, seed 1. Reads and writes in ~/glp1_local (Proton Drive can
stall long runs), then copies themes.csv here and replaces the themes column of extraction.csv
(the first version is kept as themes_first_pass).

Usage (from the review folder):  ~/.venvs/glp1_clusters/bin/python 5_characterization/extraction/themes.py
"""
import csv, json, os, re, shutil, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = os.path.expanduser("~/glp1_local")
TABLE, OUT = os.path.join(LOCAL, "extraction.csv"), os.path.join(LOCAL, "themes.csv")
THEMES = {
    "side effects and safety": "adverse effects, safety signals or risks of the drugs",
    "information quality and misinformation": "accuracy, reliability or quality of the information, or misinformation",
    "off-label or cosmetic use": "use outside the approved indication, for weight loss without obesity or for looks",
    "cost, access and shortages": "price, insurance, access, supply or shortages",
    "body image, stigma and weight norms": "body image, weight stigma, diet culture or weight norms",
    "advertising, marketing and influencers": "ads, marketing, promotion, sponsored content or influencers",
    "mental health and eating disorders": "depression, anxiety, suicidality, eating disorders or other mental health",
    "alcohol and substance use": "alcohol, smoking, drugs of abuse, addiction or cravings for them",
    "sexual and reproductive health": "fertility, pregnancy, contraception, PCOS, sexual function or libido",
    "public interest and search trends": "how much the public searches for or talks about the drugs over time",
    "patient experiences and adherence": "what users report living with the drugs: experiences, dosing, stopping, adherence",
    "compounded, counterfeit or grey-market drugs": "compounded, counterfeit, illicit or unregulated sources of the drugs",
    "aesthetic and dermatologic effects": "effects on the face, skin or hair (for example 'Ozempic face'), and cosmetic procedures",
}
AI = re.compile(r"machine learning|deep learning|\bnlp\b|natural language|topic model|bertopic|\blda\b|latent dirichlet|"
                r"named entity|\bner\b|transformer|\bbert\b|\bllm|language model|gpt|classifier|neural|sentiment analysis|"
                r"vader|textblob|clustering|word embedding|ai-powered|artificial intelligence", re.I)
SCHEMA = {"type": "object", "required": list(THEMES),
          "properties": {k: {"type": "string", "enum": ["yes", "no"]} for k in THEMES}}


def ask(prompt):
    body = json.dumps({"model": "gemma4:12b", "prompt": prompt, "stream": False, "format": SCHEMA, "think": False,
                       "options": {"temperature": 0, "seed": 1, "num_ctx": 8192, "num_predict": 400}}).encode()
    request = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                return json.loads(json.load(response)["response"])
        except (OSError, ValueError) as error:
            print(f"    request failed ({error}); retrying in 60 s", flush=True)
            time.sleep(60)
    raise SystemExit("Ollama did not answer after 5 tries")


def main():
    csv.field_size_limit(10**9)
    papers = {}
    for r in csv.DictReader(open("2_clean_and_filter/glp1_on_social_media_papers.csv", encoding="utf-8-sig")):
        papers.setdefault(r["doi"] or r["title"], r)
    rows = list(csv.DictReader(open(TABLE, encoding="utf-8-sig")))
    done = {r["key"]: r for r in csv.DictReader(open(OUT, encoding="utf-8-sig"))} if os.path.exists(OUT) else {}
    for n, r in enumerate(rows, 1):
        if r["key"] in done:
            continue
        abstract = papers.get(r["key"], {}).get("abstract", "")[:3000]
        prompt = ("For a literature review on GLP-1 drugs on social media, say for each theme whether it is a focus of this "
                  "paper's research question or findings (yes), or only mentioned or absent (no).\n\nThemes:\n"
                  + "\n".join(f"- {k}: {v}" for k, v in THEMES.items())
                  + f"\n\nTitle: {r['title']}\nAbstract: {abstract or '(none)'}\n"
                  f"Research question: {r['research_question']}\nMain findings: {r['main_findings']}")
        start = time.time()
        answer = ask(prompt)
        themes = [k for k in THEMES if answer.get(k) == "yes"]
        if AI.search(r["methods"]):
            themes.append("methods for analysing online data (AI, NLP)")
        done[r["key"]] = {"key": r["key"], "title": r["title"], "themes": "; ".join(themes)}
        with open(OUT, "w", encoding="utf-8-sig", newline="") as file:
            w = csv.DictWriter(file, fieldnames=["key", "title", "themes"]); w.writeheader(); w.writerows(done.values())
        print(f"{n} of {len(rows)}: {time.time() - start:.0f} s | {len(themes)} themes | {r['title'][:50]}", flush=True)
    for r in rows:
        r["themes_first_pass"] = r.get("themes_first_pass") or r["themes"]
        r["themes"] = done[r["key"]]["themes"]
    cols = list(rows[0])
    with open(TABLE, "w", encoding="utf-8-sig", newline="") as file:
        w = csv.DictWriter(file, fieldnames=cols); w.writeheader(); w.writerows(rows)
    shutil.copyfile(TABLE, os.path.join(HERE, "extraction.csv"))
    shutil.copyfile(OUT, os.path.join(HERE, "themes.csv"))
    print("Themes replaced and copied")


if __name__ == "__main__":
    main()
