# Name in the author's project: ~/glp1_local/open_models_30nov/scripts/make_specs.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""Mac side, no model: writes inputs/l_spec.json (prompt, schema, lists of extract.py and themes.py, imported verbatim)
and inputs/card_prompt_head.txt (template + rules + two examples for Task S). Run with ~/.venvs/glp1_clusters/bin/python."""
import importlib.util, json, os, re, sys
ROOT = "<project>"
NS = "<project> - not shared/RQ1 reading cards"
EX = os.path.dirname(ROOT) + "/POC 2/RQ1 - Literature review/5_characterization/extraction"
OUT = os.path.expanduser("~/glp1_local/open_models_30nov/inputs")
os.chdir(ROOT + "/RQ1 - Literature review")
def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
ex = load("extract", EX + "/extract.py"); th = load("themes", EX + "/themes.py")
spec = {"PROMPT": ex.PROMPT, "SCHEMA": ex.SCHEMA, "FIELDS": list(ex.FIELDS), "LISTS": list(ex.LISTS), "MAX_CHARS": ex.MAX_CHARS,
        "THEMES": th.THEMES, "AI": th.AI.pattern, "AI_FLAGS": int(th.AI.flags), "THEMES_SCHEMA": th.SCHEMA,
        "THEMES_PROMPT_HEAD": ("For a literature review on GLP-1 drugs on social media, say for each theme whether it is a focus of this "
                  "paper's research question or findings (yes), or only mentioned or absent (no).\n\nThemes:\n"),
        "extract_py_sha1": __import__("hashlib").sha1(open(EX + "/extract.py", "rb").read()).hexdigest(),
        "themes_py_sha1": __import__("hashlib").sha1(open(EX + "/themes.py", "rb").read()).hexdigest()}
# the themes prompt of themes.py main(), checked against its source text
src = open(EX + "/themes.py").read()
assert 'For a literature review on GLP-1 drugs on social media, say for each theme whether it is a focus of this ' in src
assert 'f"\\n\\nTitle: {r[\'title\']}\\nAbstract: {abstract or \'(none)\'}\\n"' in src
assert 'f"Research question: {r[\'research_question\']}\\nMain findings: {r[\'main_findings\']}"' in src
json.dump(spec, open(OUT + "/l_spec.json", "w"), indent=1)
# ---- Task S prompt
readme = open(NS + "/README.md").read()
tmpl = re.search(r"## Card template.*?```\n(.*?)```", readme, re.S).group(1)
rules = readme.split("## Rules", 1)[1].strip()
tmpl = tmpl.replace("**Status:** Reddit set | undecided removal card N\n", "**Status:** Reddit set\n")
tmpl = re.sub(r"\*\*For the removal card:\*\*.*\n", "", tmpl)
def example(i):
    c = open(f"{NS}/cards/{i}.md").read()
    assert "Reddit set" in c.split("\n")[2] or "Reddit set" in c
    c = re.sub(r"\*\*For the removal card:\*\*.*\n", "", c)
    return c.strip()
head = f"""You are filling a reading card for one research paper, for an undergraduate thesis that reviews studies of GLP-1 drugs on Reddit. Use only the paper text given below. Do not use memory or other papers.

CARD TEMPLATE (keep the top part under about 250 words; write exactly these field labels in this order):

{tmpl.strip()}

RULES:
{rules}

Extra rules for this task:
- Start the answer with the line "# Rxx - short title (First author, year)" using the id and the title you are given, then the fields. Output only the card, no preamble and no code fences.
- Each evidence line has this exact form: - [Field] "exact quote" (p. N)   (several quotes on one line are allowed, separated by the character "…" as in the examples). The page number is the PDF page of the nearest [[page N]] marker above the quote in the text.
- If the text shows that pages were omitted ([[... pages ... omitted ...]]), say nothing about the omitted pages.
- Quote only text that is in the paper; copy it character for character, including its hyphenation and spelling. Never put "..." inside a quote.
- Status is "Reddit set".

TWO EXAMPLES OF FINISHED CARDS (other papers; they show the form, the level of detail and the evidence lines; do not copy their content):

=== EXAMPLE 1 ===
{example("R13")}

=== EXAMPLE 2 ===
{example("R07")}

=== END OF EXAMPLES ===
"""
open(OUT + "/card_prompt_head.txt", "w").write(head)
print("spec ok; head characters", len(head))
