# Name in the author's project: RQ1 - Literature review/7_human_review/reddit/reading_table/make_reddit_table_tex.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""The table of the 26 Reddit studies for Section IV-A (LaTeX, full page width), grouped by the question they ask.
Reads the rows from reddit_studies.csv, in the same folder.
Writes the file given as the first argument (default: tab_reddit_studies.tex next to this script).
Run: python3 make_reddit_table_tex.py <out.tex>"""
import os, sys

H = os.path.dirname(os.path.abspath(__file__))
import csv
_rows = csv.DictReader(open(os.path.join(H, "reddit_studies.csv"), encoding="utf-8"))
ROWS = {r["card"]: (r["card"], r["first_author"], r["year"], r["subject"], r["unit"], r["time"], r["method"],
                     (r["check_kind"], r["check_detail"]), r["language"], r["replies"]) for r in _rows}

CITE = {"R01": "hoang2026dermatologic", "R02": "plenn2025semaglutide", "R03": "bartal2026alert", "R04": "attarolyaee2025cancer",
        "R05": "liu2026oral", "R06": "arillotta2024substance", "R08": "brown2026glp1dataset", "R09": "merhi2025fertility",
        "R10": "arillotta2023mental", "R11": "cox2026retatrutide", "R12": "fong2024ozempic", "R14": "delcarmen2026bariatric",
        "R15": "kouzy2024quallm", "R16": "kumar2025naltrexone", "R17": "sehgal2026retatrutide", "R18": "sehgal2026selfreported",
        "R19": "quddos2023alcohol", "R20": "bremmer2024pharmacovigilance", "R21": "abbas2026stigma", "R22": "pejic2026easy",
        "R23": "javaid2024trends", "R24": "carollo2025offlabel", "R25": "erhatic2025semaglutide", "R26": "somani2024llm",
        "R27": "bartal2025unreported", "R34": "duan2024crowdsourcing"}
# the five kinds of question, in the order of the text; within a group, by year
GROUPS = [("Side effects", ["R27", "R03", "R01", "R04", "R08", "R17", "R18", "R34"]),
          ("Alcohol and other substances", ["R19", "R20", "R06", "R16"]),
          ("What the communities discuss", ["R12", "R23", "R26", "R02", "R24", "R05", "R14"]),
          ("Stigma and identity", ["R21", "R22", "R11"]),
          ("Other subjects", ["R10", "R09", "R25", "R15"])]
assert sorted(sum((g[1] for g in GROUPS), [])) == sorted(ROWS) == sorted(CITE)
for _, ids in GROUPS: ids.sort(key=lambda i: (ROWS[i][2], ROWS[i][1]))

OLD = {}
if os.environ.get("MARK_OLD"):   # 30 Nov 2026: show the cells changed since that version: old struck in red, new in green (proposal marks)
    _o = open(os.environ["MARK_OLD"], encoding="utf-8").read(); _n = {}; exec(_o[_o.index("ROWS = ["):_o.index("assert len(ROWS)")], _n); OLD = {r[0]: r for r in _n["ROWS"]}
def cell(i, k, new, fmt):
    n = fmt(new)
    if i in OLD and fmt(OLD[i][k]) != n:
        return r"\struck{%s} \changed{%s}" % (fmt(OLD[i][k]), n)
    return n
def tex(s): return s.replace("%", r"\%").replace("&", r"\&").replace("≥", r"$\geq$").replace("–", "--")
AUTH = {"Pejić": r"Peji\'c", "Erhatič": r"Erhati\v{c}"}
out = [r"% Made by RQ1 - Literature review/7_human_review/reddit/reading_table/make_reddit_table_tex.py from the Gemma 4 31B reading cards (rows in rows_gemma31.py). Do not edit by hand.",
       r"\begin{table*}[t]", r"\centering", r"\caption{\changed{The 26 Reddit Studies, by the Question They Ask}}\label{tab:reddit-studies}",
       r"\scriptsize\renewcommand{\arraystretch}{1.0}\setlength{\tabcolsep}{2.5pt}",
       r"\begin{tabular}{@{}l p{2.3cm} p{2.1cm} p{1.9cm} p{3.7cm} p{4.5cm}@{}}", r"\toprule",
       r"Study & Subject & Unit & Time & Method & Check of the results \\", r"\midrule"]
for k, (name, ids) in enumerate(GROUPS):
    if k: out.append(r"\addlinespace[2pt]")
    out.append(r"\multicolumn{6}{@{}l}{\textit{%s}} \\" % name)
    for i in ids:
        c, a, y, s, u, t, m, v, l, rp = ROWS[i]
        check = v[0] + (": " + v[1] if v[1] else "")
        chk = lambda v: tex(v[0] + (": " + v[1] if v[1] else ""))
        mark = (r"$^\dagger$" if rp == "unclear" else "")
        out.append(f"{AUTH.get(a, a)} {y}{mark}~\\cite{{{CITE[i]}}} & {cell(i,3,s,tex)} & {cell(i,4,u,tex)} & {cell(i,5,t,tex)} & {cell(i,6,m,tex)} & {cell(i,7,v,chk)} \\\\")
out += [r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\parbox{\textwidth}{\scriptsize Unit: what each count or label is made on. Check of the results: how the authors checked their results; "
        r"measured means a figure of agreement or accuracy, such as the agreement between two people who labelled the same posts. $^\dagger$ The paper does not let us tell whether the study links a reply to what it answers. No other study clearly links them.}",
        r"\end{table*}"]
dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "tab_reddit_studies.tex")
open(dst, "w", encoding="utf-8").write("\n".join(out) + "\n"); print("->", dst)
