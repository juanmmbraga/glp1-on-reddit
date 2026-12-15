# Name in the author's project: RQ1 - Literature review/4_full_text_screening/read_with_models/extract_texts.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
extract_texts.py - step 5 of the full-text tie-break (see Plan.md): the text of every paper that has full
text, ready for the model. Uses the cleaning of exploration/glp1_embedding_clusters/cluster_fulltext.py
(publisher running heads removed, cover pages skipped, reference list cut off).

Sources, per files_check.csv: every PDF page from its text layer, or by OCR where the layer is empty (cluster_fulltext.page_texts,
kept in ocr_text/); the two .txt files in web_text/ (papers that exist only as web text).
Writes texts/<file name>.txt (kept outside the open release: full texts must never be shared) and
texts_summary.csv (characters, whether the text looks usable).

Usage (from the review folder):
  ~/.venvs/glp1_clusters/bin/python 4_full_text_screening/read_with_models/extract_texts.py
"""

import csv
import importlib.util
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
GET = os.path.join(ROOT, "4_full_text_screening", "get_full_texts")
PRIVATE = os.path.join(ROOT, "4_full_text_screening", "private_do_not_publish")
spec = importlib.util.spec_from_file_location("cluster_fulltext", os.path.join(ROOT, "exploration", "glp1_embedding_clusters", "cluster_fulltext.py"))
cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cf)

MIN_TEXT = 1000


def cut_references(text):
    heads = [m.start() for m in re.finditer(r"(?im)^\s*(references|bibliography|refer[êe]ncias|literature cited)\s*$", text)]
    heads = [h for h in heads if h > len(text) / 2]
    return text[:heads[-1]] if heads else text


def main():
    csv.field_size_limit(10**9)
    os.makedirs(f"{PRIVATE}/texts", exist_ok=True)
    rows = list(csv.DictReader(open(f"{GET}/files_check.csv", encoding="utf-8-sig")))
    out = []
    for r in rows:
        if not r["file"]:
            continue
        name, source = r["file"], r["text_source"]
        if name.endswith(".txt"):   # web_text files: files_check.csv gives "web_text/<name>" and the folder in "where"
            name = os.path.basename(name)
        path = os.path.join(ROOT, r["where"], name) if r["where"].startswith(("4_full_text_screening", "5_reading")) else os.path.join(HERE, r["where"], name)
        try:
            if name.endswith(".txt"):   # a paper that exists only as web text
                text = re.sub(r"\s+", " ", cut_references(open(path, encoding="utf-8", errors="ignore").read())).strip()
            else:
                text = cf.body_text(path)
        except Exception as error:
            text, r["flag"] = "", f"extraction failed: {type(error).__name__}"
        with open(f"{PRIVATE}/texts/{os.path.splitext(os.path.basename(name))[0]}.txt", "w", encoding="utf-8") as file:
            file.write(text)
        out.append({"file": os.path.basename(name), "doi": r["doi"], "title": r["title"], "your_decision": r["your_decision"],
                    "characters": len(text), "usable": len(text) >= MIN_TEXT, "text_source": "web text" if name.endswith(".txt") else "PDF pages (text layer, OCR where empty)"})
    with open(f"{HERE}/texts_summary.csv", "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    sizes = sorted(x["characters"] for x in out)
    print(len(out), "texts;", sum(1 for x in out if not x["usable"]), "under", MIN_TEXT, "characters;",
          "median", sizes[len(sizes) // 2], "p90", sizes[int(len(sizes) * 0.9)], "max", sizes[-1])


if __name__ == "__main__":
    main()
