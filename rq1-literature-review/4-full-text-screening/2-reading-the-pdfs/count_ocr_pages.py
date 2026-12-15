# Name in the author's project: RQ1 - Literature review/4_full_text_screening/read_with_models/ocr_page_counts.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""ocr_page_counts.py - how many pages of the full texts read in step 4 needed OCR?

For each paper read on the full text (glp1_on_social_media_full_text_results.csv, full_text_read=yes) whose text
comes from a PDF, counts the PDF's pages and the pages with no usable text layer: no word of 3 letters, the same
test as page_texts() in exploration/glp1_embedding_clusters/cluster_fulltext.py, which sends those pages to
Apple Vision OCR. It reads the text layers only; it runs no OCR and no model.

Run from the review folder (pypdf is in the glp1_clusters environment):
  ~/.venvs/glp1_clusters/bin/python 4_full_text_screening/read_with_models/ocr_page_counts.py
Writes 4_full_text_screening/read_with_models/ocr_page_counts.csv (counts only). Written 15 Nov 2026 for the
final report's Appendix A-F.
"""
import csv, os, re, unicodedata, logging
from pypdf import PdfReader
logging.getLogger("pypdf").setLevel(logging.ERROR)
STEP4 = "4_full_text_screening"
def norm(s): return re.sub(r"\W+", " ", unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()).strip()
res = [r for r in csv.DictReader(open(f"{STEP4}/glp1_on_social_media_full_text_results.csv", encoding="utf-8-sig")) if r["full_text_read"] == "yes"]
files = list(csv.DictReader(open(f"{STEP4}/get_full_texts/files_check.csv", encoding="utf-8-sig")))
by_doi = {f["doi"].lower(): f for f in files if f["doi"] and f["file"]}
by_title = {norm(f["title"])[:40]: f for f in files if f["file"]}
rows, web, missing = [], 0, []
for r in res:
    f = (by_doi.get(r["doi"].lower()) if r["doi"] else None) or by_title.get(norm(r["title"])[:40])
    if not f: missing.append(r["title"][:50]); continue
    if not f["file"].lower().endswith(".pdf"): web += 1; continue
    path = os.path.join(f["where"], os.path.basename(f["file"]))
    if not os.path.exists(path):   # older folder names in files_check.csv: the PDFs are now in one store
        path = os.path.join(STEP4, "private_do_not_publish", "pdfs", os.path.basename(f["file"]))
    if not os.path.exists(path): missing.append(path); continue
    pages = [(p.extract_text() or "").strip() for p in PdfReader(path).pages]
    ocr = sum(1 for t in pages if not re.search(r"[^\W\d_]{3,}", t))
    rows.append({"file": os.path.basename(path), "pages": len(pages), "ocr_pages": ocr})
with open(f"{STEP4}/read_with_models/ocr_page_counts.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["file", "pages", "ocr_pages"]); w.writeheader(); w.writerows(rows)
tot = sum(x["pages"] for x in rows); o = sum(x["ocr_pages"] for x in rows); n = sum(1 for x in rows if x["ocr_pages"])
print(f"papers read: {len(res)}; from a PDF: {len(rows)}; web text: {web}; not found: {missing}")
print(f"pages: {tot}; needing OCR: {o} ({100*o/tot:.1f}%), in {n} PDFs; whole PDFs by OCR: {sum(1 for x in rows if x['ocr_pages'] == x['pages'])}")
for x in sorted(rows, key=lambda x: -x["ocr_pages"])[:12]:
    if x["ocr_pages"]: print(f"  {x['ocr_pages']:>4} of {x['pages']:>4}  {x['file'][:60]}")
