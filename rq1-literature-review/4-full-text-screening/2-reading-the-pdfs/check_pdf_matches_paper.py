# Name in the author's project: RQ1 - Literature review/4_full_text_screening/read_with_models/validate_texts.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
validate_texts.py - one rule for every PDF of the GLP-1 topic, no exceptions: the text we read is the whole paper.

Every page is read (cluster_fulltext.page_texts: the text layer, or OCR where the layer has no word of 3 letters or more). A PDF fails when
  1. a page cannot be read (the layer has no word and OCR fails);
  2. most of the characters of a page are encoding junk (replacement characters, private-use characters,
     "(cid:123)" codes, font glyph names);
  3. cleaning the page furniture (running heads, cover notices) removes more than half of the text;
  4. the PDF has fewer pages than the paper's own page range (OpenAlex first/last page), when OpenAlex gives one.
Writes pdf_checks.csv (file, pages, pages read by OCR, failing checks) and prints the failures.
Usage (from the review folder): OPENALEX_API_KEY=... CONTACT_EMAIL=... ~/.venvs/glp1_clusters/bin/python 4_full_text_screening/read_with_models/validate_texts.py
"""
import csv, importlib.util, json, logging, os, re, urllib.parse, urllib.request
logging.disable(logging.CRITICAL)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
spec = importlib.util.spec_from_file_location("cf", os.path.join(ROOT, "exploration", "glp1_embedding_clusters", "cluster_fulltext.py"))
cf = importlib.util.module_from_spec(spec); spec.loader.exec_module(cf)
DIRS = [os.path.join(ROOT, "4_full_text_screening", "private_do_not_publish", "pdfs")]   # the one store of the GLP-1 PDFs
CACHE = os.path.expanduser("~/glp1_local/openalex_pages.json")
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
JUNK = re.compile(r"\(cid:\d+\)|/uni[0-9A-Fa-f]{4}|/g\d+|/[A-Za-z]+\.(?:sc|tnum|lnum|alt)|[�-]")


def junk_page(text):
    letters = len(re.sub(r"\s", "", text))
    return bool(letters) and sum(len(m.group(0)) for m in JUNK.finditer(text)) / letters > 0.5


def page_range(doi):
    if not doi:
        return None
    if doi not in cache:
        url = ("https://api.openalex.org/works/doi:" + urllib.parse.quote(doi) + "?select=biblio&mailto=" + os.environ.get("CONTACT_EMAIL", "")
               + "&api_key=" + os.environ.get("OPENALEX_API_KEY", ""))
        try:
            cache[doi] = json.load(urllib.request.urlopen(url, timeout=30)).get("biblio") or {}
        except Exception:
            cache[doi] = {}
    b = cache[doi]
    try:
        first, last = int(b.get("first_page")), int(b.get("last_page"))
        return last - first + 1 if last >= first else None
    except (TypeError, ValueError):
        return None


audit = {r["file"]: r for r in csv.DictReader(open(os.path.join(ROOT, "4_full_text_screening", "get_full_texts", "files_check.csv"), encoding="utf-8-sig")) if r["file"]}
rows, seen = [], set()
for d in DIRS:
    for name in sorted(os.listdir(d)):
        if not name.lower().endswith(".pdf") or name in seen:
            continue
        seen.add(name); path = os.path.join(d, name); fails = []
        try:
            pages = cf.page_texts(path)
        except Exception as e:
            rows.append({"file": name, "pages": "", "ocr_pages": "", "fails": "1 a page cannot be read: " + type(e).__name__}); continue
        ocr = len(cf.ocr_cache(path)[1]) if os.path.exists(cf.ocr_cache(path)[0]) else 0
        junk = [i + 1 for i, t in enumerate(pages) if junk_page(t)]
        if junk:
            fails.append(f"2 junk pages {len(junk)}/{len(pages)}")
        raw = sum(len(t) for t in pages); kept = len(cf.clean_pages(pages))
        if raw and kept <= raw / 2:
            fails.append(f"3 cleaning kept {kept / raw:.0%}")
        doi = (audit.get(name) or {}).get("doi") or ("" if not name.startswith("10.") else name[:-4].replace("_", "/", 1))
        expected = page_range(doi)
        if expected and len(pages) < expected:
            fails.append(f"4 PDF has {len(pages)} pages, paper has {expected}")
        rows.append({"file": name, "pages": len(pages), "ocr_pages": ocr, "fails": "; ".join(fails)})
        print(len(rows), name[:50], "|", "; ".join(fails) or "ok", flush=True)
json.dump(cache, open(CACHE, "w"))
with open(os.path.join(HERE, "pdf_checks.csv"), "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["file", "pages", "ocr_pages", "fails"]); w.writeheader(); w.writerows(rows)
print("done", len(rows), "PDFs;", sum(1 for r in rows if r["fails"]), "fail")
