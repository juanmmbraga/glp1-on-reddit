# Name in the author's project: RQ1 - Literature review/exploration/glp1_embedding_clusters/cluster_fulltext.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
cluster_fulltext.py - the exploration of cluster.py, from the full papers instead of the abstracts,
and a comparison of the two (run cluster.py first: it saves the abstract embeddings).

Reading (see page_texts): every page is read from the PDF's text layer; a page whose layer has no word is
read by OCR (macOS Vision, on this Mac) and the result is kept in 4_full_text_screening/private_do_not_publish/ocr_text/,
so no page is left unread and no PDF needs a special case.

Cleaning (see clean_pages): lines the publisher repeats on many pages, glyph names in place of
digits and the JMIR preprint notice are removed.

Papers: the core papers with a PDF in 4_full_text_screening/private_do_not_publish/pdfs/ (named as the
download script names them). The text of each PDF is read (pypdf), the reference list is cut off
(from the last heading "References", "Bibliography" or "Referências" in the second half of the
text, since references would make papers alike by what they cite rather than by what they do), and
the text is split into pieces of 6,000 characters, each embedded by the same local model
(qwen3-embedding:0.6b, context 4,096 tokens, so no piece is cut). A paper's embedding is the
average of its pieces.

Then, on the same papers, from the full texts and from the abstracts:
  - the silhouette at every number of groups from 2 to 25, and the smallest group;
  - the groups at the number with the highest silhouette (full texts), described by their most
    distinctive words and their titles;
  - how far the two groupings agree (adjusted Rand index at the same number of groups: 1 identical,
    0 chance).

Writes, next to this script: fulltext_summary.md, fulltext_clusters.csv (no text), fulltext_map.html,
fulltext_embeddings.npy and fulltext_keys.json (cache). The PDF text is not saved.

Usage (from the review folder):
  ~/.venvs/glp1_clusters/bin/python exploration/glp1_embedding_clusters/cluster_fulltext.py
"""

import csv
import html
import json
import logging
import os
import re
import subprocess
import tempfile
import urllib.request
from collections import Counter

import numpy as np
from pypdf import PdfReader
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, silhouette_score

logging.getLogger("pypdf").setLevel(logging.ERROR)
HERE = os.path.dirname(os.path.abspath(__file__))
TOPIC = "glp1_on_social_media"
CORE = f"6_citation_analysis/{TOPIC}/core.csv"
PDFS = "4_full_text_screening/private_do_not_publish/pdfs"
KNOWN = f"8_checks/{TOPIC}.csv"
MODEL, OLLAMA, PIECE = os.environ.get("CLUSTER_MODEL", "qwen3-embedding:0.6b"),"http://localhost:11434/api/embed", 6000
MIN_TEXT = 1000   # characters; below this a PDF is an image or a cover page (the shortest abstract PDFs have about 2,300)
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
          "#bcbd22", "#17becf", "#393b79", "#ad494a", "#637939", "#7b4173", "#3182bd"]


SAVED_ORDER = os.path.expanduser("~/glp1_local/compare/own_groups.json")   # made by compare_embeddings.py; "papers" = the order of every saved vector


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if path == CORE and os.path.exists(SAVED_ORDER):
        # The vectors, groups and maps were made with the papers in one order. A rerun of the reading lists can swap papers with equal
        # scores in core.csv; the core's papers are then given in the saved order, so the caches stay valid. Papers not in the saved
        # order (the core without a full text) follow in the file's order. If a paper was added or removed, the file's order is kept
        # and the scripts' own checks say the caches are for other papers.
        saved = json.load(open(SAVED_ORDER))["papers"]
        have = {key(r) for r in rows}
        if set(saved) <= have and len(set(saved)) == len(saved):
            place = {k: i for i, k in enumerate(saved)}
            rows.sort(key=lambda r: place.get(key(r), len(saved)))   # a stable sort: the rest keep their order
    return rows


def key(row):
    return row["doi"] or row["title"]


def file_name(paper):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", paper["doi"] or paper["title"][:80]).strip("_") + ".pdf"


GLYPHS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
          "eight": "8", "nine": "9"}
# OCR of the pages whose text layer is empty (the tool is compiled from ocr_pdf.swift on first use)
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OCR_BIN = os.path.expanduser("~/glp1_local/ocr_pdf")
OCR_SRC = os.path.join(ROOT, "4_full_text_screening", "read_with_models", "ocr_pdf.swift")
OCR_DIR = os.path.join(ROOT, "4_full_text_screening", "private_do_not_publish", "ocr_text")
OCR_LANGS = "en-US,pt-BR,fr-FR,es-ES"   # the languages of the papers of this topic


def ocr_cache(path):
    """The pages OCR has read before: {page number: text}, from ocr_text/<pdf name>.txt ('=== page N ===' markers)."""
    cache_file = os.path.join(OCR_DIR, os.path.splitext(os.path.basename(path))[0] + ".txt")
    if not os.path.exists(cache_file):
        return cache_file, {}
    parts = re.split(r"=== page (\d+) ===", open(cache_file, encoding="utf-8", errors="ignore").read())
    return cache_file, {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def ocr_pages(path, numbers):
    """OCR the given pages (1-based) of a PDF: {page number: text}."""
    if not os.path.exists(OCR_BIN):
        os.makedirs(os.path.dirname(OCR_BIN), exist_ok=True)
        subprocess.run(["swiftc", "-O", OCR_SRC, "-o", OCR_BIN], check=True)
    found = {}
    for number in numbers:
        out = os.path.join(tempfile.mkdtemp(), "page.txt")
        subprocess.run([OCR_BIN, path, out, OCR_LANGS, str(number), str(number)], check=True, capture_output=True)
        found[number] = re.sub(r"=== page \d+ ===", "", open(out, encoding="utf-8").read()).strip()
    return found


def page_texts(path):
    """The text of every page: the text layer, or OCR where the layer has no word (empty, or junk such as a lone page number) (kept in ocr_text/, so a page is read once)."""
    pages = [(page.extract_text() or "").strip() for page in PdfReader(path).pages]
    empty = [i + 1 for i, text in enumerate(pages) if not re.search(r"[^\W\d_]{3,}", text)]   # no word of 3 letters: no usable layer
    if empty:
        cache_file, cache = ocr_cache(path)
        missing = [n for n in empty if n not in cache]
        if missing:
            cache.update(ocr_pages(path, missing))
            os.makedirs(OCR_DIR, exist_ok=True)
            with open(cache_file, "w", encoding="utf-8") as file:
                file.write("".join(f"=== page {n} ===\n{cache[n]}\n" for n in sorted(cache)))
        for n in empty:
            pages[n - 1] = cache[n]
    return pages


def clean_pages(pages):
    """Remove what the publisher repeats on the pages rather than what the authors wrote:
    - lines that recur on at least 3 pages and on at least 30% of them (running heads, footers, the
      JMIR Preprints watermark, licence lines), compared with digits removed so page numbers don't
      make them differ;
    - glyph names some PDFs give instead of digits ("/two.tnum" -> "2") and other font names;
    - JMIR's preprint notice."""
    norm = lambda line: re.sub(r"[\d\s]+", " ", line).strip().lower()
    count = Counter(n for page in pages for n in {norm(l) for l in page.splitlines()} if len(n) > 3)
    limit = max(3, 0.3 * len(pages))
    kept = ["\n".join(l for l in page.splitlines() if count[norm(l)] < limit) for page in pages]
    text = "\n".join(kept)
    text = re.sub(r"/(zero|one|two|three|four|five|six|seven|eight|nine)\.(?:tnum|lnum|onum|pnum)",
                  lambda m: GLYPHS[m.group(1)], text)
    text = re.sub(r"/[A-Za-z]+\.(?:tnum|lnum|onum|pnum|sc|alt\d*)", "", text)
    return re.sub(r"\[unpublished, non-peer-reviewed preprint\]|https?://preprints\.jmir\.org/\S+", " ", text)


def body_text(path):
    text = clean_pages(page_texts(path))
    # Cover pages (JMIR preprints carry the same disclaimer and licence page): start at the first
    # "Abstract" heading when it comes in the first 40% of the text.
    start = re.search(r"(?im)^\s*abstract\s*:?\s*$", text)
    if start and start.start() < 0.4 * len(text):
        text = text[start.start():]
    heads = [m.start() for m in re.finditer(r"(?im)^\s*(references|bibliography|refer[êe]ncias|literature cited)\s*$", text)]
    heads = [h for h in heads if h > len(text) / 2]
    return re.sub(r"\s+", " ", text[:heads[-1]] if heads else text).strip()


def embed(texts):
    """Four pieces per request; a piece longer than the context (unusual PDF text) is shortened by Ollama."""
    vectors = []
    for start in range(0, len(texts), 4):
        body = json.dumps({"model": MODEL, "input": texts[start:start + 4], "truncate": True,
                           "options": {"num_ctx": 4096}}).encode()
        request = urllib.request.Request(OLLAMA, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as response:
            vectors += json.load(response)["embeddings"]
    return np.array(vectors, dtype=float)


def unit(X):
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def cut(X, k):
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    order = [c for c, _ in Counter(labels).most_common()]
    return np.array([order.index(c) + 1 for c in labels])


def main():
    csv.field_size_limit(10**9)
    papers = {key(p): p for p in read_csv(f"2_clean_and_filter/{TOPIC}_papers.csv")}
    core = [dict(r, abstract=papers[key(r)]["abstract"]) for r in read_csv(CORE)]
    with_pdf = [p for p in core if os.path.exists(os.path.join(PDFS, file_name(p)))]
    known = {(r["source_doi"] or r["doi"]).lower() for r in read_csv(KNOWN) if r["in_method_as"].startswith("core")}

    cache, ids = os.path.join(HERE, "fulltext_embeddings.npy"), os.path.join(HERE, "fulltext_keys.json")
    texts = {}
    if os.path.exists(cache) and json.load(open(ids)) == [key(p) for p in with_pdf]:
        F = np.load(cache)
    else:
        vectors, no_text = [], []
        for n, p in enumerate(with_pdf, 1):
            text = body_text(os.path.join(PDFS, file_name(p)))
            if len(text) < MIN_TEXT:            # an image without text: use the title and abstract instead
                text = f"{p['title']}. {p['abstract']}"
                no_text.append(p["title"])
            texts[key(p)] = text
            pieces = [text[i:i + PIECE] for i in range(0, len(text), PIECE)] or [p["title"]]
            vectors.append(unit(embed(pieces)).mean(axis=0))
            print(f"  {n} of {len(with_pdf)}: {len(text):,} characters, {len(pieces)} pieces", flush=True)
        F = np.array(vectors)
        np.save(cache, F)
        json.dump([key(p) for p in with_pdf], open(ids, "w"))
        print(f"  PDFs without usable text (title and abstract used): {no_text}")
    F = unit(F)

    abstract_keys = json.load(open(os.path.join(HERE, "embeddings_keys.json")))
    A_all = unit(np.load(os.path.join(HERE, "embeddings.npy")))
    A = A_all[[abstract_keys.index(key(p)) for p in with_pdf]]

    lines = ["# GLP-1 on social media: groups from the full papers, compared with the abstracts (exploration)", "",
             f"{len(with_pdf)} core papers with a PDF (of {len(core)}). Full text without the reference list, "
             f"in pieces of {PIECE:,} characters, each embedded by {MODEL}; a paper is the average of its pieces. "
             "Abstracts: the embeddings of cluster.py, on the same papers.", "",
             "| Groups | Silhouette, full text | Smallest group | Silhouette, abstracts | Smallest group | Agreement (ARI) |",
             "|---|---|---|---|---|---|"]
    scores = {}
    for k in range(2, 26):
        lf, la = cut(F, k), cut(A, k)
        scores[k] = silhouette_score(F, lf, metric="cosine")
        lines.append(f"| {k} | {scores[k]:.3f} | {min(Counter(lf).values())} | "
                     f"{silhouette_score(A, la, metric='cosine'):.3f} | {min(Counter(la).values())} | "
                     f"{adjusted_rand_score(lf, la):.2f} |")
    k = max(scores, key=scores.get)
    labels = cut(F, k)
    groups = sorted(set(labels))
    centres = {g: F[labels == g].mean(axis=0) for g in groups}
    centres = {g: c / np.linalg.norm(c) for g, c in centres.items()}

    # Distinctive words: from the full texts when they were read in this run, else from title + abstract.
    docs = [texts.get(key(p)) or f"{p['title']}. {p['abstract']}" for p in with_pdf]
    source = "full texts" if texts else "titles and abstracts (the full texts were cached as embeddings only)"
    group_text = [" ".join(d for d, c in zip(docs, labels) if c == g) for g in groups]
    tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_df=0.5,
                            token_pattern=r"(?u)\b[a-zA-Zà-ú][a-zA-Zà-ú-]{2,}\b")
    weights = tfidf.fit_transform(group_text).toarray()
    vocabulary = np.array(tfidf.get_feature_names_out())

    lines += ["", f"**Chosen from the full texts: {k} groups (silhouette {scores[k]:.3f}).** Distinctive words from the {source}.", ""]
    for i, g in enumerate(groups):
        members = sorted((j for j in range(len(with_pdf)) if labels[j] == g), key=lambda j: -(F[j] @ centres[g]))
        lines += [f"## Group {g}: {len(members)} papers", "",
                  f"- Words: {', '.join(vocabulary[np.argsort(-weights[i])[:12]])}",
                  f"- Known studies: {sum(with_pdf[j]['doi'].lower() in known for j in members if with_pdf[j]['doi'])}"]
        lines += [f"  - {with_pdf[j]['title']} ({with_pdf[j]['year']})" for j in members]
        lines.append("")
    with open(os.path.join(HERE, "fulltext_summary.md"), "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")

    abstract_groups = cut(A, k)
    with open(os.path.join(HERE, "fulltext_clusters.csv"), "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["fulltext_group", f"abstract_group_at_{k}", "known_study", "title", "year", "doi"])
        for j in sorted(range(len(with_pdf)), key=lambda j: labels[j]):
            p = with_pdf[j]
            writer.writerow([labels[j], abstract_groups[j], "yes" if p["doi"] and p["doi"].lower() in known else "",
                             p["title"], p["year"], p["doi"]])

    xy = PCA(2, random_state=0).fit_transform(F)
    xy = (xy - xy.min(axis=0)) / (xy.max(axis=0) - xy.min(axis=0)) * 640 + 30
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{COLORS[(c - 1) % 15]}"><title>Group {c}: '
                   f'{html.escape(p["title"])} ({p["year"]})</title></circle>' for (x, y), p, c in zip(xy, with_pdf, labels))
    with open(os.path.join(HERE, "fulltext_map.html"), "w", encoding="utf-8") as file:
        file.write("<!doctype html><meta charset='utf-8'><title>GLP-1 full-text map</title><body style='font-family:sans-serif'>"
                   "<p>Each point is a paper, from its full text; closer points, closer meaning. Hover for the title.</p>"
                   f"<svg width='700' height='700' style='border:1px solid #ccc'>{dots}</svg></body>")
    print("\n".join(lines[:32]))


if __name__ == "__main__":
    main()
