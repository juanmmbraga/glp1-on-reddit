# Name in the author's project: ~/glp1_local/open_models_30nov/scripts/check_quotes_args.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""check_quotes.py (30 Nov 2026): checks that every quote in the reading cards appears in the paper's text.

For each card in cards/Rxx.md, every evidence line of the form
    - [Field] "quote" (p. N)
is looked up in text/Rxx.txt. Both are normalised first (whitespace, ligatures, curly quotes and dashes,
hyphenation at line ends, case). A quote with "…" between parts is checked part by part.
Result per quote: OK (found on the stated page or next to it), PAGE (found, on another page), MISSING (not found).
Also lists top-part fields that have no evidence line.

Run: python3 check_quotes.py            -> prints a summary and writes quote_check.csv
"""
import csv, os, re, sys, unicodedata

CARDS = sys.argv[1]; TEXTS = sys.argv[2]; OUTCSV = sys.argv[3]   # copy of check_quotes.py with paths as arguments (30 Nov 2026); the checking logic is unchanged; 1 Dec: U+2010/U+2011 hyphens normalised to '-'
FIELDS = ["Aim", "Data", "Unit of analysis", "Time", "Methods", "Validation", "Language",
          "Main findings", "Limitations they state"]   # "Replies as answers" is a judgement under a fixed definition
ALIAS = {"unit": "unit of analysis", "findings": "main findings", "limitations": "limitations they state",
         "replies": "replies as answers"}


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("­", "")
    for a, b in (("‘", "'"), ("’", "'"), ("“", '"'), ("”", '"'), ("–", "-"),
                 ("—", "-"), ("−", "-"), ("\u2010", "-"), ("\u2011", "-"), (" ", " ")):
        s = s.replace(a, b)
    s = re.sub(r"-\s*\n\s*", "-", s)          # hyphen at a line end
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def squash(s):
    """the same text without spaces or hyphens, for a second, looser search"""
    return re.sub(r"[\s\-]", "", s)


def pages_of(txt):
    """list of (page, normalised text)"""
    out = []
    for m in re.finditer(r"\[\[page (\d+)\]\]\n(.*?)(?=\n\[\[page \d+\]\]\n|\Z)", txt, re.S):
        out.append((int(m.group(1)), norm(m.group(2))))
    return out


def find(part, pages):
    q = norm(part)
    hits = [p for p, t in pages if q in t]
    if hits:
        return hits, "exact"
    qs = squash(q)
    hits = [p for p, t in pages if qs in squash(t)]
    if hits:
        return hits, "loose"
    # across a page break
    for i in range(len(pages) - 1):
        if qs in squash(pages[i][1] + pages[i + 1][1]):
            return [pages[i][0], pages[i + 1][0]], "loose"
    return [], ""


def main():
    rows, summary = [], []
    for fn in sorted(os.listdir(CARDS)):
        if not re.match(r"R\d\d\.md$", fn):
            continue
        pid = fn[:3]
        card = open(os.path.join(CARDS, fn), encoding="utf-8").read()
        pages = pages_of(open(os.path.join(TEXTS, pid + ".txt"), encoding="utf-8").read())
        top, _, ev = card.partition("## Evidence")
        seen = set()
        n = {"OK": 0, "PAGE": 0, "MISSING": 0}
        for line in ev.splitlines():
            m = re.match(r'\s*-\s*\[([^\]]+)\]\s*(.*)$', line)
            if not m:
                continue
            field, rest = m.group(1).strip(), m.group(2)
            for f_ in re.split(r"\s*/\s*", field):
                seen.add(ALIAS.get(f_.lower().rstrip("?"), f_.lower()))
            pm = re.search(r"\(pp?\.\s*([\d\s,\-–]+)\)\s*$", rest)
            stated = [int(x) for x in re.findall(r"\d+", pm.group(1))] if pm else []
            if stated and "-" in pm.group(1) or (pm and "–" in pm.group(1)):
                a, b = stated[0], stated[-1]; stated = list(range(a, b + 1))
            quotes = re.findall(r'"(.+?)"(?=\s*(?:…|\.\.\.|\(p|;|,|$))', rest) or re.findall(r'"(.+?)"', rest)
            for q in quotes:
                for part in [x for x in re.split(r"\s*(?:…|\.\.\.)\s*", q) if len(x.strip()) > 3]:
                    hits, how = find(part, pages)
                    if not hits:
                        res = "MISSING"
                    elif not stated or any(abs(h - s) <= 1 for h in hits for s in stated):
                        res = "OK"
                    else:
                        res = "PAGE"
                    n[res] += 1
                    rows.append({"card": pid, "field": field, "result": res, "match": how,
                                 "stated_page": ",".join(map(str, stated)), "found_on": ",".join(map(str, hits[:5])),
                                 "quote": part[:200]})
        missing_fields = [f for f in FIELDS if f.lower() not in seen and
                          not re.search(rf"\*\*{re.escape(f)}[^*]*\*\*[:\s]*not reported", top, re.I)]
        summary.append((pid, n["OK"], n["PAGE"], n["MISSING"], "; ".join(missing_fields)))
    with open(OUTCSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["card", "field", "result", "match", "stated_page", "found_on", "quote"])
        w.writeheader(); w.writerows(rows)
    print("card  OK  PAGE  MISSING  fields without evidence")
    for s in summary:
        print(f"{s[0]}  {s[1]:3d} {s[2]:4d} {s[3]:6d}   {s[4]}")
    tot = [sum(s[i] for s in summary) for i in (1, 2, 3)]
    print(f"total OK {tot[0]}, wrong page {tot[1]}, missing {tot[2]}, cards {len(summary)}")


if __name__ == "__main__":
    main()
