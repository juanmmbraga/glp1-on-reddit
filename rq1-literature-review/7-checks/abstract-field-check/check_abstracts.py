# Name in the author's project: RQ1 - Literature review/exploration/abstract_check/check_abstracts.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
check_abstracts.py - exploration (not a step of the method), a check on step 1: how many texts in the abstract field are not abstracts?

The rules in 1_search.py remove the clearest cases (placeholders, the title repeated). They
cannot see a short fragment that looks like text (a keyword, an affiliation, a journal line, a
page's menu). This script estimates how many remain, on a random sample, with a small open model
on your own computer (Ollama). It does not change any file of the search: it measures.

  Sample   Every distinct paper with an abstract in 1_search/*.csv, in the order of a fingerprint
           of its DOI (or title and year). The first n are the sample, so it never changes and
           can be extended by running again with a larger --n. The default n, 1,067, is the size
           that estimates a proportion within 3 percentage points with 95% confidence, whatever
           the true proportion (n = 1.96^2 * 0.5 * 0.5 / 0.03^2); the interval shown while it runs
           is narrower when the proportion is small. Stop at any time: answers are saved.
  Model    gemma4:12b, the model already used for the screening; temperature 0, thinking off,
           the same context length (16,384 tokens) as the screening, whole abstract, no cut.
  Control  --control tests the model on texts whose answer is known: the texts the rules removed
           (should be called not abstracts) and abstracts from the curated databases (Europe PMC,
           Scopus, Springer; should be called abstracts). Run it first: it says how far to trust
           the sample.

Usage:
  python exploration/abstract_check/check_abstracts.py --control        # about 100 texts: is the model good enough?
  python exploration/abstract_check/check_abstracts.py                  # the sample (resumes where it stopped)
  python exploration/abstract_check/check_abstracts.py --n 2000         # a larger sample
  python exploration/abstract_check/check_abstracts.py --model gemma4:e4b

Results: exploration/abstract_check/answers.jsonl (every answer), sample.csv (what the model
called not an abstract, to look at) and summary.md. These files hold abstract text and are
never published.
"""

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from requests.adapters import HTTPAdapter

OLLAMA = "http://localhost:11434"
OPTIONS = {"temperature": 0, "seed": 1, "num_ctx": 8192, "num_predict": 64}   # the answer is one word; 300 with --reason
session = requests.Session()
session.mount("http://", HTTPAdapter(pool_connections=8, pool_maxsize=256))   # keep connections open: thousands of short requests
MAX_CHARS = 4000   # genuine abstracts from the curated databases are almost never longer; only webpage text is cut
SETTINGS = {"reason": False, "max_chars": MAX_CHARS}
FOLDER = os.path.join("exploration", "abstract_check")
REJECTED = os.path.join("1_search", "abstract_rejected.csv")
CURATED = ("europe_pmc", "elsevier", "springer", "semantic_scholar", "crossref")
KINDS = ["abstract", "fragment", "webpage_text", "other_work"]

PROMPT = """You check one record from a bibliographic database. It has a title and a text that should be the paper's abstract.

Decide what the text is:
- abstract: a summary of the paper's content (its aim, methods, findings or argument), even if short, poorly written or in any language.
- fragment: not a summary: a placeholder, keywords, author names or affiliations, a journal or copyright line, a section heading, a few words.
- webpage_text: text copied from a website: menus, advertising, cookie notices, spam, a news or blog article.
- other_work: a summary, but of a different work than the title (for example the title of a chapter with the book's description).

Do not judge quality or relevance to any topic. {answer_format}

Title: {title}

Text:
{text}
"""


def fingerprint(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def key_of(row):
    title = re.sub(r"[^a-z0-9]", "", row.get("title", "").lower())
    return row.get("doi") or f"{title}-{row.get('year')}"


def records():
    """Distinct papers with an abstract, in fingerprint order."""
    csv.field_size_limit(10**9)
    found = {}
    for path in sorted(glob.glob(os.path.join("1_search", "*.csv"))):
        if os.path.basename(path).startswith(("search_record", "outside_period", "abstract_")):
            continue
        with open(path, encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("abstract"):
                    found.setdefault(key_of(row), row)
    return sorted(found.items(), key=lambda item: fingerprint(item[0]))


def ask(model, title, text, url=OLLAMA):
    """Only the kind by default (fast); with --reason, also one sentence saying why."""
    properties = {"kind": {"type": "string", "enum": KINDS}}
    if SETTINGS["reason"]:
        properties["reason"] = {"type": "string"}
        answer_format = 'Answer in JSON: {"kind": "abstract" | "fragment" | "webpage_text" | "other_work", "reason": "<one short sentence>"}'
    else:
        answer_format = 'Answer in JSON: {"kind": "abstract" | "fragment" | "webpage_text" | "other_work"}'
    options = dict(OPTIONS, num_predict=300) if SETTINGS["reason"] else OPTIONS
    body = {"model": model, "stream": False, "think": False, "options": options, "format": {
                "type": "object", "required": list(properties), "properties": properties},
            "messages": [{"role": "user", "content": PROMPT.replace("{answer_format}", answer_format).replace(
                "{title}", title).replace("{text}", text[:SETTINGS["max_chars"]])}]}
    for attempt in range(3):
        try:
            response = session.post(f"{url}/api/chat", json=body, timeout=600)
            response.raise_for_status()
            return json.loads(response.json()["message"]["content"])
        except (requests.RequestException, ValueError, KeyError) as error:
            last = error
            time.sleep(2 ** attempt)
    return {"kind": "error", "reason": f"{type(last).__name__}"}


def write_run_record(folder, model, urls, parallel, total, to_ask):
    """What this run was, for reproducibility: model build, software, settings, machine."""
    record = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "options": OPTIONS, "max_chars": SETTINGS["max_chars"],
              "reason": SETTINGS["reason"], "servers": len(urls), "parallel_per_server": parallel,
              "requests_in_flight": 2 * len(urls) * parallel, "texts": total, "to_ask": to_ask, "cpus": cpu_share()}
    try:
        record["ollama_version"] = session.get(f"{urls[0]}/api/version", timeout=5).json().get("version")
        for entry in session.get(f"{urls[0]}/api/tags", timeout=5).json().get("models", []):
            if entry.get("name") == model or entry.get("model") == model:
                record["model_digest"] = entry.get("digest")
        record["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                       capture_output=True, text=True, timeout=20).stdout.strip() or "none (Apple or CPU)"
    except (requests.RequestException, OSError, subprocess.SubprocessError, ValueError):
        pass
    with open(os.path.join(folder or ".", "runs.jsonl"), "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def wilson(k, n, z=1.96):
    """95% interval for a proportion k/n (Wilson), better than the usual one when k is small."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, centre - half), min(1, centre + half)


def load_answers(path):
    answers = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            for line in file:
                try:
                    entry = json.loads(line)
                    answers[entry["key"]] = entry
                except (ValueError, KeyError):
                    pass
    return answers


def run(items, path, model, label, urls=None, parallel=1):
    """items: [(key, row-like dict with title, abstract, abstract_source)]. Saves each answer.
    Texts are shared out to the Ollama servers in turn, `parallel` at a time on each."""
    urls = urls or [OLLAMA]
    answers = load_answers(path)
    todo = [item for item in items if item[0] not in answers]
    print(f"{label}: {len(items)} texts, {len(items) - len(todo)} already answered, {len(todo)} to ask ({model}; "
          f"{len(urls)} servers x {parallel} at a time).", flush=True)
    if not todo:
        return answers
    for url in urls:
        try:
            requests.get(f"{url}/api/version", timeout=5).raise_for_status()
        except requests.RequestException:
            raise SystemExit(f"Ollama is not running at {url}. Start it (open the Ollama app, or `ollama serve`) and run again.")
    start = time.time()
    write_run_record(os.path.dirname(path), model, urls, parallel, len(items), len(todo))

    def work(job):
        number, (key, row) = job
        return key, row, ask(model, row["title"], row["abstract"], urls[number % len(urls)])

    with open(path, "a", encoding="utf-8") as file, ThreadPoolExecutor(max_workers=2 * len(urls) * parallel) as pool:
        for number, (key, row, answer) in enumerate(pool.map(work, enumerate(todo)), 1):
            entry = {"key": key, "model": model, "title": row["title"], "abstract_source": row.get("abstract_source", ""),
                     "length": row.get("length", len(row["abstract"])), "kind": answer.get("kind"),
                     "reason": answer.get("reason", ""), "abstract_text": row["abstract"][:300]}
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            file.flush()
            answers[key] = entry
            if number % 250 == 0 or number == len(todo):
                done = len(items) - len(todo) + number
                bad = sum(1 for k, _ in items if k in answers and answers[k]["kind"] not in ("abstract", "error"))
                answered = sum(1 for k, _ in items if k in answers)
                low, high = wilson(bad, answered)
                rate = (time.time() - start) / number
                print(f"  {done} of {len(items)} answered; not abstracts {bad} ({bad / answered:.1%}, 95% interval "
                      f"{low:.1%} to {high:.1%}); {60 / rate:.0f} texts per minute, about {rate * (len(todo) - number) / 60:.0f} min left", flush=True)
    return answers


def control(model, urls=None, parallel=1):
    """Texts whose answer is known: removed by the rules (not abstracts) and curated abstracts (abstracts)."""
    items_bad, items_good = [], []
    if os.path.exists(REJECTED):
        with open(REJECTED, encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                items_bad.append(("rejected|" + fingerprint(row["title"] + row["abstract_text"]),
                                  {"title": row["title"], "abstract": row["abstract_text"], "abstract_source": "rules_removed"}))
    curated = [(k, r) for k, r in records() if r.get("abstract_source") in CURATED]
    items_good = [(f"curated|{k}", r) for k, r in curated[:len(items_bad)]]   # as many as the removed texts
    os.makedirs(FOLDER, exist_ok=True)
    answers = run(items_bad + items_good, os.path.join(FOLDER, f"control_{model.replace(':', '_')}_{'reason' if SETTINGS['reason'] else 'kind'}.jsonl"), model, "Control", urls, parallel)
    flagged = sum(1 for k, _ in items_bad if answers[k]["kind"] not in ("abstract", "error"))
    passed = sum(1 for k, _ in items_good if answers[k]["kind"] == "abstract")
    print(f"\nRemoved texts called not abstracts: {flagged} of {len(items_bad)}.")
    print(f"Curated abstracts called abstracts:  {passed} of {len(items_good)}.")
    for k, _ in items_bad + items_good:
        a = answers[k]
        if (k.startswith("rejected") and a["kind"] == "abstract") or (k.startswith("curated") and a["kind"] != "abstract"):
            print(f"  disagrees with the known answer [{a['kind']}]: {a['title'][:60]} | {a['abstract_text'][:80]} | {a['reason']}")


def cpu_share():
    """The CPUs this machine may really use (a rented machine shows the host's cores but gets a share)."""
    for quota_file, period_file in (("/sys/fs/cgroup/cpu.max", None),
                                    ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            text = open(quota_file).read().split()
            quota, period = (text[0], text[1]) if period_file is None else (text[0], open(period_file).read().strip())
            if quota not in ("max", "-1"):
                return max(1, int(quota) // int(period))
        except (OSError, IndexError, ValueError):
            continue
    return os.cpu_count() or 1


def start_servers(copies, parallel, model, first_port=11600):
    """Start Ollama servers on a rented machine, one copy of the model each, and load them one at a time.
    copies 'auto': as many as the GPU memory holds (about 14 GB for Gemma 4 E4B with this context and
    `parallel` texts at a time, an estimate to confirm with a short run) and the CPUs allow (2 per copy,
    as in the screening runs, where 2 or 3 threads per copy were no slower); at most 4."""
    cpus = cpu_share()
    try:
        memory = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=20).stdout.split()[0])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        memory = 0
    count = max(1, min(4, memory // 14000, (cpus - 1) // 2)) if copies == "auto" else int(copies)
    OPTIONS["num_thread"] = max(1, min(4, (cpus - 1) // count))
    env = dict(os.environ, OLLAMA_KEEP_ALIVE="-1", OLLAMA_FLASH_ATTENTION="1", OLLAMA_NOPRUNE="1",
               OLLAMA_CONTEXT_LENGTH=str(OPTIONS["num_ctx"]), OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL=str(parallel))
    urls, processes = [], []
    for i in range(count):
        port = first_port + i
        log = open(f"ollama_{port}.log", "a")
        processes.append(subprocess.Popen(["ollama", "serve"], env=dict(env, OLLAMA_HOST=f"127.0.0.1:{port}"), stdout=log, stderr=log))
        urls.append(f"http://127.0.0.1:{port}")
    for url in urls:
        for _ in range(120):
            try:
                requests.get(f"{url}/api/version", timeout=5).raise_for_status()
                break
            except requests.RequestException:
                time.sleep(1)
        requests.post(f"{url}/api/generate", json={"model": model, "prompt": "hi", "stream": False, "think": False,
                                                    "keep_alive": -1, "options": dict(OPTIONS, num_predict=1)}, timeout=900)
    print(f"{count} servers started ({cpus} CPUs, {memory} MiB GPU memory, {OPTIONS['num_thread']} threads each).", flush=True)
    return urls, processes


def export_input(path, n):
    """The texts for a machine without the CSVs: key, title, source, true length and the first MAX_CHARS."""
    items = records()
    items = items if n == 0 else items[:n]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for key, row in items:
            file.write(json.dumps({"key": key, "title": row["title"], "abstract_source": row.get("abstract_source", ""),
                                   "length": len(row["abstract"]), "abstract": row["abstract"][:SETTINGS["max_chars"]]},
                                  ensure_ascii=False) + "\n")
    print(f"{len(items)} texts written to {path} (never publish it: it holds abstracts).")


def load_input(path):
    with open(path, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file if line.strip()]
    return [(row["key"], row) for row in rows]


def main():
    parser = argparse.ArgumentParser(description="Estimate how many abstracts in 1_search/ are not abstracts.")
    parser.add_argument("--n", type=int, default=1067, help="sample size (default: 1,067, +-3 points at 95%%; 0 = every text)")
    parser.add_argument("--model", default="gemma4:12b")
    parser.add_argument("--control", action="store_true", help="test the model on texts with known answers")
    parser.add_argument("--reason", action="store_true", help="also ask the model for a one-sentence reason (slower)")
    parser.add_argument("--servers", default="11434", help="Ollama servers to use: ports or URLs, separated by commas (default: 11434)")
    parser.add_argument("--start-servers", metavar="N", help="on a rented machine: start N Ollama servers here, or 'auto'")
    parser.add_argument("--parallel", type=int, default=1, help="texts at a time on each server (default 1; 8 on a rented card)")
    parser.add_argument("--input", help="read the texts from this file (made with --export-input) instead of 1_search/*.csv")
    parser.add_argument("--export-input", metavar="FILE", help="write the texts for a rented machine to FILE and stop")
    parser.add_argument("--out-dir", default=FOLDER, help="where answers and results go (default: exploration/abstract_check)")
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS, help="read only the first characters of each text (default 4,000)")
    args = parser.parse_args()
    SETTINGS.update(reason=args.reason, max_chars=args.max_chars)
    if args.export_input:
        export_input(args.export_input, args.n)
        return
    processes = []
    if args.start_servers:
        urls, processes = start_servers(args.start_servers, args.parallel, args.model)
    else:
        urls = [u if "://" in u else f"http://127.0.0.1:{u}" for u in args.servers.split(",")]
    try:
        if args.control:
            control(args.model, urls, args.parallel)
            return
        items = load_input(args.input) if args.input else records()
        sample = items if args.n == 0 else items[:args.n]
        folder = args.out_dir
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"answers_{args.model.replace(':', '_')}_{'reason' if args.reason else 'kind'}.jsonl")
        answers = run(sample, path, args.model, "Sample", urls, args.parallel)
    finally:
        for process in processes:
            process.terminate()
    kinds = {kind: sum(1 for k, _ in sample if k in answers and answers[k]["kind"] == kind) for kind in KINDS + ["error"]}
    done = sum(kinds.values())
    bad = done - kinds["abstract"] - kinds["error"]
    low, high = wilson(bad, done - kinds["error"])
    by_source = {}
    for key, row in sample:
        if key in answers and answers[key]["kind"] != "error":
            counts = by_source.setdefault(row.get("abstract_source") or "database (as downloaded)", [0, 0])
            counts[0] += 1
            counts[1] += answers[key]["kind"] != "abstract"
    with open(os.path.join(folder, "sample.csv"), "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["kind", "reason", "title", "abstract_source", "length", "abstract_text"])
        for key, _ in sample:
            a = answers.get(key)
            if a and a["kind"] not in ("abstract", "error"):
                writer.writerow([a["kind"], a["reason"], a["title"], a["abstract_source"], a["length"], a["abstract_text"]])
    lines = [f"# Abstract check ({args.model})", "",
             f"Sample: the first {len(sample)} of {len(items)} distinct papers with an abstract, by fingerprint; answered: {done}.", "",
             "| Answer | Texts |", "|---|---|"] + [f"| {k} | {v} |" for k, v in kinds.items()] + [
             "", f"Not abstracts: {bad} of {done - kinds['error']} ({bad / max(1, done - kinds['error']):.1%}; 95% interval {low:.1%} to {high:.1%}).",
             "", "| Source of the text | Texts | Called not abstracts |", "|---|---|---|"] + [
             f"| {s} | {c[0]} | {c[1]} |" for s, c in sorted(by_source.items(), key=lambda x: -x[1][0])]
    with open(os.path.join(folder, "summary.md"), "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
