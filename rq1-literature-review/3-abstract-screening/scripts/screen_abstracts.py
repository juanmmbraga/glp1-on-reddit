# Name in the author's project: RQ1 - Literature review/3_abstract_screening.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
3_abstract_screening.py - step 3: screen the research papers with language models.

A model reads each paper's title and abstract (2_clean_and_filter/<topic>_papers.csv) and checks the topic's
criteria (3_abstract_screening.yaml) one by one as met, not_met or unclear, quoting its evidence.
The decision follows from the criteria:

  include     every criterion is met
  uncertain   no criterion is clearly not met, but at least one is unclear (counts as include)
  exclude     at least one criterion is clearly not met

Every answer is tied to the exact text the model read (the whole prompt: instructions, title
and abstract). A paper is screened when the model has no answer for its current text: a new
paper, an abstract found later, or changed instructions. Answers are never overwritten; the
decision used is the first answer for the paper's current text.

Open models run through Ollama, on this computer or on a rented graphics card:
  --model gemma4:12b                 the model (any Ollama model)
  --papers all | candidates          every paper (default) or the title-rule passes and near misses
  --parallel 8                       papers at a time per Ollama server
  --servers 11434,11435              Ollama servers to use; or --start-servers 2 to start them here
                                     (threads per copy sized to the machine's real CPU share)
  --threads 4                        CPU threads per server (default: fitted to the machine)
  --think low                        for models that can't turn reasoning off (gpt-oss)
  --share 2/3                        this machine's share of the papers, when a run is split
                                     between machines (one paper in three, starting at the 2nd)
  --machine NAME                     name written with each answer (default: this computer's)
Papers are taken in order of priority: every glp1_on_social_media paper first, then the papers
each topic's title rule accepts or nearly accepts, then the rest. A run can be stopped at any
moment and resumed with the same command.

Other actions:
  --recheck DIR                      with --model-choice: answer the test set again on this machine, writing
                                     to DIR only (a check of repeatability: 8_checks/recheck_on_another_machine.py)
  --model-choice                     screen the model-choice test set (3_abstract_screening/choosing_the_models/), reusing
                                     answers already given for the same text; scoring: model_choice.py score
  --status                           per topic and model: papers with an answer for their current text
  --tables                           rebuild 3_abstract_screening/tables/<topic>_<model>.csv from the answers

Files, in 3_abstract_screening/:
  answers/<model>/<machine>.jsonl    every answer as it arrived (raw), with the text fingerprint
  tables/<topic>_<model>.csv          one decision per paper for its current text
  prompts/<topic>_prompt.txt          the instructions the models read
  runs.csv                           one line per run: model build, Ollama version, settings, machine
  (the test that chose the models is in 3_abstract_screening/choosing_the_models/, with its own script)

Usage:
  python 3_abstract_screening.py --model gemma4:12b
  python 3_abstract_screening.py --model gpt-oss:20b --think low --start-servers 2 --parallel 8
  python 3_abstract_screening.py --status
"""

import argparse
import csv
import datetime
import glob
import hashlib
import json
import os
import platform
import queue
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request

import yaml

SETTINGS_FILE = "3_abstract_screening.yaml"
PAPERS_DIR = "2_clean_and_filter"
OUT_DIR = "3_abstract_screening"
ANSWERS_DIR = os.path.join(OUT_DIR, "answers")
TABLES_DIR = os.path.join(OUT_DIR, "tables")
PROMPTS_DIR = os.path.join(OUT_DIR, "prompts")
MODEL_CHOICE_FILE = os.path.join("3_abstract_screening", "choosing_the_models", "test_set_texts.csv")
RUNS_FILE = os.path.join(OUT_DIR, "runs.csv")
PRIORITY_TOPIC = "glp1_on_social_media"

# Fixed settings, recorded with every run. Temperature 0 and a fixed seed: the same answer on
# the same machine. 16,384 tokens of context fit the longest record whole. Thinking is off where
# the model allows it: the criterion checklist is the model's reasoning.
OPTIONS = {"temperature": 0, "seed": 1, "num_ctx": 16384, "num_predict": 600}
REASONING_PREDICT = 4000      # output tokens when the model also writes its reasoning (--think)

ANSWERS = ("met", "not_met", "unclear")
DECISION_COLUMNS = ["key", "decision", "score", "criteria", "evidence", "seconds", "title_rule",
                    "title", "year", "doi", "machine", "text_id"]
RUN_COLUMNS = ["started", "model", "digest", "ollama_version", "options", "think", "servers",
               "parallel", "threads", "machine", "gpu", "cpus", "share", "papers", "to_screen", "answered"]

PROMPT = """You are screening titles and abstracts for a literature review. Your goal is to avoid wrongly excluding a paper that may be eligible. Judge only from the title and abstract below, which may be in any language. Do not use outside knowledge.

Topic: {description}

Criteria:
{criteria}
{exclusions}
For each criterion, answer "met", "not_met" or "unclear". Answer "not_met" only when the title or abstract shows that the criterion is not satisfied. If the information needed is missing, answer "unclear".
Then quote or paraphrase the evidence from the title or abstract in one short sentence, and decide:
- "include" if every criterion is met
- "uncertain" if no criterion is not_met but at least one is unclear
- "exclude" if at least one criterion is not_met
Finally, give a score from 0 to 100 for how well the paper fits the topic.

Title: {title}
Abstract: {abstract}

Answer only with JSON in this form:
{{"criteria": {{{criteria_form}}}, "evidence": "...", "decision": "include, uncertain or exclude", "score": 0}}"""

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows, columns):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def paper_key(paper):
    """Two records are the same paper if they share a DOI, or (without DOI) title and year.
    The same function is in every step's script; it must stay identical."""
    if paper.get("doi"):
        return paper["doi"]
    title = re.sub(r"[^a-z0-9]", "", str(paper.get("title", "")).lower())
    return f"{title}-{paper.get('year')}"


def load_topics(include_all=False):
    with open(SETTINGS_FILE, encoding="utf-8") as file:
        topics = yaml.safe_load(file)["topics"]
    return {n: t for n, t in topics.items() if include_all or t.get("model_screening", True)}


def model_file(model):
    """'gemma4:12b' -> 'gemma4_12b'"""
    return model.replace(":", "_").replace("/", "_")


# ---------------------------------------------------------------------------
# The instructions
# ---------------------------------------------------------------------------

def criteria_of(topic):
    return topic.get("model_criteria") or {"fits": topic["model_criterion"]}


def prompt_for(topic, title, abstract):
    criteria = criteria_of(topic)
    exclusions = topic.get("model_exclusions") or []
    return PROMPT.format(
        description=topic["description"],
        criteria="\n".join(f"- {name}: {text}" for name, text in criteria.items()),
        exclusions=("\nExamples of papers that do not fit:\n" + "\n".join(f"- {e}" for e in exclusions) + "\n")
        if exclusions else "",
        criteria_form=", ".join(f'"{name}": "met, not_met or unclear"' for name in criteria),
        title=title,
        abstract=abstract or "(no abstract available)",
    )


def text_id(prompt):
    """The fingerprint of the exact text a model read; an answer counts for a paper only while
    the paper's prompt has this fingerprint."""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


def answer_schema(topic):
    names = list(criteria_of(topic))
    return {
        "type": "object",
        "properties": {
            "criteria": {"type": "object", "properties": {n: {"type": "string", "enum": list(ANSWERS)} for n in names},
                         "required": names},
            "evidence": {"type": "string"},
            "decision": {"type": "string", "enum": ["include", "uncertain", "exclude"]},
            "score": {"type": "integer"},
        },
        "required": ["criteria", "evidence", "decision", "score"],
    }


def read_answer(answer, topic):
    """A model's JSON answer as a decision row. The decision is worked out from the criteria;
    the model's own decision is used only if its criteria are incomplete."""
    names = list(criteria_of(topic))
    criteria = answer.get("criteria") or {}
    values = [str(criteria.get(n, "")).lower() for n in names]
    if all(v in ANSWERS for v in values):
        decision = "exclude" if "not_met" in values else "include" if all(v == "met" for v in values) else "uncertain"
    else:
        decision = str(answer.get("decision", "")).lower()
        if decision not in ("include", "uncertain", "exclude"):
            raise ValueError("no usable decision")
    try:
        score = max(0, min(100, int(answer.get("score"))))
    except (TypeError, ValueError):
        score = ""
    return {"decision": decision, "score": score,
            "criteria": "; ".join(f"{n}={v or '?'}" for n, v in zip(names, values)),
            "evidence": " ".join(str(answer.get("evidence", "")).split())[:300]}


def decide(response, topic):
    try:
        return read_answer(json.loads(response), topic)
    except (ValueError, TypeError, AttributeError):
        return None


# ---------------------------------------------------------------------------
# Papers and answers
# ---------------------------------------------------------------------------

def jobs_for(topics, which="all"):
    """Every paper to screen, as a job with its prompt, in order of priority."""
    first, rest = [], []
    for name, topic in topics.items():
        for paper in read_csv(os.path.join(PAPERS_DIR, f"{name}_papers.csv")):
            candidate = "yes" in (paper.get("title_rule"), paper.get("near_miss"))
            if which == "candidates" and not candidate:
                continue
            prompt = prompt_for(topic, paper["title"], paper.get("abstract", ""))
            job = {"topic": name, "key": paper_key(paper), "text_id": text_id(prompt), "set": "papers",
                   "prompt": prompt, "paper": paper}
            (first if name == PRIORITY_TOPIC or candidate else rest).append(job)
    return first + rest


def model_choice_jobs(topics):
    """The papers of the model-choice test set (3_abstract_screening/choosing_the_models/test_set_texts.csv)."""
    jobs = []
    for paper in read_csv(MODEL_CHOICE_FILE):
        name = PRIORITY_TOPIC                    # the test set is of the thesis topic
        prompt = prompt_for(topics[name], paper["title"], paper.get("abstract", ""))
        jobs.append({"topic": name, "key": paper["key"], "text_id": text_id(prompt), "set": "model_choice",
                     "prompt": prompt, "paper": paper})
    return jobs


def load_answers(model, folder=ANSWERS_DIR):
    """Every saved answer of a model: {(topic, key, text_id, set): first answer}."""
    found = {}
    for path in sorted(glob.glob(os.path.join(folder, model_file(model), "*.jsonl"))):
        with open(path, encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue            # a line cut short when a machine stopped
                if row.get("response") is None:
                    continue
                ident = (row["topic"], row["key"], row["text_id"], row.get("set", "papers"))
                if ident not in found or row.get("finished", "") < found[ident].get("finished", ""):
                    found[ident] = row
    return found


def models_answered():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(ANSWERS_DIR, "*")) if os.path.isdir(p))


def write_tables(model_name, topics):
    """One decision per paper, for its current text, in 3_abstract_screening/tables/<topic>_<model>.csv."""
    answers = load_answers(model_name)
    for name, topic in topics.items():
        rows, missing = [], 0
        for job in jobs_for({name: topic}):
            row = answers.get((name, job["key"], job["text_id"], "papers"))
            if not row:
                missing += 1
                continue
            paper = job["paper"]
            decision = decide(row["response"], topic) or {"decision": "", "evidence": "no usable answer"}
            rows.append({**decision, "key": job["key"], "seconds": row.get("seconds", ""),
                         "title_rule": paper.get("title_rule", ""), "title": paper["title"],
                         "year": paper.get("year", ""), "doi": paper.get("doi", ""),
                         "machine": row.get("machine", ""), "text_id": job["text_id"]})
        if rows:        # a model that screened none of this topic's papers (e.g. one that only took the model-choice test) gets no table
            write_csv(os.path.join(TABLES_DIR, f"{name}_{model_file(model_name)}.csv"), rows, DECISION_COLUMNS)
        print(f"  {name}: {len(rows)} decisions" + (f", {missing} papers without an answer for their current text"
                                                     if missing else ""))


def status(topics):
    for model_name in models_answered():
        answers = load_answers(model_name)
        print(f"{model_name}:")
        for name, topic in topics.items():
            jobs = jobs_for({name: topic})
            done = sum((name, j["key"], j["text_id"], "papers") in answers for j in jobs)
            print(f"  {name:30} {done:6} of {len(jobs):6} papers answered for their current text")


# ---------------------------------------------------------------------------
# Ollama
# ---------------------------------------------------------------------------

# Ollama runs on this machine: never send its requests through a proxy set in the environment.
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def call(url, path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    with LOCAL.open(request, timeout=timeout) as response:
        return json.loads(response.read())


def cpu_share():
    """The CPUs this machine may really use. A rented machine shows all of the host's cores but
    gets only a share (its cgroup); programs sized by the host get throttled."""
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


def gpu_name():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or platform.machine()


def copies_that_fit(cpus):
    """Two copies of a model when the GPU has 40 GB or more and the machine 7 CPUs or more:
    with short texts one copy leaves the GPU half idle (2 copies of Gemma 4 12B or gpt-oss-20b
    take about 33-38 GB)."""
    try:
        memory = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=20).stdout.split()[0])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        memory = 0
    return 2 if memory >= 40000 and cpus >= 7 else 1


def start_servers(count, parallel, first_port=11600):
    """Start `count` Ollama servers here, one copy of the model each, and return their URLs and
    processes. Each takes `parallel` papers at a time."""
    env = dict(os.environ, OLLAMA_KEEP_ALIVE="-1", OLLAMA_FLASH_ATTENTION="1", OLLAMA_NOPRUNE="1",
               OLLAMA_CONTEXT_LENGTH=str(OPTIONS["num_ctx"]), OLLAMA_MAX_LOADED_MODELS="1",
               OLLAMA_NUM_PARALLEL=str(parallel))
    os.makedirs(os.path.join(OUT_DIR, "logs"), exist_ok=True)
    urls, processes = [], []
    for i in range(count):
        port = first_port + i
        log = open(os.path.join(OUT_DIR, "logs", f"ollama_{port}.log"), "a")
        processes.append(subprocess.Popen(["ollama", "serve"], env=dict(env, OLLAMA_HOST=f"127.0.0.1:{port}"),
                                          stdout=log, stderr=log))
        urls.append(f"http://127.0.0.1:{port}")
    for url in urls:
        for _ in range(120):
            try:
                call(url, "/api/version", timeout=5)
                break
            except OSError:
                time.sleep(1)
    return urls, processes


def warm(urls, model, options, think):
    """Load the copies one at a time, with the run's options, so each server plans its GPU
    memory knowing about the copies already loaded."""
    for url in urls:
        call(url, "/api/generate", {"model": model, "prompt": "hi", "stream": False, "think": think,
                                    "keep_alive": -1, "options": dict(options, num_predict=1)})


def screen(args, topics):
    model = args.model
    think = False if args.think in (None, "false") else args.think
    if args.start_servers:
        cpus = cpu_share()
        copies = copies_that_fit(cpus) if args.start_servers == "auto" else int(args.start_servers)
        threads = args.threads or max(1, min(4, (cpus - 1) // copies))
        urls, processes = start_servers(copies, args.parallel)
    else:
        cpus, threads, processes = cpu_share(), args.threads, []
        urls = [f"http://127.0.0.1:{p.strip()}" for p in args.servers.split(",")]
    options = dict(OPTIONS, **({"num_thread": threads} if threads else {}))
    if think:
        options["num_predict"] = REASONING_PREDICT

    try:
        jobs = model_choice_jobs(topics) if args.model_choice else jobs_for(topics, args.papers)
        if args.share:
            part, parts = (int(x) for x in args.share.split("/"))
            jobs = jobs[part - 1::parts]
        answers = load_answers(model, args.recheck or ANSWERS_DIR)     # --recheck: only its own answers (resume)
        todo = [j for j in jobs if (j["topic"], j["key"], j["text_id"], j["set"]) not in answers
                and (j["topic"], j["key"], j["text_id"], "papers") not in answers]       # same text: reuse
        answered = len(jobs) - len(todo)
        if args.limit:
            todo = todo[:args.limit]
        print(f"{model}: {len(jobs)} papers, {answered} already answered for their current text, "
              f"{len(todo)} to screen | {len(urls)} servers x {args.parallel} at a time, "
              f"{threads or 'default'} threads, {cpus} CPUs", flush=True)
        for name, topic in topics.items():
            os.makedirs(PROMPTS_DIR, exist_ok=True)
            with open(os.path.join(PROMPTS_DIR, f"{name}_prompt.txt"), "w", encoding="utf-8") as file:
                file.write(prompt_for(topic, "{title}", "{abstract}"))
        if not todo:
            return
        if args.start_servers:
            warm(urls, model, options, think)
        version = call(urls[0], "/api/version").get("version", "")
        digest = next((m.get("digest", "") for m in call(urls[0], "/api/tags").get("models", [])
                       if m.get("name") == model), "")
        started = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        run_line = {"started": started, "model": model, "digest": digest, "ollama_version": version,
                    "options": json.dumps(options), "think": think, "servers": len(urls), "parallel": args.parallel,
                    "threads": threads or "", "machine": args.machine, "gpu": gpu_name(), "cpus": cpus,
                    "share": args.share or "", "papers": args.papers, "to_screen": len(todo), "answered": ""}

        out_dir = os.path.join(args.recheck or ANSWERS_DIR, model_file(model))
        runs_file = os.path.join(args.recheck, "runs.csv") if args.recheck else RUNS_FILE
        os.makedirs(out_dir, exist_ok=True)
        out = open(os.path.join(out_dir, f"{args.machine}.jsonl"), "a", encoding="utf-8")
        tasks = queue.Queue()
        for job in todo:
            tasks.put(job)
        lock, finished, start = threading.Lock(), [], time.time()
        schemas = {name: answer_schema(topic) for name, topic in topics.items()}

        def worker(url):
            while True:
                try:
                    job = tasks.get_nowait()
                except queue.Empty:
                    return
                body = {"model": model, "prompt": job["prompt"], "format": schemas[job["topic"]], "stream": False,
                        "think": think, "keep_alive": -1, "options": options}
                row = {"topic": job["topic"], "key": job["key"], "text_id": job["text_id"], "set": job["set"],
                       "response": None}
                for _ in range(3):
                    asked = time.time()
                    try:
                        answer = call(url, "/api/generate", body)
                        row.update(response=answer.get("response", ""), seconds=round(time.time() - asked, 2),
                                   prompt_tokens=answer.get("prompt_eval_count"),
                                   output_tokens=answer.get("eval_count"), done_reason=answer.get("done_reason"),
                                   thinking_chars=len(answer.get("thinking") or ""))
                        break
                    except Exception as error:          # a network hiccup or a server restart
                        row["error"] = f"{type(error).__name__}: {error}"[:300]
                        time.sleep(10)
                row.update(machine=args.machine, finished=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
                with lock:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    finished.append(time.time())

        workers = [threading.Thread(target=worker, args=(urls[i % len(urls)],), daemon=True)
                   for i in range(len(urls) * args.parallel)]
        for thread in workers:
            thread.start()
        while any(t.is_alive() for t in workers):
            time.sleep(30)
            with lock:
                now, count = time.time(), len(finished)
                recent = sum(now - t < 600 for t in finished)
            rate = recent / min(600, now - start) * 60
            left = len(todo) - count
            progress = {"model": model, "machine": args.machine, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "done": count, "to_screen": len(todo), "per_minute": round(rate, 1),
                        "hours_left": round(left / rate / 60, 2) if rate else None}
            with open(os.path.join(out_dir, f"{args.machine}_progress.json"), "w") as file:
                json.dump(progress, file)
            print(f"  {count} of {len(todo)} | {rate:.0f} per minute | about "
                  f"{left / rate / 60 if rate else 0:.1f} h left", flush=True)
        out.close()
        run_line["answered"] = len(finished)
        is_new = not os.path.exists(runs_file)
        with open(runs_file, "a", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=RUN_COLUMNS)
            if is_new:
                writer.writeheader()
            writer.writerow(run_line)
        print(f"{model}: {len(finished)} answers in {(time.time() - start) / 3600:.1f} h", flush=True)
    finally:
        for process in processes:
            process.terminate()


def main():
    parser = argparse.ArgumentParser(description="Screen the research papers with language models.")
    parser.add_argument("topics", nargs="*", help="topics (default: every topic with model screening)")
    parser.add_argument("--model", help="Ollama model, e.g. gemma4:12b or gpt-oss:20b")
    parser.add_argument("--papers", choices=["all", "candidates"], default="all")
    parser.add_argument("--parallel", type=int, default=8, help="papers at a time per server")
    parser.add_argument("--servers", default="11434", help="Ollama ports, separated by commas")
    parser.add_argument("--start-servers", metavar="N", help="start N Ollama servers here, or 'auto' (two copies "
                        "when the GPU has 40 GB or more and the machine 7 CPUs or more, otherwise one)")
    parser.add_argument("--threads", type=int, help="CPU threads per server")
    parser.add_argument("--think", help="reasoning level for models that can't turn it off (low)")
    parser.add_argument("--share", help="this machine's share, e.g. 2/3")
    parser.add_argument("--machine", default=socket.gethostname().split(".")[0], help="name saved with each answer")
    parser.add_argument("--limit", type=int, help="stop after this many papers (a quick test)")
    parser.add_argument("--model-choice", action="store_true", help="screen the model-choice test set")
    parser.add_argument("--recheck", metavar="DIR", help="answer again, ignoring the saved answers, and write to DIR "
                        "(never to the screening's answers); answers already in DIR are kept, so a stopped run resumes")
    parser.add_argument("--status", action="store_true", help="answers per topic and model")
    parser.add_argument("--tables", action="store_true", help="rebuild the decision tables from the answers")
    args = parser.parse_args()
    csv.field_size_limit(10**9)
    topics = load_topics()
    if args.topics:
        topics = {n: t for n, t in topics.items() if n in args.topics}

    if args.status:
        status(topics)
    elif args.tables:
        for name, topic in topics.items():
            os.makedirs(PROMPTS_DIR, exist_ok=True)
            with open(os.path.join(PROMPTS_DIR, f"{name}_prompt.txt"), "w", encoding="utf-8") as file:
                file.write(prompt_for(topic, "{title}", "{abstract}"))
        for model_name in ([model_file(args.model)] if args.model else models_answered()):
            print(f"{model_name}:")
            write_tables(model_name, topics)
    elif args.model_choice:
        if not args.model:
            raise SystemExit("Give the model: --model gemma4:12b")
        if args.recheck and os.path.abspath(args.recheck).startswith(os.path.abspath(OUT_DIR)):
            raise SystemExit("--recheck must write outside 3_abstract_screening/, so the screening's answers stay as they are")
        screen(args, topics)
    else:
        if not args.model:
            raise SystemExit("Give the model: --model gemma4:12b")
        if not args.start_servers and not shutil.which("ollama"):
            print("Note: Ollama is not installed here; using the servers given with --servers.")
        screen(args, topics)
        print("Decision tables:")
        write_tables(model_file(args.model), topics)


if __name__ == "__main__":
    main()
