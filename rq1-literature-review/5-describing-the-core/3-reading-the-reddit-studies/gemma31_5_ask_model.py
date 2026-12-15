# Name in the author's project: ~/glp1_local/open_models_30nov/scripts/run_task.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""run_task.py - pod side (also tested on the Mac against a mock server; no model on the Mac).
Task L: the extraction form of extract.py, then the yes/no theme pass of themes.py, for the 124 core papers (inputs/labels_inputs.jsonl).
Task S: one reading card for each of 26 Reddit studies (inputs/cards_inputs.jsonl, card_prompt_head.txt).
Same prompts, schemas and lists as the originals (inputs/l_spec.json was imported from them). New: thinking on.
Raw answers (with the model's thinking, which quotes papers: never leaves ~/glp1_local) go to OUT/raw_<task>_share<k>of<n>.jsonl;
finalize_*.py turns them into the original file formats. Resume: finished papers (in any share file of OUT) are skipped.
"""
import argparse, glob, hashlib, json, os, re, sys, time, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.environ.get("INPUTS", os.path.join(HERE, "..", "inputs"))


def ask(url, body, tries=4):
    data = json.dumps(body).encode()
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url + "/api/generate", data, {"Content-Type": "application/json"}), timeout=3600) as r:
                return json.load(r)
        except (OSError, ValueError) as e:
            print(f"    request failed ({e}); retrying in 30 s", flush=True)
            time.sleep(30)
    raise RuntimeError("server did not answer")


def call(a, prompt, options_extra, schema=None, num_predict=None):
    opts = {"temperature": 0, "seed": options_extra.get("seed", 1), "num_ctx": a.num_ctx, "num_predict": num_predict or a.num_predict}
    if a.threads: opts["num_thread"] = a.threads
    body = {"model": a.model, "prompt": prompt, "stream": False, "think": {"true": True, "false": False}.get(a.think, a.think),
            "keep_alive": "60m", "options": opts}
    if schema: body["format"] = schema
    t = time.time(); r = ask(a.url, body)
    r["_wall"] = round(time.time() - t, 1); r["_options"] = opts
    return r


def summary(r):
    return {"seconds": r["_wall"], "prompt_tokens": r.get("prompt_eval_count"), "eval_tokens": r.get("eval_count"),
            "done_reason": r.get("done_reason"), "thinking_chars": len(r.get("thinking") or ""), "total_s": round(r.get("total_duration", 0) / 1e9, 1)}


def tries(a, prompt, schema, check, label):
    """call until the answer passes check(response)->(ok, value); on 'length' or a bad answer, retry with a larger num_predict, then another seed."""
    log = []
    plan = [(1, a.num_predict), (1, min(a.num_predict * 2, a.num_ctx - 1024)), (2, a.num_predict)]
    for n, (seed, npred) in enumerate(plan, 1):
        r = call(a, prompt, {"seed": seed}, schema, npred)
        s = summary(r); s.update(attempt=n, seed=seed, num_predict=npred); log.append(s)
        ok, value = check(r)
        if ok:
            return value, r, log
        print(f"    {label}: attempt {n} failed ({r.get('done_reason')}, {s['eval_tokens']} tokens)", flush=True)
    return None, r, log


def share_ok(i, share):
    k, n = map(int, share.split("/")); return i % n == k - 1


def done_ids(out, task):
    d = set()
    for f in glob.glob(f"{out}/raw_{task}_share*.jsonl"):
        for l in open(f):
            try:
                r = json.loads(l)
                if r.get("ok"): d.add(r["id"])      # a failed paper is retried on the next pass
            except Exception: pass
    return d


def task_L(a):
    spec = json.load(open(f"{IN}/l_spec.json"))
    papers = [json.loads(l) for l in open(f"{IN}/labels_inputs.jsonl")]
    if a.trial:      # two from the fixed order and the longest text
        papers = list({p["key"]: p for p in [papers[0], papers[2], max(papers, key=lambda p: len(p["text"]))]}.values())[:a.trial]
    if a.only: papers = [p for p in papers if p["key"] in a.only.split("|")]
    todo = [p for i, p in enumerate(papers) if share_ok(i, a.share)]
    done = done_ids(a.out, "L"); ai = re.compile(spec["AI"], spec["AI_FLAGS"])
    lists = spec["LISTS"]
    for n, p in enumerate(todo, 1):
        if p["key"] in done: continue
        t0 = time.time()
        prompt = spec["PROMPT"].replace("{title}", p["title"]).replace("{text}", p["text"])
        def check1(r):
            try:
                v = json.loads(r["response"])
                return all(k in v for k in spec["FIELDS"]), v
            except Exception: return False, None
        ans, r1, log1 = tries(a, prompt, spec["SCHEMA"], check1, p["key"][:30])
        rec = {"id": p["key"], "title": p["title"], "year": p["year"], "doi": p["doi"], "text_characters": p["text_characters"],
               "stage1": {"answer": ans, "thinking": r1.get("thinking"), "log": log1}}
        if ans is not None:
            row = {k: "; ".join(dict.fromkeys(i.strip() for i in v if i.strip())) if isinstance(v, list) else v for k, v in ans.items()}
            tp = ("For a literature review on GLP-1 drugs on social media, say for each theme whether it is a focus of this "
                  "paper's research question or findings (yes), or only mentioned or absent (no).\n\nThemes:\n"
                  + "\n".join(f"- {k}: {v}" for k, v in spec["THEMES"].items())
                  + f"\n\nTitle: {p['title']}\nAbstract: {p['abstract'] or '(none)'}\n"
                  f"Research question: {row['research_question']}\nMain findings: {row['main_findings']}")
            def check2(r):
                try:
                    v = json.loads(r["response"]); return all(k in v for k in spec["THEMES"]), v
                except Exception: return False, None
            sa, r2, log2 = tries(a, tp, spec["THEMES_SCHEMA"], check2, p["key"][:30])
            themes = None
            if sa is not None:
                themes = [k for k in spec["THEMES"] if sa.get(k) == "yes"]
                if ai.search(row["methods"]): themes.append("methods for analysing online data (AI, NLP)")
            rec["stage2"] = {"answer": sa, "themes": themes, "thinking": r2.get("thinking"), "log": log2}
        rec["seconds"] = round(time.time() - t0, 1)
        rec["ok"] = ans is not None and rec.get("stage2", {}).get("answer") is not None
        with open(f"{a.out}/raw_L_share{a.share.replace('/', 'of')}.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"{n} of {len(todo)} L: {rec['seconds']} s ok={rec['ok']} out_tokens={log1[-1]['eval_tokens']} | {p['title'][:50]}", flush=True)


# ---------- Task S
PAGE = re.compile(r"\[\[page (\d+)\]\]\n")


def cut_pages(text, limit):
    """keep whole pages from the head (60%) and from the tail (40%); returns (text_in, info)"""
    if len(text) <= limit: return text, {"cut": False, "characters": len(text)}
    parts = [(m.start(), int(m.group(1))) for m in PAGE.finditer(text)]
    if not parts: return text[:int(limit * .6)] + "\n[[... middle omitted ...]]\n" + text[-int(limit * .4):], {"cut": True, "kind": "characters", "characters": len(text)}
    pages = [(pg, text[s:(parts[i + 1][0] if i + 1 < len(parts) else len(text))]) for i, (s, pg) in enumerate(parts)]
    head, tail, used = [], [], 0
    for pg, t in pages:
        if used + len(t) > limit * .6 and head: break
        head.append((pg, t)); used += len(t)
    rest = pages[len(head):]
    for pg, t in reversed(rest):
        if used + len(t) > limit and tail: break
        if used + len(t) > limit: break
        tail.insert(0, (pg, t)); used += len(t)
    om = [pg for pg, _ in rest[:len(rest) - len(tail)]]
    note = f"[[... pages {om[0]}-{om[-1]} omitted to fit the limit ...]]\n" if om else ""
    text_in = "".join(t for _, t in head) + note + "".join(t for _, t in tail)
    return text_in, {"cut": True, "kind": "pages", "characters": len(text), "sent_characters": len(text_in),
                     "kept_head_pages": [head[0][0], head[-1][0]], "kept_tail_pages": [tail[0][0], tail[-1][0]] if tail else None,
                     "omitted_pages": [om[0], om[-1]] if om else None, "limit": limit}


EVID = re.compile(r'^\s*-\s*\[[^\]]+\]\s*".+"', re.M)


def task_S(a):
    head = open(f"{IN}/card_prompt_head.txt").read()
    papers = [json.loads(l) for l in open(f"{IN}/cards_inputs.jsonl")]
    if a.trial: papers = [p for p in papers if p["id"] in ("R04", "R10")][:a.trial]
    if a.only: papers = [p for p in papers if p["id"] in a.only.split("|")]
    todo = [p for i, p in enumerate(papers) if share_ok(i, a.share)]
    done = done_ids(a.out, "S"); os.makedirs(f"{a.out}/cards", exist_ok=True)
    for n, p in enumerate(todo, 1):
        if p["id"] in done: continue
        text_in, info = cut_pages(p["text"], a.max_chars)
        prompt = (head + f"\nNOW FILL THE CARD FOR THIS PAPER.\nCard id: {p['id']}\nPaper title: {p['title']}\n\nPAPER TEXT (with [[page N]] markers):\n"
                  + text_in + f"\n\nEND OF PAPER TEXT. Write the card for {p['id']} now.")
        def check(r):
            t = (r.get("response") or "").strip()
            t = re.sub(r"^```(?:markdown)?\s*|\s*```$", "", t)
            return (r.get("done_reason") == "stop" and t.startswith("#") and len(EVID.findall(t)) >= 3 and "## Evidence" in t), t
        card, r, log = tries(a, prompt, None, check, p["id"])
        rec = {"id": p["id"], "ok": card is not None, "cut": info, "prompt_characters": len(prompt), "thinking": r.get("thinking"), "log": log,
               "seconds": sum(x["seconds"] for x in log)}
        if card is None: rec["last_response"] = r.get("response")
        else: open(f"{a.out}/cards/{p['id']}.md", "w").write(card + "\n"); rec["card_characters"] = len(card)
        with open(f"{a.out}/raw_S_share{a.share.replace('/', 'of')}.jsonl", "a") as f: f.write(json.dumps(rec) + "\n")
        print(f"{n} of {len(todo)} S: {p['id']} {rec['seconds']} s ok={rec['ok']} prompt_tokens={log[-1]['prompt_tokens']} eval={log[-1]['eval_tokens']} cut={info['cut']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["L", "S"]); ap.add_argument("--model", required=True); ap.add_argument("--think", default="medium")
    ap.add_argument("--out", required=True); ap.add_argument("--share", default="1/1"); ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--num-ctx", type=int, default=32768); ap.add_argument("--num-predict", type=int, default=12000)
    ap.add_argument("--threads", type=int, default=6); ap.add_argument("--max-chars", type=int, default=120000)
    ap.add_argument("--trial", type=int, default=0); ap.add_argument("--only")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    (task_L if a.task == "L" else task_S)(a)


if __name__ == "__main__":
    main()
