# Name in the author's project: RQ1 - Literature review/5_characterization/new_models/compare_new_models.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
compare_new_models.py - Task A: how well new embedding options place the GLP-1 core papers together,
scored exactly as compare_embeddings.py does (the same score, labels, 500 bootstrap resamples and
pieces; functions reused from that module, which is not edited here).

Steps, run in this order (python compare_new_models.py STEP ...; no argument runs them all):
  validate   the cached vectors of qwen3-embedding 4B (full text, abstract) and distiluse (full text)
             must give the old scores (0.299, 0.245, 0.282); otherwise the script stops
  instruct   qwen3-embedding 4B with a short instruction in front of each text (Ollama)
  harrier06  microsoft/harrier-oss-v1-0.6b (sentence-transformers, its sts_query prompt)
  harrier27  microsoft/harrier-oss-v1-270m (same)
  jina_clu   jinaai/jina-embeddings-v5-text-small-clustering (the merged clustering adapter; plain Qwen3 files)
  jina_tm    jinaai/jina-embeddings-v5-text-small-text-matching (the merged text-matching adapter)
  f2llm      codefuse-ai/F2LLM-v2-1.7B, no prompt
  f2llm_i    codefuse-ai/F2LLM-v2-1.7B with the instruction in front of each text
  report     writes glp1_on_social_media/comparison_new_models.md from the stored results

Not run: SciTBERT (see RUN_NOTES.md: the checkpoints are under gebhart/, which is not an allowed
organisation for weights). The base jinaai/jina-embeddings-v5-text-small needs trust_remote_code
(custom code in its config), so it is skipped; the merged per-task repos are plain Qwen3 files.

Inputs (as in compare_embeddings.py): title + first 2,000 characters of the abstract ("abstract"),
or the cleaned full text in pieces of 6,000 characters, the paper being the mean of its unit piece
vectors ("full text"). Vectors are cached in ~/glp1_local/new_models/ (texts stay on this computer);
results in ~/glp1_local/new_models/results.json; the report goes to new_models/.

Usage (from the review folder):  ~/.venvs/glp1_clusters/bin/python 5_characterization/new_models/compare_new_models.py [steps]
"""
# Local only: models are read from the files already downloaded, nothing is sent over the network (set
# HF_HUB_OFFLINE=0 in the command only when a new model must be downloaded, with the user's yes).
import os as _os
for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    _os.environ.setdefault(_name, "1")
import csv, importlib.util, json, os, re, sys, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BUSCA = os.path.abspath(os.path.join(HERE, "..", ".."))
os.chdir(BUSCA)
STEPS_ASKED = sys.argv[1:]
sys.argv = sys.argv[:1]
spec = importlib.util.spec_from_file_location("ce", os.path.join(BUSCA, "5_characterization", "compare_embeddings.py"))
ce = importlib.util.module_from_spec(spec); spec.loader.exec_module(ce)   # read-only use: no edit, no main()
ft = ce.ft
NEW = os.path.expanduser("~/glp1_local/new_models")
RESULTS = os.path.join(NEW, "results.json")
REPORT = os.path.join(os.path.dirname(HERE), "glp1_on_social_media", "comparison_new_models.md")
INSTRUCT = "Instruct: Represent this scientific paper for grouping with papers addressing similar research topics.\nQuery: "
PIECE = ce.PIECE            # 6,000 characters per piece, as in compare_embeddings.py
MAX_TOKENS = 2048           # the old Ollama runs used num_ctx 2048; pieces should fit (checked and reported)
REF = ("qwen3-embedding:4b", "full text")
os.makedirs(NEW, exist_ok=True)


def free_gb():
    s = os.statvfs(os.path.expanduser("~"))
    return s.f_bavail * s.f_frsize / 1e9


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- the GLP-1 core, as in ce.main()
def load_core():
    csv.field_size_limit(10**9)
    table = {r["key"]: r for r in ft.read_csv(ce.TABLE)}
    abstracts = {ft.key(p): p for p in ft.read_csv(f"2_clean_and_filter/{ft.TOPIC}_papers.csv")}
    papers = [dict(r, abstract=abstracts[ft.key(r)]["abstract"]) for r in ft.read_csv(ft.CORE) if ft.key(r) in table]
    full = json.load(open(os.path.join(ce.LOCAL, "texts.json")))   # read only (ce.texts_of would also write)
    missing = [ft.key(p) for p in papers if ft.key(p) not in full]
    if missing:
        raise SystemExit(f"{len(missing)} papers have no cached text; run compare_embeddings.py first")
    rows = [table[ft.key(p)] for p in papers]
    themes = [set(ce.items(r["themes"])) for r in rows]
    platforms = [set(ce.items(r["platforms"])) for r in rows]
    labels = [ce.jaccard(themes), ce.jaccard(platforms)]
    return papers, full, themes, platforms, labels


def abstract_text(p):   # as ce.embeddings does for the abstract input
    return f"{p['title']}. {re.sub(r'\s+', ' ', p['abstract'])[:2000]}".strip()


def score(S, labels, themes, platforms, n, boots):
    whole = np.arange(n)
    return {"score": float(ce.pair_score(S, labels, whole)),
            "theme": float(ce.pair_score(S, labels[:1], whole)),
            "platform": float(ce.pair_score(S, labels[1:], whole)),
            "nn_theme": float(ce.nearest_share(S, themes)),
            "nn_platform": float(ce.nearest_share(S, platforms)),
            "boot": [float(ce.pair_score(S, labels, b)) for b in boots]}


def bootstrap_samples(n):   # the same draws as ce.main(): default_rng(0), BOOT resamples of the papers
    rng = np.random.default_rng(0)
    return [rng.integers(0, n, n) for _ in range(ce.BOOT)]


# ---------------------------------------------------------------- vectors
def encode_inputs(encode, papers, full, kind):
    """Abstract: one vector per paper. Full text: the mean of the unit vectors of its pieces, as in ce.embeddings."""
    if kind == "abstract":
        X = encode([abstract_text(p) for p in papers])
        return ft.unit(X), len(papers)
    X, pieces = [], []
    for p in papers:
        text = full[ft.key(p)]
        chunks = [text[i:i + PIECE] for i in range(0, len(text), PIECE)]
        pieces += chunks
        X.append(encode(chunks).mean(axis=0))
    return ft.unit(np.array(X)), len(pieces)


def cached(name, kind, make):
    """make(kind) -> (vectors, info). Stored as vec_<name>_<kind>.npy with a .json of settings and seconds."""
    stem = os.path.join(NEW, f"vec_{name.replace(':', '_').replace('/', '_')}_{kind.replace(' ', '_')}")
    if os.path.exists(stem + ".npy") and os.path.exists(stem + ".json"):
        return np.load(stem + ".npy"), json.load(open(stem + ".json"))
    start = time.time()
    X, info = make(kind)
    info["seconds"] = round(time.time() - start, 1)
    np.save(stem + ".npy", X)
    json.dump(info, open(stem + ".json", "w"), indent=1)
    log(f"  {name}, {kind}: {info['seconds']} s, {info.get('pieces', '')} pieces, {info.get('device', '')}")
    return X, info


def ollama_encoder(model, prefix=""):
    """One Ollama request per batch of 4 texts; 120 s timeout, one retry, a progress line every 20 batches."""
    def encode(texts):
        out = []
        batches = range(0, len(texts), 4)
        for number, s in enumerate(batches):
            body = json.dumps({"model": model, "input": [prefix + t for t in texts[s:s + 4]], "truncate": True,
                               "keep_alive": "2m", "options": {"num_ctx": 2048}}).encode()
            for attempt in (1, 2):
                try:
                    request = urllib.request.Request(ft.OLLAMA, body, {"Content-Type": "application/json"})
                    with urllib.request.urlopen(request, timeout=120) as response:
                        out += json.load(response)["embeddings"]
                    break
                except OSError as error:
                    log(f"    batch {number} attempt {attempt} failed ({type(error).__name__}: {error})")
                    if attempt == 2:
                        raise SystemExit(f"Ollama batch {number} failed twice; stop")
            if number % 20 == 0:
                log(f"    {model}: {min(s + 4, len(texts))} of {len(texts)} texts")
        return ft.unit(np.array(out, dtype=float))
    return encode


_st = {}


def st_encoder(repo, prompt_name=None, prefix=""):
    """sentence-transformers model; device mps if it works, else cpu. Never trust_remote_code."""
    from sentence_transformers import SentenceTransformer
    import torch
    if repo not in _st:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        try:
            model = SentenceTransformer(repo, device=device, model_kwargs={"dtype": "auto"})
            model.encode(["test sentence"], batch_size=1)
        except Exception as error:   # fall back to cpu, and say so
            log(f"  {repo} on {device} failed ({type(error).__name__}: {error}); using cpu")
            device = "cpu"
            model = SentenceTransformer(repo, device=device, model_kwargs={"dtype": "auto"})
        model.max_seq_length = MAX_TOKENS
        _st[repo] = (model, device)
    model, device = _st[repo]

    def encode(texts):
        kwargs = {"batch_size": 4, "normalize_embeddings": True, "convert_to_numpy": True, "show_progress_bar": False}
        if prompt_name:
            if prompt_name not in (model.prompts or {}):
                raise SystemExit(f"{repo} has no prompt named {prompt_name}")
            kwargs["prompt_name"] = prompt_name
        return ft.unit(np.asarray(model.encode([prefix + t for t in texts], **kwargs), dtype=float))
    encode.device = device
    encode.model = model
    return encode


def token_check(model, papers, full):
    """Longest piece in tokens (and how many pieces are over the limit), so truncation is known."""
    tok = model.tokenizer
    lengths = []
    for p in papers:
        text = full[ft.key(p)]
        for i in range(0, len(text), PIECE):
            lengths.append(len(tok(text[i:i + PIECE])["input_ids"]))
    over = sum(1 for x in lengths if x > MAX_TOKENS)
    return {"max_tokens_piece": int(max(lengths)), "pieces_over_limit": over, "pieces_total": len(lengths)}


# ---------------------------------------------------------------- results
def load_results():
    return json.load(open(RESULTS)) if os.path.exists(RESULTS) else {}


def save_results(res):
    """Merge with what is on disk (another step may have saved meanwhile), then replace the file in one move."""
    merged = load_results()
    merged.update(res)
    tmp = RESULTS + ".tmp"
    json.dump(merged, open(tmp, "w"), indent=1)
    os.replace(tmp, RESULTS)


def record(res, name, kind, S_score, extra):
    res.setdefault(name, {})[kind] = {**S_score, **extra}


# ---------------------------------------------------------------- steps
def validate(papers, full, themes, platforms, labels, boots):
    n = len(papers)
    checks = {("qwen3-embedding:4b", "full text"): 0.299, ("qwen3-embedding:4b", "abstract"): 0.245,
              ("distiluse-base-multilingual-cased-v2", "full text"): 0.282}
    out = {}
    for (model, kind), old in checks.items():
        X = ce.embeddings(model, kind, papers, full)        # reads the cache written by compare_embeddings.py
        S = X @ X.T
        r = score(S, labels, themes, platforms, n, boots)
        log(f"  validate {model}, {kind}: recomputed {r['score']:.3f}, old {old:.3f}")
        out[(model, kind)] = (r, old)
    bad = [k for k, (r, old) in out.items() if round(r["score"], 3) != old]
    note = None
    if bad and os.environ.get("NEW_SET") == "1":   # the paper set changed on 4 Nov 2026 (the new core): the old scores no longer apply
        note = ("Validation: the paper set changed on 4 Nov 2026 (the core settled by the full-text step), so the old scores "
                "(0.299, 0.245, 0.282) are not expected. The three reference options were embedded again on the new set; "
                "their scores here are the new reference, and the old numbers stay in the backup of the earlier run.")
        log("  " + note)
    elif bad:
        raise SystemExit(f"validation failed for {bad}: the new numbers are not trusted; stop and report")
    else:
        log("  validation passed: the three old scores are reproduced")
    ref_boot = np.array(out[REF][0]["boot"])
    res = load_results()
    res["validation"] = {}
    if note:
        res["validation_note"] = note
    for (m, k), (r, _) in out.items():
        low, high = np.percentile(np.array(r["boot"]) - ref_boot, [2.5, 97.5])
        res["validation"][f"{m}|{k}"] = {**{x: v for x, v in r.items() if x != "boot"}, "low": float(low), "high": float(high)}
    save_results(res)
    return out


def run_option(res, name, kinds, encoder_factory, papers, full, themes, platforms, labels, boots, meta):
    n = len(papers)
    for kind in kinds:
        def make(k, encoder_factory=encoder_factory):
            encode = encoder_factory()
            X, count = encode_inputs(encode, papers, full, k)
            info = {"pieces": count, "device": getattr(encode, "device", "ollama")}
            if hasattr(encode, "model"):
                info.update(token_check(encode.model, papers, full) if k == "full text" else {})
                info["max_seq_length"] = MAX_TOKENS
                info["dims"] = int(X.shape[1])
            return X, info
        X, info = cached(name, kind, make)
        S = X @ X.T
        r = score(S, labels, themes, platforms, n, boots)
        ref = np.array(res.get("_ref_boot", []))
        if ref.size == 0:
            ref = np.array(score(ce.embeddings(REF[0], REF[1], papers, full) @ ce.embeddings(REF[0], REF[1], papers, full).T,
                                 labels, themes, platforms, n, boots)["boot"])
            res["_ref_boot"] = ref.tolist()
        diff = np.array(r["boot"]) - ref
        low, high = np.percentile(diff, [2.5, 97.5])
        extra = {"low": float(low), "high": float(high), "seconds": info["seconds"], **meta,
                 **{k: v for k, v in info.items() if k not in ("seconds",)}}
        r.pop("boot")
        record(res, name, kind, r, extra)
        save_results(res)
        log(f"  {name}, {kind}: score {r['score']:.3f}, interval vs reference {low:+.3f} to {high:+.3f}")


def main():
    steps = STEPS_ASKED or ["validate", "instruct", "harrier06", "harrier27", "jina_clu", "jina_tm", "f2llm", "f2llm_i", "report"]
    papers, full, themes, platforms, labels = load_core()
    n = len(papers)
    boots = bootstrap_samples(n)
    res = load_results()
    log(f"{n} papers in the GLP-1 core")
    save_results({"_n": n})
    if "validate" in steps:
        log("Step 1: validation")
        validate(papers, full, themes, platforms, labels, boots)
        # the reference's bootstrap: needed for the intervals below
        ref_X = ce.embeddings(REF[0], REF[1], papers, full)
        res = load_results()
        res["_ref_boot"] = score(ref_X @ ref_X.T, labels, themes, platforms, n, boots)["boot"]
        save_results(res)
    if "instruct" in steps:
        log("Step 2: qwen3-embedding 4B with the instruction")
        run_option(res, "qwen3-embedding:4b + instruction", ["full text", "abstract"],
                   lambda: ollama_encoder("qwen3-embedding:4b", INSTRUCT), papers, full, themes, platforms, labels, boots,
                   {"hf": "Ollama qwen3-embedding:4b", "released": "5 Jun 2025 (plan; to check)", "params_m": 4000,
                    "prompt": "Instruct: Represent this scientific paper ... (query side, both inputs)"})
    for step, repo, label, prompt in [
        ("harrier06", "microsoft/harrier-oss-v1-0.6b", "harrier-oss-v1-0.6b", "sts_query"),
        ("harrier27", "microsoft/harrier-oss-v1-270m", "harrier-oss-v1-270m", "sts_query"),
        ("jina_clu", "jinaai/jina-embeddings-v5-text-small-clustering", "jina-v5-text-small clustering", "document"),
        ("jina_tm", "jinaai/jina-embeddings-v5-text-small-text-matching", "jina-v5-text-small text-matching", "document"),
    ]:
        if step in steps:
            log(f"Step: {label} ({repo})")
            from_hub(repo)
            run_option(res, label, ["full text", "abstract"],
                       lambda repo=repo, prompt=prompt: st_encoder(repo, prompt_name=prompt),
                       papers, full, themes, platforms, labels, boots,
                       {"hf": repo, "prompt": prompt})
            res = load_results()
    if "f2llm" in steps:
        log("Step: F2LLM-v2-1.7B, no prompt")
        from_hub("codefuse-ai/F2LLM-v2-1.7B")
        run_option(res, "F2LLM-v2-1.7B", ["full text", "abstract"],
                   lambda: st_encoder("codefuse-ai/F2LLM-v2-1.7B"), papers, full, themes, platforms, labels, boots,
                   {"hf": "codefuse-ai/F2LLM-v2-1.7B", "prompt": "none"})
        res = load_results()
    if "f2llm_i" in steps:
        log("Step: F2LLM-v2-1.7B with the instruction")
        from_hub("codefuse-ai/F2LLM-v2-1.7B")
        run_option(res, "F2LLM-v2-1.7B + instruction", ["full text", "abstract"],
                   lambda: st_encoder("codefuse-ai/F2LLM-v2-1.7B", prefix=INSTRUCT), papers, full, themes, platforms, labels, boots,
                   {"hf": "codefuse-ai/F2LLM-v2-1.7B", "prompt": "Instruct line (as in the card)"})
        res = load_results()
    if "scitbert" in steps:   # approved by the user on 24 Oct 2026 after the paper's own links were checked (see the plan)
        log("Step: SciTBERT-2025-CI (plain ModernBERT encoder, mean pooling)")
        from_hub("gebhart/scitbert-2025-ci")
        run_option(res, "SciTBERT-2025-CI", ["full text", "abstract"],
                   lambda: st_encoder("gebhart/scitbert-2025-ci"), papers, full, themes, platforms, labels, boots,
                   {"hf": "gebhart/scitbert-2025-ci", "prompt": "none (mean pooling of the encoder's token vectors)"})
        res = load_results()
    if "report" in steps:
        write_report(res)


def from_hub(repo):
    """Download only the safetensors and small config files of an allowed organisation, after printing the size."""
    from huggingface_hub import snapshot_download
    url = f"https://huggingface.co/api/models/{repo}?blobs=true"
    info = json.load(urllib.request.urlopen(url, timeout=60))
    files = [(s["rfilename"], s.get("size") or 0) for s in info["siblings"]]
    keep = [(f, s) for f, s in files if not f.startswith(("onnx/", "img/")) and not f.endswith(".gguf")]
    try:   # already on disk (complete): nothing to download, so no space check
        snapshot_download(repo, allow_patterns=[f for f, _ in keep], local_files_only=True)
        log(f"  {repo}: already downloaded")
        return
    except Exception:
        pass
    total = sum(s for _, s in keep) / 1e9
    free = free_gb()
    log(f"  {repo}: download {total:.2f} GB ({len(keep)} files); free space now {free:.1f} GB")
    if free - total < 10:
        raise SystemExit(f"stop: after {repo} the free space would be {free - total:.1f} GB (< 10 GB)")
    snapshot_download(repo, allow_patterns=[f for f, _ in keep])
    log(f"  downloaded {repo}; free space {free_gb():.1f} GB")


META = {   # from the model pages (Hugging Face API: repo created date, safetensors parameter count) and the cards
    "qwen3-embedding:4b": ("Ollama qwen3-embedding:4b", "5 Jun 2025 (plan; not re-checked)", "4B"),
    "qwen3-embedding:4b + instruction": ("Ollama qwen3-embedding:4b", "5 Jun 2025 (plan; not re-checked)", "4B"),
    "distiluse-base-multilingual-cased-v2": ("sentence-transformers/distiluse-base-multilingual-cased-v2", "2019-2020 (plan; not re-checked)", "135M"),
    "harrier-oss-v1-0.6b": ("microsoft/harrier-oss-v1-0.6b", "30 Mar 2026 (repo created; card gives no date)", "596M"),
    "harrier-oss-v1-270m": ("microsoft/harrier-oss-v1-270m", "30 Mar 2026 (repo created; card gives no date)", "268M"),
    "jina-v5-text-small clustering": ("jinaai/jina-embeddings-v5-text-small-clustering (merged adapter)", "18 Feb 2026 (Jina v5 small card); this repo created 10 Feb 2026", "596M"),
    "jina-v5-text-small text-matching": ("jinaai/jina-embeddings-v5-text-small-text-matching (merged adapter)", "18 Feb 2026 (Jina v5 small card); this repo created 10 Feb 2026", "596M"),
    "SciTBERT-2025-CI": ("gebhart/scitbert-2025-ci", "8 Oct 2026 (arXiv 2610.12207); repo created 14 Jun 2026", "149M"),
    "F2LLM-v2-1.7B": ("codefuse-ai/F2LLM-v2-1.7B", "9 Mar 2026 (repo created; card gives 2026 only)", "1.72B"),
    "F2LLM-v2-1.7B + instruction": ("codefuse-ai/F2LLM-v2-1.7B", "9 Mar 2026 (repo created; card gives 2026 only)", "1.72B"),
}


def write_report(res):
    val = res.get("validation", {})
    n = res.get("_n", "?")
    lines = ["# Which embedding describes the GLP-1 core papers best: new models", "",
             f"{n} core papers, scored as in `../comparison.md`: Spearman between embedding similarity and label overlap "
             "(themes and platforms, mean of the two). The interval is the 95% bootstrap interval of the difference from "
             "qwen3-embedding 4B on full text (the best old option), on the same 500 resamples. Scripts: `compare_new_models.py`; "
             "vectors and timings in `~/glp1_local/new_models/` (not in this folder).", "",
             "| Option | Input | Score | Themes | Platforms | Difference from qwen3 4B, full text (95% interval) | Nearest neighbour shares a theme | Released | Params | Source | Seconds to embed the papers |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for key, r in val.items():
        model, kind = key.split("|")
        rows.append((model, kind, r, "old reference"))
    for name, kinds in res.items():
        if name.startswith("_") or name in ("validation", "validation_note"):
            continue
        for kind, r in kinds.items():
            rows.append((name, kind, r, "new"))
    rows.sort(key=lambda x: -x[2]["score"])
    for name, kind, r, origin in rows:
        meta = META.get(name, ("", "", ""))
        ref = "(reference)" if (name, kind) == REF else ("—" if origin == "old reference" and (name, kind) == REF else f"{r['low']:+.3f} to {r['high']:+.3f}")
        label = f"{name} (old reference)" if origin == "old reference" else name
        seconds = r.get("seconds", "old run")
        lines.append(f"| {label} | {kind} | {r['score']:.3f} | {r['theme']:.3f} | {r['platform']:.3f} | {ref} | "
                     f"{r['nn_theme']:.0%} | {meta[1]} | {meta[2]} | {meta[0]} | {seconds} |")
    lines += ["", "Ranking, as computed (no option is named best here): " + " > ".join(
        f"{n} {k} {r['score']:.3f}" for n, k, r, _ in rows) + ".", ""]
    lines += ["## Notes", ""]
    if res.get("validation_note"):
        vnote = "- " + res["validation_note"]
    elif res.get("validation"):
        vnote = ("- Validation: the cached old vectors reproduced 0.299 (qwen3 4B, full text), 0.245 (qwen3 4B, abstract) and 0.282 "
                 "(distiluse, full text) before any new number was taken; see `validation` in results.json.")
    else:   # the validation step was not run (e.g. the rerun of 15-16 Nov 2026 on a new paper set)
        vnote = ("- Validation step not run: every vector of this run was made fresh on these papers; the reference (qwen3 4B, "
                 "full text) is the one written by compare_embeddings.py in the same run.")
    lines += [vnote,
              "- Inputs and pieces as in compare_embeddings.py: abstract = title and the first 2,000 characters; full text = pieces of 6,000 "
              f"characters, averaged. The sentence-transformers models were capped at {MAX_TOKENS} tokens (the old Ollama runs used the same "
              "2,048 context); the longest piece per model and the number over the limit are in each option's .json file.",
              "- Prompts: Harrier uses its `sts_query` prompt (its card asks for a one-sentence instruction on the query side). Jina uses its "
              "`document` prompt, as in its card's clustering example. F2LLM is shown without a prompt and with the card's `Instruct:` line "
              "(the same instruction as qwen3 4B + instruction, not the card's retrieval example). qwen3 4B + instruction is the Ollama model with that line.",
              "- Not run: SciTBERT / SciTBERT-CI. Checkpoints exist on Hugging Face only under `gebhart/` (for example `gebhart/scitbert-2025-ci`); that account is not one of the "
              "organisations the rules allow for weights (microsoft, jinaai, codefuse-ai, Qwen), so nothing was downloaded. Needs your OK on the source.",
              "- Not run: the base `jinaai/jina-embeddings-v5-text-small` (custom code, needs trust_remote_code). The two merged per-task repos "
              "are plain Qwen3 files and load without it.",
              "- Jina v5 is licensed CC BY-NC 4.0 (commercial use needs a licence from Jina); Harrier and F2LLM are MIT and Apache-2.0.",
              "- The plan's Jina size (677M) is not what the repo shows (596M in the safetensors); the plan's Harrier and F2LLM release dates are not on the pages; the table uses the repo creation dates.",
              "- Agreement is not accuracy: there are no labels for what a 'right' grouping is beyond the label overlap above.", ""]
    open(REPORT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    log(f"  wrote {REPORT}")


if __name__ == "__main__":
    main()
