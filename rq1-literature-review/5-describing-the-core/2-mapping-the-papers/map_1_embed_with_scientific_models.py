# Name in the author's project: RQ1 - Literature review/5_characterization/embed_scientific.py. Copied for the public repository on 15 Dec 2026; not run again after copying.
"""
embed_scientific.py - embeddings from two models trained for scientific papers, for compare_embeddings.py
(both Perplexity reports advised testing them; see ../../Methods Study Guide.md, B2).

  - SPECTER2 (allenai/specter2_base with the "proximity" adapter allenai/specter2, the one its makers
    advise for finding similar papers); Singh et al. (2023), SciRepEval, EMNLP 2023.
  - SciNCL (malteos/scincl); Ostendorff et al. (2022), Neighborhood contrastive learning for scientific
    document representations with citation embeddings, EMNLP 2022.
Both read "title [SEP] abstract" (their documented input), at most 512 tokens, and the paper is the
first token's vector (as documented). Full text: pieces of 2,000 characters (about 500 tokens), each
embedded alone and averaged, as compare_embeddings.py does for the other models.

Runs in its own environment, because the adapters library needs an older transformers than the
sentence-transformers setup of compare_embeddings.py:
  python3 -m venv ~/.venvs/sci_embed && ~/.venvs/sci_embed/bin/pip install adapters torch numpy
Usage (from the review folder, after compare_embeddings.py has written ~/glp1_local/compare/texts.json):
  ~/.venvs/sci_embed/bin/python 5_characterization/embed_scientific.py
Writes ~/glp1_local/compare/emb_<model>_<input>.npy and the paper order, emb_<model>_<input>_keys.json.
Runs on the CPU (the graphics chip is left to Ollama); no sampling, so the vectors are repeatable.
"""
# Local only: models are read from the files already downloaded, nothing is sent over the network (set
# HF_HUB_OFFLINE=0 in the command only when a new model must be downloaded, with the user's yes).
import os as _os
for _name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    _os.environ.setdefault(_name, "1")
import csv, json, os, re, time

import numpy as np
import torch

LOCAL = os.path.expanduser("~/glp1_local/compare")
CORE = "6_citation_analysis/glp1_on_social_media/core.csv"
TABLE = "5_characterization/extraction/extraction.csv"
PIECE = 2000


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def key(row):
    return row["doi"] or row["title"]


def load(name):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("allenai/specter2_base" if name == "specter2" else "malteos/scincl")
    if name == "specter2":
        from adapters import AutoAdapterModel
        model = AutoAdapterModel.from_pretrained("allenai/specter2_base")
        model.load_adapter("allenai/specter2", source="hf", load_as="proximity", set_active=True)
    else:
        from transformers import AutoModel
        model = AutoModel.from_pretrained("malteos/scincl")
    return tokenizer, model.eval()


def encode(tokenizer, model, texts):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 16):
            batch = tokenizer(texts[i:i + 16], padding=True, truncation=True, max_length=512,
                              return_tensors="pt", return_token_type_ids=False)
            out.append(model(**batch).last_hidden_state[:, 0, :].numpy())
    X = np.concatenate(out)
    return X / np.linalg.norm(X, axis=1, keepdims=True)


def main():
    csv.field_size_limit(10**9)
    torch.manual_seed(0)
    table = {r["key"] for r in read_csv(TABLE)}
    abstracts = {key(p): p["abstract"] for p in read_csv("2_clean_and_filter/glp1_on_social_media_papers.csv")}
    papers = [r for r in read_csv(CORE) if key(r) in table]
    full = json.load(open(os.path.join(LOCAL, "texts.json")))
    keys = [key(p) for p in papers]
    for name in ("specter2", "scincl"):
        tokenizer, model = load(name)
        for kind in ("abstract", "full_text"):
            path = os.path.join(LOCAL, f"emb_{name}_{kind}.npy")
            if os.path.exists(path):
                continue
            start = time.time()
            if kind == "abstract":
                X = encode(tokenizer, model, [p["title"] + tokenizer.sep_token + re.sub(r"\s+", " ", abstracts[key(p)])
                                              for p in papers])
            else:
                X = []
                for p in papers:
                    text = full[key(p)]
                    X.append(encode(tokenizer, model, [text[i:i + PIECE] for i in range(0, len(text), PIECE)]).mean(axis=0))
                X = np.array(X)
                X = X / np.linalg.norm(X, axis=1, keepdims=True)
            np.save(path, X)
            json.dump(keys, open(path.replace(".npy", "_keys.json"), "w"))
            print(f"  {name}, {kind}: {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
