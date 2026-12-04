import re
import json
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import chromadb

import config
from search_utils import exact_top_n, recall, chroma_search, rrf_fuse

KS = [1, 3, 5, 10]  
K_MAX = 10


# ---------------- Build the database ----------------

def make_collection(client, name, hnsw):
    """Create an empty collection (deleting any old one with the same name)."""
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    return client.create_collection(name=name, configuration={"hnsw": {
        "space": "cosine",
        "max_neighbors": hnsw["M"],                     # = M in hnswlib
        "ef_construction": hnsw["ef_construction"],
        "ef_search": hnsw["ef"]}})


def fill(collection, vectors, entries, batch_size=500):
    """Add vectors with their IDs and the facts caption stored alongside (metadata)."""
    for s in range(0, len(entries), batch_size):
        batch = entries[s:s + batch_size]
        collection.add(ids=[e["id"] for e in batch],
                       embeddings=vectors[s:s + batch_size].tolist(),
                       metadatas=[{"facts": e["facts"]} for e in batch])


# ---------------- Retrieval Metrics ----------------

def contains_phrase(text, phrase):
    """True if `phrase` appears in `text` as whole words ('cell' does not match inside 'cells')."""
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text) is not None


def retrieval_metrics(rankings, answers, total_relevant, facts):
    """
    For each query: look at its top-10 retrieved images and mark each relevant or not. Then:
      Hit@k  = was at least one of the top k relevant?
      P@k    = what share of the top k was relevant? (precision)
      R@k    = what share of ALL relevant train images is in the top k? (recall)
      MRR@10 = 1 / position of the first relevant result (0 if none in top 10)
    """
    m = defaultdict(list)
    for ranking, ans, total in zip(rankings, answers, total_relevant):
        rel = [contains_phrase(facts[i], ans) for i in ranking[:K_MAX]]
        for k in KS:
            m[f"Hit@{k}"].append(any(rel[:k]))
            m[f"P@{k}"].append(sum(rel[:k]) / k)
            m[f"R@{k}"].append(sum(rel[:k]) / total)
        m["MRR@10"].append(next((1 / pos for pos, r in enumerate(rel, 1) if r), 0.0))
    return {name: float(np.mean(values)) for name, values in m.items()}


def random_baseline(total_relevant, n_images):
    """
    Expected scores if we picked images at random (worked out with probability, no sampling).
    p = chance that one random image is relevant = (# relevant images) / (# all images).
    """
    p = np.asarray(total_relevant) / n_images
    out = {}
    for k in KS:
        out[f"Hit@{k}"] = float(np.mean(1 - (1 - p) ** k))     # 1 - chance that all k miss
        out[f"P@{k}"] = float(p.mean())
        out[f"R@{k}"] = k / n_images
    # chance the first hit is at position r = p * (1-p)^(r-1); MRR adds 1/r times that chance
    out["MRR@10"] = float(np.mean([sum((1 / r) * pi * (1 - pi) ** (r - 1) for r in range(1, K_MAX + 1))
                                   for pi in p]))
    return out


def run():
    """Step 4: build the Chroma database and measure how well each retrieval method finds relevant images."""
    # Load earlier results
    emb = np.load(f"{config.DATA_DIR}/embeddings.npz")
    with open(f"{config.DATA_DIR}/train_entries.pkl", "rb") as f:
        train_entries = pickle.load(f)
    qdf = pd.read_csv(f"{config.DATA_DIR}/test_questions_final.csv", keep_default_na=False)
    with open(f"{config.OUTPUT_DIR}/hnsw_downstream_settings.json") as f:
        high = json.load(f)["high"]

    X_img, X_txt = emb["train_img"], emb["train_txt"]
    Q_img, Q_txt = emb["test_img"], emb["test_q"]
    id_to_row = {e["id"]: i for i, e in enumerate(train_entries)}
    facts = [e["facts"] for e in train_entries]
    depth = config.FUSION_DEPTH

    # ---- Build Chroma ----
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    col_img = make_collection(client, "train_images", high)
    col_txt = make_collection(client, "train_captions", high)
    fill(col_img, X_img, train_entries)
    fill(col_txt, X_txt, train_entries)
    print(f"Chroma {chromadb.__version__}: {col_img.count()} image vectors, {col_txt.count()} caption vectors")
    print(f"HNSW setting: M={high['M']}, ef_construction={high['ef_construction']}, ef={high['ef']}")

    
    for name, col, Q, X in [("image", col_img, Q_img, X_img), ("text", col_txt, Q_txt, X_txt)]:
        rows, sims = chroma_search(col, Q, depth, id_to_row)
        ex_rows, ex_sims = exact_top_n(Q, X, depth)
        print(f"  Chroma vs exact, {name} recall@{depth}: {recall(rows, sims, ex_rows, ex_sims)[1]:.4f}")

    # ---- Retrieval Evaluation ----
    ret_q = qdf[qdf.qtype == "open"].reset_index(drop=True)

    
    total = {a: sum(contains_phrase(f, a) for f in facts) for a in ret_q.answer.unique()}
    ret_q["total_relevant"] = ret_q.answer.map(total)
    n_open = len(ret_q)
    ret_q = ret_q[ret_q.total_relevant > 0].reset_index(drop=True)
    print(f"\nOpen-ended questions: {n_open} | answer found in no train image (removed): {n_open - len(ret_q)}")

    q_img = Q_img[ret_q.test_idx.values]       # the test image of each question
    q_txt = Q_txt[ret_q.q_emb_idx.values]      # the question's own vector
    img_rank, _ = chroma_search(col_img, q_img, depth, id_to_row)
    txt_rank, _ = chroma_search(col_txt, q_txt, depth, id_to_row)
    cross_rank, _ = chroma_search(col_txt, q_img, depth, id_to_row)
    rankings = {"image": img_rank.tolist(),
                "text": txt_rank.tolist(),
                "hybrid": [rrf_fuse(a, b)[:depth] for a, b in zip(img_rank.tolist(), txt_rank.tolist())],
                "image→text": cross_rank.tolist()}

    # Results for all questions, and split into generic vs descriptive
    groups = {"all": np.ones(len(ret_q), dtype=bool),
              "generic": ret_q.generic.values.astype(bool),
              "descriptive": ~ret_q.generic.values.astype(bool)}
    for group, mask in groups.items():
        sub = ret_q[mask]
        table = {method: retrieval_metrics([r for r, keep in zip(rk, mask) if keep],
                                           sub.answer, sub.total_relevant, facts)
                 for method, rk in rankings.items()}
        table["random"] = random_baseline(sub.total_relevant, len(train_entries))
        table = pd.DataFrame(table).T
        table.to_csv(f"{config.OUTPUT_DIR}/retrieval_{group}.csv")
        print(f"\n=== {group.upper()} (n={len(sub)}) ===")
        print(table[["Hit@1", "Hit@5", "Hit@10", "P@5", "R@10", "MRR@10"]].round(3).to_string())

    
    generic_lists = {tuple(r[:10]) for r, g in zip(rankings["text"], groups["generic"]) if g}
    print(f"\nGeneric questions: {groups['generic'].sum()} | different text top-10 lists among them: "
          f"{len(generic_lists)}")