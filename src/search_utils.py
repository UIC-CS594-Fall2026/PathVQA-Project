import os
import time
from collections import defaultdict

import numpy as np
import hnswlib
import faiss

import config


# ---------------- Exact Search  ----------------

def exact_top_n(Q, X, n):
    sims = Q @ X.T
    top = np.argpartition(-sims, n, axis=1)[:, :n]        # the n best, in no particular order
    top_sims = np.take_along_axis(sims, top, axis=1)
    order = np.argsort(-top_sims, axis=1)                  # now sort those n
    return np.take_along_axis(top, order, axis=1), np.take_along_axis(top_sims, order, axis=1)


# ---------------- Recall ----------------

def recall(found_ids, found_sims, exact_ids, exact_sims):
    k = exact_ids.shape[1]
    strict = (found_ids[:, :, None] == exact_ids[:, None, :]).any(2).sum(1) / k
    tie = np.minimum((found_sims >= exact_sims[:, -1:] - 1e-6).sum(1), k) / k
    return strict.mean(), tie.mean()


# ---------------- HNSW (graph index, hnswlib) ----------------

def build_hnsw(X, M, ef_construction, seed=0):
    index = hnswlib.Index(space="cosine", dim=X.shape[1])
    index.set_num_threads(1)                               
    t0 = time.perf_counter()
    index.init_index(max_elements=len(X), ef_construction=ef_construction, M=M, random_seed=seed)
    index.add_items(X, np.arange(len(X)))
    build_s = time.perf_counter() - t0
    path = f"/tmp/hnsw_{M}_{ef_construction}_{seed}.bin"   
    index.save_index(path)
    size = os.path.getsize(path)
    os.remove(path)
    return index, build_s, size


def search_hnsw(index, Q, k, ef):
    index.set_ef(ef)
    ids, dists = index.knn_query(Q, k=k)
    return ids, 1 - dists                                  


# ---------------- IVF (cluster index, FAISS) ----------------

def build_ivf(X, nlist, seed=0):
    faiss.omp_set_num_threads(1)
    d = X.shape[1]
    quantizer = faiss.IndexFlatIP(d)                      
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    index.cp.seed = seed
    t0 = time.perf_counter()
    index.train(X)                                         
    index.add(X)                                           
    build_s = time.perf_counter() - t0
    size = faiss.serialize_index(index).nbytes
    return index, build_s, size


def search_ivf(index, Q, k, nprobe):
    index.nprobe = nprobe
    sims, ids = index.search(Q, k)                       
    return ids, sims


# ---------------- Timing ----------------

def latency_us(search_one, Q, reps=3):
    """Average microseconds per query, sending queries one at a time (best of `reps` runs)."""
    best = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        for q in Q:
            search_one(q[None, :])
        best = min(best, (time.perf_counter() - t0) / len(Q))
    return best * 1e6


# ---------------- Hybrid fusion ----------------

def rrf_fuse(*rankings, k=config.RRF_K):
    """
    Reciprocal Rank Fusion: merge several ranked lists into one.
    Each item scores 1 / (k + rank) in every list it appears in; highest total wins.
    An item ranked well in BOTH the image list and the text list rises to the top.
    """
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return [item for item, _ in sorted(scores.items(), key=lambda x: -x[1])]


# ---------------- Chroma ----------------

def chroma_search(collection, Q, n, id_to_row, chunk=256):
    rows, dists = [], []
    for s in range(0, len(Q), chunk):                     
        r = collection.query(query_embeddings=Q[s:s + chunk].tolist(), n_results=n, include=["distances"])
        rows += [[id_to_row[i] for i in ids] for ids in r["ids"]]
        dists += r["distances"]
    return np.array(rows), 1 - np.array(dists)             