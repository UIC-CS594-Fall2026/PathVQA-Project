
import glob

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config
from search_utils import exact_top_n, recall, build_hnsw, search_hnsw, build_ivf, search_ivf, latency_us

K = config.K_GT
N_LATENCY = 300
TARGET = 0.95

HNSW_M = [8, 16, 32]
HNSW_EF = [10, 16, 32, 64, 128, 256]


def ivf_settings(n):
    root = int(np.sqrt(n))
    for nlist in [root // 2, root, root * 2]:
        nprobe = 1
        while nprobe <= nlist // 4:
            yield nlist, nprobe
            nprobe *= 2


def load_vectors():
    files = sorted(glob.glob(f"{config.LARGE_DIR}/chunk_*.npy"))
    X = np.concatenate([np.load(f) for f in files]).astype(np.float32)
    rng = np.random.default_rng(config.RANDOM_SEED)
    order = rng.permutation(len(X))
    Q = X[order[:config.SCALING_N_QUERIES]]
    X = X[order[config.SCALING_N_QUERIES:]]
    return X, Q


def sweep(X, Q):
    gt_ids, gt_sims = exact_top_n(Q, X, K)
    rows = [{"index": "exact", "setting": "", "recall": 1.0,
             "latency_us": latency_us(lambda q: exact_top_n(q, X, K), Q[:N_LATENCY]),
             "build_s": 0.0, "size_mb": X.nbytes / 2**20}]

    for M in HNSW_M:
        index, build_s, size = build_hnsw(X, M, 100)
        for ef in HNSW_EF:
            ids, sims = search_hnsw(index, Q, K, ef)
            rows.append({"index": "HNSW", "setting": f"M={M}, ef={ef}",
                         "recall": recall(ids, sims, gt_ids, gt_sims)[1],
                         "latency_us": latency_us(lambda q: index.knn_query(q, k=K), Q[:N_LATENCY]),
                         "build_s": build_s, "size_mb": size / 2**20})
        print(f"    HNSW M={M} done")

    built = {}
    for nlist, nprobe in ivf_settings(len(X)):
        if nlist not in built:
            built[nlist] = build_ivf(X, nlist)
        index, build_s, size = built[nlist]
        ids, sims = search_ivf(index, Q, K, nprobe)
        rows.append({"index": "IVF", "setting": f"nlist={nlist}, nprobe={nprobe}",
                     "recall": recall(ids, sims, gt_ids, gt_sims)[1],
                     "latency_us": latency_us(lambda q: index.search(q, K), Q[:N_LATENCY]),
                     "build_s": build_s, "size_mb": size / 2**20})
    print("    IVF done")
    return pd.DataFrame(rows)


def fastest_at_target(df):
    out = []
    for name, g in df.groupby("index"):
        ok = g[g.recall >= TARGET]
        if len(ok):
            out.append(ok.sort_values("latency_us").iloc[0])
    return pd.DataFrame(out)


def plot(summary):
    colors = {"exact": "#888888", "HNSW": "#2a78d6", "IVF": "#eb6834"}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name, g in summary.groupby("index"):
        g = g.sort_values("db_size")
        ax.plot(g.db_size, g.latency_us, "-o", lw=2, color=colors[name], label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("database size (vectors)")
    ax.set_ylabel(f"time per query (µs) at recall@10 ≥ {TARGET}")
    ax.set_title("Query time vs database size", fontsize=11)
    ax.grid(alpha=0.25)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(f"{config.OUTPUT_DIR}/scaling_plot.png", dpi=150)


def run():
    X_all, Q = load_vectors()
    print(f"{len(X_all)} database vectors, {len(Q)} queries")

    best = []
    for size in config.SCALING_SIZES:
        n = len(X_all) if size is None else min(size, len(X_all))
        print(f"  size {n}")
        df = sweep(X_all[:n], Q)
        df.to_csv(f"{config.OUTPUT_DIR}/index_sweep_{n}.csv", index=False)
        b = fastest_at_target(df)
        b["db_size"] = n
        best.append(b)

    summary = pd.concat(best, ignore_index=True)[["db_size", "index", "setting", "recall",
                                                 "latency_us", "build_s", "size_mb"]]
    summary.to_csv(f"{config.OUTPUT_DIR}/scaling_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    plot(summary)