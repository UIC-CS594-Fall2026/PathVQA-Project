import json
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import config
from search_utils import (exact_top_n, recall, build_hnsw, search_hnsw,
                          build_ivf, search_ivf, latency_us, rrf_fuse)

K = config.K_GT
SEEDS = [0, 1, 2]   
N_LATENCY = 300     

# HNSW settings
HNSW_M = [2, 4, 8, 16, 32]
HNSW_EF_CONSTRUCTION = [10, 100]
HNSW_EF_SEARCH = [10, 12, 16, 24, 32, 64, 128, 256]

# IVF settings 
IVF_NLIST = [16, 32, 64, 128]
IVF_NPROBE = [1, 2, 4, 8, 16, 32, 64]


def hybrid_top_k(img_ids, txt_ids, pair_img, pair_txt, k=config.TOP_K):
    """For every test question: fuse its image ranking and its question ranking, keep the top k."""
    return [rrf_fuse(img_ids[i].tolist(), txt_ids[j].tolist())[:k] for i, j in zip(pair_img, pair_txt)]


def overlap(lists_a, lists_b, k=config.TOP_K):
    """Average share of items two sets of top-k lists have in common."""
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(lists_a, lists_b)]))


def plot_tradeoff(agg, exact_lat):
    """Recall@10 vs query time: HNSW (blue shades, one line per M) and IVF (orange shades, one per nlist)."""
    hnsw_colors = dict(zip(HNSW_M, ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]))
    ivf_colors = dict(zip(IVF_NLIST, ["#f6a98a", "#f08a5e", "#eb6834", "#b84a1f"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, modality in zip(axes, ["image", "text"]):
        a = agg[agg.modality == modality]
        for M in HNSW_M:   # only ef_construction=100 here, to keep the plot readable (all rows are in the CSV)
            g = a[(a["index"] == "HNSW") & (a.M == M) & (a.ef_construction == 100)].sort_values("latency_us")
            ax.plot(g.latency_us, g.recall_tie, "-o", lw=2, ms=4, color=hnsw_colors[M], label=f"HNSW M={M}")
        for nlist in IVF_NLIST:
            g = a[(a["index"] == "IVF") & (a.nlist == nlist)].sort_values("latency_us")
            ax.plot(g.latency_us, g.recall_tie, "-s", lw=2, ms=4, color=ivf_colors[nlist], label=f"IVF nlist={nlist}")
        ax.axvline(exact_lat[modality], color="#888888", lw=1, ls=":", label="exact (brute force)")
        ax.set_xscale("log")
        ax.set_xlabel("time per query (µs, single thread, log scale)")
        ax.set_title(f"{modality} queries", fontsize=11)
        ax.grid(alpha=0.25)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("recall@10 (tie-aware)")
    axes[1].legend(fontsize=7, ncol=2, loc="lower right", frameon=False)
    fig.suptitle("Recall vs speed: HNSW vs IVF", fontsize=12)
    plt.tight_layout()
    plt.savefig(f"{config.OUTPUT_DIR}/index_recall_latency.png", dpi=150)


def run():
    """Step 3: compare HNSW and IVF against exact search, and pick HNSW settings for generation."""
    # Load Step 2 results
    emb = np.load(f"{config.DATA_DIR}/embeddings.npz")
    qdf = pd.read_csv(f"{config.DATA_DIR}/test_questions_final.csv")
    with open(f"{config.DATA_DIR}/train_entries.pkl", "rb") as f:
        train_entries = pickle.load(f)

    # Database vectors (X) and query vectors (Q) for each modality
    data = {"image": (emb["train_img"], emb["test_img"]),   # test image  -> train images
            "text":  (emb["train_txt"], emb["test_q"])}     # test question -> train captions
    for m, (X, Q) in data.items():
        print(f"{m}: {len(X)} database vectors, {len(Q)} queries")

    
    shared = sum(c for c in Counter(e["facts"] for e in train_entries).values() if c > 1)
    print(f"Train images whose caption is identical to another image's: {shared} ({shared / len(train_entries):.1%})")

    # ---- 1. Exact ground truth + exact speed ----
    gt, exact_lat = {}, {}
    for m, (X, Q) in data.items():
        gt[m] = exact_top_n(Q, X, K)
        exact_lat[m] = latency_us(lambda q: exact_top_n(q, X, K), Q[:N_LATENCY])
    pd.DataFrame([exact_lat]).to_csv(f"{config.OUTPUT_DIR}/exact_latency.csv", index=False)
    print(f"Exact latency (µs/query): image {exact_lat['image']:.0f} | text {exact_lat['text']:.0f}")

    # ---- 2. The sweep: every index setting, every seed ----
    rows = []
    for m, (X, Q) in data.items():
        gt_ids, gt_sims = gt[m]

        for M in HNSW_M:
            for efc in HNSW_EF_CONSTRUCTION:
                for seed in SEEDS:
                    index, build_s, size = build_hnsw(X, M, efc, seed)
                    for ef in HNSW_EF_SEARCH:
                        row = {"modality": m, "index": "HNSW", "M": M, "ef_construction": efc, "ef": ef,
                               "seed": seed, "build_s": build_s, "size_kb": size / 1024}
                        try:
                            ids, sims = search_hnsw(index, Q, K, ef)
                            row["recall_strict"], row["recall_tie"] = recall(ids, sims, gt_ids, gt_sims)
                            row["latency_us"] = latency_us(lambda q: index.knn_query(q, k=K), Q[:N_LATENCY])
                        except RuntimeError:
                            # very small graphs sometimes cannot return 10 results; skip that setting
                            pass
                        rows.append(row)
            print(f"  {m} HNSW M={M} done")

        for nlist in IVF_NLIST:
            for seed in SEEDS:
                index, build_s, size = build_ivf(X, nlist, seed)
                for nprobe in [p for p in IVF_NPROBE if p <= nlist]:
                    ids, sims = search_ivf(index, Q, K, nprobe)
                    row = {"modality": m, "index": "IVF", "nlist": nlist, "nprobe": nprobe,
                           "seed": seed, "build_s": build_s, "size_kb": size / 1024,
                           "share_scanned": nprobe / nlist}   # roughly what fraction of the data each query reads
                    row["recall_strict"], row["recall_tie"] = recall(ids, sims, gt_ids, gt_sims)
                    row["latency_us"] = latency_us(lambda q: index.search(q, K), Q[:N_LATENCY])
                    rows.append(row)
            print(f"  {m} IVF nlist={nlist} done")

    sweep = pd.DataFrame(rows)
    sweep.to_csv(f"{config.OUTPUT_DIR}/index_sweep.csv", index=False)

    # Average over seeds, then plot
    settings = ["modality", "index", "M", "ef_construction", "ef", "nlist", "nprobe"]
    agg = (sweep.groupby(settings, dropna=False)
                .agg(recall_tie=("recall_tie", "mean"), recall_strict=("recall_strict", "mean"),
                     latency_us=("latency_us", "mean"), build_s=("build_s", "mean"),
                     size_kb=("size_kb", "mean"))
                .reset_index())
    agg.to_csv(f"{config.OUTPUT_DIR}/index_sweep_avg.csv", index=False)
    plot_tradeoff(agg, exact_lat)

    # ---- 3. Pick high / medium / low HNSW settings for the answer-quality test (Step 5) ----
    pair_img, pair_txt = qdf["test_idx"].values, qdf["q_emb_idx"].values
    X_img, Q_img = data["image"]
    X_txt, Q_txt = data["text"]
    exact_hybrid = hybrid_top_k(exact_top_n(Q_img, X_img, config.FUSION_DEPTH)[0],
                                exact_top_n(Q_txt, X_txt, config.FUSION_DEPTH)[0], pair_img, pair_txt)

    grid = []
    for M in [2, 4, 8, 16]:
        for efc in [4, 10, 100]:
            idx_img, _, _ = build_hnsw(X_img, M, efc)
            idx_txt, _, _ = build_hnsw(X_txt, M, efc)
            for ef in [50, 64, 100, 200]:
                try:
                    img_ids, _ = search_hnsw(idx_img, Q_img, config.FUSION_DEPTH, ef)
                    txt_ids, _ = search_hnsw(idx_txt, Q_txt, config.FUSION_DEPTH, ef)
                except RuntimeError:
                    continue
                hyb = hybrid_top_k(img_ids, txt_ids, pair_img, pair_txt)
                grid.append({"M": M, "ef_construction": efc, "ef": ef,
                             "hybrid_overlap_at5": overlap(hyb, exact_hybrid)})
    grid = pd.DataFrame(grid)

    chosen = {}
    for label, target in [("high", 1.0), ("medium", 0.8), ("low", 0.5)]:
        best = grid.iloc[(grid.hybrid_overlap_at5 - target).abs().argsort().iloc[0]]
        chosen[label] = {"M": int(best.M), "ef_construction": int(best.ef_construction),
                         "ef": int(best.ef), "hybrid_overlap_at5": round(float(best.hybrid_overlap_at5), 3)}
    with open(f"{config.OUTPUT_DIR}/hnsw_downstream_settings.json", "w") as f:
        json.dump(chosen, f, indent=2)
    print(json.dumps(chosen, indent=2))
