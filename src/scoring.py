import os
import json
import string
import pickle
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binomtest

import config
from search_utils import exact_top_n, rrf_fuse
from prepare_data import norm
from retrieval import contains_phrase

CONDITIONS = ["no_context", "image", "text", "hybrid"]
HNSW_RUNS = {"high": "hybrid", "medium": "hybrid_hnsw_medium", "low": "hybrid_hnsw_low",
             "high (rerun)": "hybrid_rerun"}



def normalize_answer(text):
    text = str(text).lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(w for w in text.split() if w not in {"a", "an", "the"})


def token_f1(pred, truth):
    p, t = pred.split(), truth.split()
    common = sum((Counter(p) & Counter(t)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)


def score(pred, truth, qtype):
    p, t = normalize_answer(pred), normalize_answer(truth)
    if qtype == "yes/no":
        acc = float((p.split()[0] if p else "") == t)
        return acc, acc, acc
    return float(p == t), token_f1(p, t), float(bool(t) and contains_phrase(p, t))


def load_synonyms():
    path = os.path.join(config.CONFIG_DIR, "answer_synonyms.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {normalize_answer(k): normalize_answer(v) for k, v in json.load(f).items()}


SYNONYMS = load_synonyms()


def lenient(pred, truth):
    # "lung" for "respiratory" (or the other way round) counts as correct
    p, t = normalize_answer(pred), normalize_answer(truth)
    return float(p == t or SYNONYMS.get(p) == t or SYNONYMS.get(t) == p)


def load_scored(name, n):
    df = pd.read_csv(config.gen_path(f"{name}_n{n}_k{config.TOP_K}.csv"),
                     keep_default_na=False).sort_values("qid").reset_index(drop=True)
    df[["correct", "f1", "contains"]] = [score(p, a, q) for p, a, q in zip(df.pred, df.answer, df.qtype)]
    df["lenient"] = [c if q == "yes/no" else lenient(p, a)
                     for c, p, a, q in zip(df.correct, df.pred, df.answer, df.qtype)]
    return df



def mcnemar_p(a, b):
    a_only = int(((a == 1) & (b == 0)).sum())
    b_only = int(((a == 0) & (b == 1)).sum())
    p = 1.0 if a_only + b_only == 0 else binomtest(a_only, a_only + b_only, 0.5).pvalue
    return p, a_only, b_only


def bootstrap_ci(diffs, n=5000):
    rng = np.random.default_rng(config.RANDOM_SEED)
    diffs = np.asarray(diffs, dtype=float)
    means = rng.choice(diffs, (n, len(diffs)), replace=True).mean(1)
    return np.percentile(means, [2.5, 97.5])


def run():
    sample = pd.read_csv(config.gen_path("sample.csv"), keep_default_na=False)
    n = len(sample)
    with open(config.gen_path("retrieved_ids.pkl"), "rb") as f:
        retrieved = pickle.load(f)
    with open(f"{config.DATA_DIR}/train_entries.pkl", "rb") as f:
        train_entries = pickle.load(f)
    facts = [e["facts"] for e in train_entries]
    is_open = (sample.qtype == "open").values

    results = {c: load_scored(c, n) for c in CONDITIONS}
    allres = pd.concat(results.values(), ignore_index=True)

    s = allres.groupby(["qtype", "condition"])[["correct", "f1", "contains", "lenient"]].mean()
    summary = pd.concat([s.loc["yes/no", ["correct"]].rename(columns={"correct": "yes/no acc"}),
                         s.loc["open"].rename(columns={"correct": "open EM", "f1": "open F1",
                                                       "contains": "open contains",
                                                       "lenient": "open lenient"})], axis=1).reindex(CONDITIONS)
    summary["failed calls"] = [int((results[c].pred == "").sum()) for c in CONDITIONS]
    summary.to_csv(config.gen_path("summary.csv"))
    print("=== Main results ===\n", summary.round(3).to_string())

    by_group = (allres.assign(group=np.where(allres.generic.astype(str) == "True", "generic", "descriptive"))
                .groupby(["group", "qtype", "condition"])["correct"].mean().unstack("condition")[CONDITIONS])
    by_group.to_csv(config.gen_path("by_generic.csv"))
    print("\n=== Accuracy by question group ===\n", by_group.round(3).to_string())
    print("\nQuestions per group:\n", sample.groupby(["generic", "qtype"]).size().unstack().to_string())

    rows = []
    for c in ["image", "text", "hybrid"]:
        found = np.array([any(contains_phrase(facts[i], a) for i in ids)
                          for a, ids in zip(sample.answer, retrieved[c])])[is_open]
        correct = results[c].correct.values[is_open]
        rows.append({"condition": c, "answer in cases (rate)": found.mean(),
                     "EM when found": correct[found].mean() if found.any() else np.nan,
                     "EM when not found": correct[~found].mean()})
    ctx_table = pd.DataFrame(rows).set_index("condition")
    ctx_table.to_csv(config.gen_path("answer_in_context.csv"))
    print("\n=== Open questions: answer present in the 5 retrieved cases? ===\n", ctx_table.round(3).to_string())

    yn = sample[sample.qtype == "yes/no"]
    train_qa = pd.DataFrame([{"q": norm(qa["question"]), "a": norm(qa["answer"])}
                             for e in train_entries for qa in e["qa_pairs"]])
    train_yn = train_qa[train_qa.a.isin(["yes", "no"])]
    majority = train_yn.groupby("q").a.agg(lambda x: x.value_counts().idxmax())
    fallback = train_yn.a.value_counts().idxmax()
    maj_pred = yn.question.map(lambda q: majority.get(norm(q), fallback))
    print(f"\n=== Yes/no baselines (no LLM) ===")
    print(f"always 'yes': {(yn.answer == 'yes').mean():.3f} | "
          f"most common train answer for the same question: {(maj_pred == yn.answer).mean():.3f}")
    for c in CONDITIONS:
        r = results[c][results[c].qtype == "yes/no"]
        print(f"  {c:11s} answers 'yes' {r.pred.map(lambda p: normalize_answer(p).split()[:1] == ['yes']).mean():.3f} of the time")

    rows = []
    for qt in ["yes/no", "open"]:
        m = (sample.qtype == qt).values
        for a, b in [("image", "no_context"), ("hybrid", "no_context"), ("text", "no_context"),
                     ("image", "hybrid"), ("image", "text")]:
            ca, cb = results[a].correct.values[m], results[b].correct.values[m]
            p, a_only, b_only = mcnemar_p(ca, cb)
            lo, hi = bootstrap_ci(ca - cb)
            rows.append({"qtype": qt, "comparison": f"{a} vs {b}", "difference": ca.mean() - cb.mean(),
                         "95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "only A right": a_only,
                         "only B right": b_only, "McNemar p": p})
    sig = pd.DataFrame(rows)
    sig.to_csv(config.gen_path("significance.csv"), index=False)
    print("\n=== Significance ===\n", sig.round(4).to_string(index=False))

    emb = np.load(f"{config.DATA_DIR}/embeddings.npz")
    q_img = emb["test_img"][sample.test_idx.values]
    q_txt = emb["test_q"][sample.q_emb_idx.values]
    exact_hybrid = [rrf_fuse(a.tolist(), b.tolist())[:config.TOP_K]
                    for a, b in zip(exact_top_n(q_img, emb["train_img"], config.FUSION_DEPTH)[0],
                                    exact_top_n(q_txt, emb["train_txt"], config.FUSION_DEPTH)[0])]
    high = results["hybrid"]
    rows = []
    for label, name in HNSW_RUNS.items():
        res = load_scored(name, n)
        ids = retrieved[name]
        row = {"setting": label,
               "overlap with exact top-5": np.mean([len(set(a) & set(b)) / config.TOP_K
                                                    for a, b in zip(ids, exact_hybrid)]),
               "yes/no acc": res.correct[~is_open].mean(),
               "open EM": res.correct[is_open].mean(),
               "open F1": res.f1[is_open].mean()}
        if label != "high":
            row["p vs high (yes/no)"] = mcnemar_p(high.correct.values[~is_open], res.correct.values[~is_open])[0]
            row["p vs high (open)"] = mcnemar_p(high.correct.values[is_open], res.correct.values[is_open])[0]
        rows.append(row)
    hnsw_table = pd.DataFrame(rows).set_index("setting")
    hnsw_table.to_csv(config.gen_path("hnsw_downstream_summary.csv"))
    print("\n=== Does approximate search hurt the answers? ===\n", hnsw_table.round(3).to_string())

    pts = hnsw_table.drop(index="high (rerun)")
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for col, color, marker in [("yes/no acc", "#2a78d6", "o"), ("open EM", "#eb6834", "s")]:
        ax.plot(pts["overlap with exact top-5"], pts[col], "-" + marker, lw=2, ms=6, color=color,
                label=f"hybrid: {col}")
        ax.axhline(summary.loc["no_context", col], color=color, lw=1, ls=":", alpha=0.8,
                   label=f"no context: {col}")
    for label, r in pts.iterrows():
        ax.annotate(label, (r["overlap with exact top-5"], r["yes/no acc"]), fontsize=8,
                    xytext=(4, 6), textcoords="offset points", color="#555555")
    ax.set_xlabel("HNSW search quality (overlap of hybrid top-5 with exact search)")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Answer accuracy vs approximate-search quality", fontsize=11)
    ax.grid(alpha=0.25)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(config.gen_path("hnsw_downstream.png"), dpi=150)