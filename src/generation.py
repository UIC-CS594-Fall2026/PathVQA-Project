import os
import json
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import chromadb
from openai import OpenAI

import config
from search_utils import chroma_search, build_hnsw, search_hnsw, rrf_fuse

K = config.TOP_K
MAX_QA_PER_CASE = 20

SYSTEM_PROMPT = """You are a pathology assistant answering a question about a pathology image.
You cannot see the image. You may be given reference cases: question-answer pairs from OTHER pathology images that were retrieved as similar. Use them as evidence when relevant; they do not describe this exact image.

Answer format:
- If the question can be answered with yes or no, answer with exactly "yes" or "no".
- Otherwise, answer with a short phrase (1-5 words), not a full sentence.
Always give your single best guess, even if uncertain. Output only the answer."""

llm = None


def format_case(entry):
    return " | ".join(f"Q: {qa['question']} A: {qa['answer']}" for qa in entry["qa_pairs"][:MAX_QA_PER_CASE])


def build_user_prompt(question, cases):
    if cases:
        block = "\n".join(f"Case {i + 1}: {c}" for i, c in enumerate(cases))
    else:
        block = "No reference cases available."
    return f"Reference cases:\n{block}\n\nQuestion: {question}\nAnswer:"


def ask_llm(question, cases):
    try:
        reply = llm.chat.completions.create(
            model=config.LLM_MODEL, temperature=config.TEMPERATURE, max_tokens=20,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": build_user_prompt(question, cases)}])
        return reply.choices[0].message.content.strip()
    except Exception as err:
        print(f"  failed: {err}")
        return ""


def run_condition(name, cases_per_question, sample):
    path = config.gen_path(f"{name}_n{len(sample)}_k{K}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path, keep_default_na=False)
    else:
        df = sample[["qid", "question", "answer", "qtype", "generic"]].copy()
        df["condition"], df["pred"] = name, ""

    todo = df.index[df["pred"] == ""].tolist()
    if todo:
        print(f"{name}: asking {len(todo)} questions...")
        with ThreadPoolExecutor(config.PARALLEL_CALLS) as pool:
            answers = pool.map(lambda i: ask_llm(df.at[i, "question"], cases_per_question[i]), todo)
            for i, a in zip(todo, answers):
                df.at[i, "pred"] = a
        df.to_csv(path, index=False)
    print(f"{name}: done, {(df['pred'] == '').sum()} failed")


def hnsw_hybrid(X_img, X_txt, q_img, q_txt, setting):
    idx_img, _, _ = build_hnsw(X_img, setting["M"], setting["ef_construction"])
    idx_txt, _, _ = build_hnsw(X_txt, setting["M"], setting["ef_construction"])
    img_rank, _ = search_hnsw(idx_img, q_img, config.FUSION_DEPTH, setting["ef"])
    txt_rank, _ = search_hnsw(idx_txt, q_txt, config.FUSION_DEPTH, setting["ef"])
    return [rrf_fuse(a.tolist(), b.tolist())[:K] for a, b in zip(img_rank, txt_rank)]


def pick_sample(qdf):
    if config.EVAL_SAMPLE_SIZE is None:
        sample = qdf.copy()
    else:
        n_each = config.EVAL_SAMPLE_SIZE // 2
        sample = pd.concat([qdf[qdf.qtype == "yes/no"].sample(n_each, random_state=config.RANDOM_SEED),
                            qdf[qdf.qtype == "open"].sample(n_each, random_state=config.RANDOM_SEED)])
    sample = sample.reset_index(drop=True)
    sample["qid"] = np.arange(len(sample))
    return sample


def run():
    global llm
    llm = OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY, max_retries=5)
    print(f"Model: {config.LLM_MODEL} at {config.LLM_BASE_URL}")

    emb = np.load(f"{config.DATA_DIR}/embeddings.npz")
    with open(f"{config.DATA_DIR}/train_entries.pkl", "rb") as f:
        train_entries = pickle.load(f)
    qdf = pd.read_csv(f"{config.DATA_DIR}/test_questions_final.csv", keep_default_na=False)
    with open(f"{config.OUTPUT_DIR}/hnsw_downstream_settings.json") as f:
        hnsw_settings = json.load(f)
    id_to_row = {e["id"]: i for i, e in enumerate(train_entries)}

    sample = pick_sample(qdf)
    sample.to_csv(config.gen_path("sample.csv"), index=False)

    q_img = emb["test_img"][sample.test_idx.values]
    q_txt = emb["test_q"][sample.q_emb_idx.values]
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    img_rank, _ = chroma_search(client.get_collection("train_images"), q_img, config.FUSION_DEPTH, id_to_row)
    txt_rank, _ = chroma_search(client.get_collection("train_captions"), q_txt, config.FUSION_DEPTH, id_to_row)

    retrieved = {"image": [r[:K] for r in img_rank.tolist()],
                 "text": [r[:K] for r in txt_rank.tolist()],
                 "hybrid": [rrf_fuse(a, b)[:K] for a, b in zip(img_rank.tolist(), txt_rank.tolist())]}
    for label in ["medium", "low"]:
        retrieved[f"hybrid_hnsw_{label}"] = hnsw_hybrid(emb["train_img"], emb["train_txt"],
                                                        q_img, q_txt, hnsw_settings[label])
    retrieved["hybrid_rerun"] = retrieved["hybrid"]
    with open(config.gen_path("retrieved_ids.pkl"), "wb") as f:
        pickle.dump(retrieved, f)

    run_condition("no_context", [[] for _ in range(len(sample))], sample)
    for name, id_lists in retrieved.items():
        cases = [[format_case(train_entries[i]) for i in ids] for ids in id_lists]
        run_condition(name, cases, sample)