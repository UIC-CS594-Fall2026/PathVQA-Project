import os
import pickle
import hashlib
from collections import Counter

import pandas as pd
from datasets import load_dataset

import config

YES_NO = {"yes", "no"}
GENERIC_MIN_COUNT = 20  # a question asked 20+ times in train counts as "generic"


def norm(text):
    """Lowercase, trim spaces and a trailing full stop."""
    return str(text).lower().strip().rstrip(".")


def image_hash(img):
    """Fingerprint of an image's pixels. Identical images get the same hash."""
    return hashlib.md5(f"{img.size}{img.mode}".encode() + img.tobytes()).hexdigest()


def group_by_image(split):
    """
    PathVQA has one row per question, so the same image appears many times.
    This turns it into one entry per unique image, keeping ALL of its QA pairs.
    """
    questions, answers = split["question"], split["answer"]
    groups = {}
    for i, row in enumerate(split.select_columns(["image"])):
        h = image_hash(row["image"])
        if h not in groups:
            groups[h] = {"id": h, "row": i, "qa_pairs": []}  # "row" = where to find the image later
        groups[h]["qa_pairs"].append({"question": questions[i], "answer": answers[i]})
    return list(groups.values())


def build_facts(qa_pairs):
    """
    PathVQA has no captions, so we build one from the QA pairs:
      - open-ended answers first (e.g. "embolus")
      - then questions answered "yes" (e.g. "is this a carcinoma")
      - "no" answers are dropped (they say what the image is NOT)
    """
    open_answers, yes_questions = [], []
    for qa in qa_pairs:
        a = norm(qa["answer"])
        if a == "yes":
            yes_questions.append(norm(qa["question"]))
        elif a and a != "no":
            open_answers.append(a)
    parts = list(dict.fromkeys(open_answers)) + list(dict.fromkeys(yes_questions))  
    return " | ".join(parts)


def build_test_questions(test_entries, train_split):
    """One row per test question, with its type (yes/no or open) and whether it is generic."""
    rows = []
    for ti, e in enumerate(test_entries):
        for qa in e["qa_pairs"]:
            a = norm(qa["answer"])
            rows.append({"test_idx": ti, "test_id": e["id"], "question": qa["question"], "answer": a,
                         "qtype": "yes/no" if a in YES_NO else "open"})
    qdf = pd.DataFrame(rows)
    train_q_counts = Counter(norm(q) for q in train_split["question"])
    qdf["generic"] = qdf["question"].map(lambda q: train_q_counts[norm(q)] >= GENERIC_MIN_COUNT)
    return qdf


def run():
    """Step 1: clean PathVQA and save the train/test tables to data/."""
    os.makedirs(config.DATA_DIR, exist_ok=True)

    # 1. Load PathVQA
    ds = load_dataset(config.DATASET_NAME)
    train_split, test_split = ds["train"], ds["test"]

    # 2. Group rows by image
    train_entries = group_by_image(train_split)
    test_entries_all = group_by_image(test_split)

    # 3. Drop test images that also appear in train (exact copies)
    train_ids = {e["id"] for e in train_entries}
    test_entries = [e for e in test_entries_all if e["id"] not in train_ids]

    # 4. Build the facts caption for every train image
    n_fallback = 0
    for e in train_entries:
        e["facts"] = build_facts(e["qa_pairs"])
        if not e["facts"]:  # every answer was "no" -> use the first question instead
            e["facts"] = norm(e["qa_pairs"][0]["question"])
            n_fallback += 1

    # 5. Test question table
    qdf = build_test_questions(test_entries, train_split)

    # Sanity checks: no QA pairs lost, no overlap left
    # assert sum(len(e["qa_pairs"]) for e in train_entries) == len(train_split)
    # assert sum(len(e["qa_pairs"]) for e in test_entries_all) == len(test_split)
    # assert not ({e["id"] for e in test_entries} & train_ids)

    # Save
    with open(f"{config.DATA_DIR}/train_entries.pkl", "wb") as f:
        pickle.dump(train_entries, f)
    with open(f"{config.DATA_DIR}/test_entries.pkl", "wb") as f:
        pickle.dump(test_entries, f)
    qdf.to_csv(f"{config.DATA_DIR}/test_questions.csv", index=False)

    # Summary
    print(f"Train: {len(train_split)} rows -> {len(train_entries)} unique images")
    print(f"Test:  {len(test_split)} rows -> {len(test_entries_all)} unique images "
          f"({len(test_entries_all) - len(test_entries)} also in train, dropped)")
    print(f"Fallback captions: {n_fallback}")
    print(f"Test questions: {len(qdf)} | {qdf.qtype.value_counts().to_dict()} | generic: {qdf.generic.sum()}")
    print("Example facts:", train_entries[0]["facts"][:150])