import os
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import ImageFile
from datasets import load_dataset
from transformers import CLIPModel, CLIPProcessor

import config

ImageFile.LOAD_TRUNCATED_IMAGES = True  

# Near-duplicate rule: a test image is dropped if some train image is very similar to PLIP (cosine >= 0.90)  AND  looks the same pixel-wise (pixel correlation >= 0.85)
COS_THRESHOLD = 0.90
PIX_THRESHOLD = 0.85


model, processor, device = None, None, None


def load_plip():
    global model, processor, device
    if torch.cuda.is_available():
        device = "cuda"   
    elif torch.backends.mps.is_available():
        device = "mps"    
    else:
        device = "cpu"   
    model = CLIPModel.from_pretrained(config.EMBED_MODEL).to(device).eval()
    processor = CLIPProcessor.from_pretrained(config.EMBED_MODEL)


# ---------------- Embedding ----------------

@torch.no_grad()
def embed_images(split, rows, batch_size=32):
    """Turn images into 512-number vectors. `rows` says which dataset rows to use."""
    out = []
    for s in range(0, len(rows), batch_size):
        images = [split[int(r)]["image"].convert("RGB") for r in rows[s:s + batch_size]]
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        pooled = model.vision_model(pixel_values=pixels).pooler_output
        vectors = model.visual_projection(pooled)          
        out.append(F.normalize(vectors, dim=-1).cpu())      
    return torch.cat(out).numpy().astype(np.float32)


@torch.no_grad()
def embed_texts(texts, batch_size=64):
    """Turn texts into 512-number vectors (cut to PLIP's 77-token limit)."""
    out = []
    for s in range(0, len(texts), batch_size):
        inputs = processor(text=list(texts[s:s + batch_size]), return_tensors="pt",
                           padding=True, truncation=True, max_length=config.MAX_TOKENS).to(device)
        pooled = model.text_model(input_ids=inputs["input_ids"],
                                  attention_mask=inputs["attention_mask"]).pooler_output
        vectors = model.text_projection(pooled)
        out.append(F.normalize(vectors, dim=-1).cpu())
    return torch.cat(out).numpy().astype(np.float32)


# ---------------- Near-duplicate check ----------------

def gray_thumbnails(split, entries, size=64):
    """Shrink each image to a 64x64 grayscale thumbnail, flattened to one row of numbers."""
    return np.stack([np.asarray(split[int(e["row"])]["image"].convert("L").resize((size, size)),
                                dtype=np.float32).ravel() for e in entries])


def pixel_correlation(G_test, G_train):
    """Pearson correlation between every test thumbnail and every train thumbnail."""
    def standardize(G):
        Z = G - G.mean(1, keepdims=True)
        return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
    return standardize(G_test) @ standardize(G_train).T


def save_example_pairs(test_split, train_split, test_entries, train_entries, drop_df, n=6):
    """Save side-by-side pictures of a few dropped pairs, to check the rule by eye."""
    sample = drop_df.sort_values("pixcorr").head(n)  # the least-certain ones are most worth checking
    fig, axes = plt.subplots(len(sample), 2, figsize=(6, 3 * len(sample)))
    axes = np.atleast_2d(axes)  # keeps axes[r, c] working even with one pair
    for r, (_, d) in enumerate(sample.iterrows()):
        a = test_split[int(test_entries[d.test_idx]["row"])]["image"]
        b = train_split[int(train_entries[d.train_idx]["row"])]["image"]
        axes[r, 0].imshow(a.convert("RGB")); axes[r, 0].set_title("TEST", fontsize=8)
        axes[r, 1].imshow(b.convert("RGB"))
        axes[r, 1].set_title(f"TRAIN  cos={d.cos:.3f}  pix={d.pixcorr:.3f}", fontsize=8)
        for ax in axes[r]:
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(f"{config.OUTPUT_DIR}/near_duplicates_examples.png", dpi=120)


def run():
    
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    load_plip()

    
    with open(f"{config.DATA_DIR}/train_entries.pkl", "rb") as f:
        train_entries = pickle.load(f)
    with open(f"{config.DATA_DIR}/test_entries.pkl", "rb") as f:
        test_entries = pickle.load(f)
    qdf = pd.read_csv(f"{config.DATA_DIR}/test_questions.csv")
    ds = load_dataset(config.DATASET_NAME)
    train_split, test_split = ds["train"], ds["test"]
    print(f"Using device: {device}")

    # 1. Embed train images, train captions and test images
    train_img_emb = embed_images(train_split, [e["row"] for e in train_entries])
    train_txt_emb = embed_texts([e["facts"] for e in train_entries])
    test_img_emb = embed_images(test_split, [e["row"] for e in test_entries])

    # 2. Sanity check: every train image's nearest neighbour should be itself
    sims = train_img_emb[:200] @ train_img_emb.T
    print("Self-retrieval top-1 rate (should be 1.0):", (sims.argmax(1) == np.arange(200)).mean())

    # 3. Near-duplicates: compare every test image with every train image (a similarity join)
    S = test_img_emb @ train_img_emb.T                                   # PLIP cosine similarity
    P = pixel_correlation(gray_thumbnails(test_split, test_entries),
                          gray_thumbnails(train_split, train_entries))   # pixel similarity

    print("pixel threshold | test images that would be dropped")
    for t in [0.80, 0.85, 0.90, 0.95]:
        print(f"     {t:.2f}      | {int(((S >= COS_THRESHOLD) & (P >= t)).any(1).sum())}")

    is_dup = (S >= COS_THRESHOLD) & (P >= PIX_THRESHOLD)
    drop_idx = np.where(is_dup.any(1))[0]

    drop_records = []
    for ti in drop_idx:
        tj = int(np.argmax(np.where(is_dup[ti], P[ti], -np.inf)))      
        drop_records.append({"test_idx": int(ti), "train_idx": tj,
                             "test_id": test_entries[ti]["id"], "train_id": train_entries[tj]["id"],
                             "cos": float(S[ti, tj]), "pixcorr": float(P[ti, tj])})
    drop_df = pd.DataFrame(drop_records)
    drop_df.to_csv(f"{config.OUTPUT_DIR}/near_duplicates_dropped.csv", index=False)
    if len(drop_df):
        save_example_pairs(test_split, train_split, test_entries, train_entries, drop_df)

    # 4. Remove the near-duplicates from the test side
    keep = np.ones(len(test_entries), dtype=bool)
    keep[drop_idx] = False
    n_before_img, n_before_q = len(test_entries), len(qdf)
    test_entries = [e for e, k in zip(test_entries, keep) if k]
    test_img_emb = test_img_emb[keep]

    new_idx = {e["id"]: i for i, e in enumerate(test_entries)}          # renumber test images 0..n-1
    qdf = qdf[qdf.test_id.isin(new_idx)].reset_index(drop=True)
    qdf["test_idx"] = qdf["test_id"].map(new_idx)

    # 5. Embed the test questions (each unique question only once)
    unique_questions = sorted(qdf["question"].unique())
    test_q_emb = embed_texts(unique_questions)
    qdf["q_emb_idx"] = qdf["question"].map({q: i for i, q in enumerate(unique_questions)})

    # Sanity checks
    # assert len(train_img_emb) == len(train_txt_emb) == len(train_entries)
    # assert len(test_img_emb) == len(test_entries)
    # assert all(test_entries[i]["id"] == t for i, t in zip(qdf.test_idx, qdf.test_id))

    
    np.savez(f"{config.DATA_DIR}/embeddings.npz", train_img=train_img_emb, train_txt=train_txt_emb,
             test_img=test_img_emb, test_q=test_q_emb)
    with open(f"{config.DATA_DIR}/test_entries_final.pkl", "wb") as f:
        pickle.dump(test_entries, f)
    qdf.to_csv(f"{config.DATA_DIR}/test_questions_final.csv", index=False)

    print(f"Rule: cos >= {COS_THRESHOLD} AND pixcorr >= {PIX_THRESHOLD}")
    print(f"Test images:    {n_before_img} -> {len(test_entries)}  (dropped {len(drop_idx)})")
    print(f"Test questions: {n_before_q} -> {len(qdf)}")
    print(f"Vectors: train {train_img_emb.shape}, test images {test_img_emb.shape}, "
          f"test questions {test_q_emb.shape}")