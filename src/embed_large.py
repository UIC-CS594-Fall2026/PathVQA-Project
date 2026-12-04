import os

import numpy as np
from datasets import load_dataset

import config
import embed

CHUNK = 10_000


def run():
    os.makedirs(config.LARGE_DIR, exist_ok=True)
    split = load_dataset(config.LARGE_DATASET, split=config.LARGE_SPLIT)
    print(f"{config.LARGE_DATASET} / {config.LARGE_SPLIT}: {len(split)} images")

    embed.load_plip()
    print(f"Using device: {embed.device}")

    for start in range(0, len(split), CHUNK):
        path = os.path.join(config.LARGE_DIR, f"chunk_{start:06d}.npy")
        if os.path.exists(path):
            continue
        rows = list(range(start, min(start + CHUNK, len(split))))
        np.save(path, embed.embed_images(split, rows, batch_size=64))
        print(f"  saved {path}")