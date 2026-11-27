from pathlib import Path

import numpy as np
from PIL import Image
import pytest

import scripts.build_index as build_index_module
from src.data_loader import PathVQAExample


class FakeClient:
    pass


def make_config(persist_directory):
    return {
        "dataset": {
            "repository": "flaviagiammarino/path-vqa",
            "index_split": "train",
            "streaming": True,
        },
        "embedding": {
            "model_id": "vinid/plip",
            "batch_size": 2,
            "device": "cpu",
        },
        "vector_store": {
            "persist_directory": str(persist_directory),
            "image_collection": "images",
            "text_collection": "texts",
            "distance_metric": "l2",
        },
    }


class FakeEmbedder:
    def __init__(self, **options):
        self.batch_size = options["batch_size"]

    def encode_texts(self, texts):
        return np.tile([[1.0, 0.0]], (len(texts), 1)).astype(np.float32)

    def encode_images(self, images):
        return np.tile([[0.0, 1.0]], (len(list(images)), 1)).astype(np.float32)


class FakeVectorStore:
    instances = []
    existing_count = 0

    def __init__(self, **options):
        self.options = options
        self.upserts = []
        self.instances.append(self)

    def count(self):
        return self.existing_count

    def upsert(self, ids, embeddings, metadatas=None, documents=None):
        self.upserts.append(
            {
                "ids": list(ids),
                "embeddings": embeddings,
                "metadatas": metadatas,
                "documents": documents,
            }
        )


def test_build_index_separates_modalities_and_deduplicates_images(
    monkeypatch,
    tmp_path: Path,
):
    FakeVectorStore.instances = []
    FakeVectorStore.existing_count = 0
    image_a = Image.new("RGB", (2, 2), color=(1, 2, 3))
    image_a_copy = Image.new("RGB", (2, 2), color=(1, 2, 3))
    image_b = Image.new("RGB", (2, 2), color=(4, 5, 6))
    examples = [
        PathVQAExample("train-000000", "train", image_a, "Q1?", "A1."),
        PathVQAExample("train-000001", "train", image_a_copy, "Q2?", "A2."),
        PathVQAExample("train-000002", "train", image_b, "Q3?", "A3."),
    ]

    monkeypatch.setattr(build_index_module, "PLIPEmbedder", FakeEmbedder)
    monkeypatch.setattr(build_index_module, "ChromaVectorStore", FakeVectorStore)
    monkeypatch.setattr(
        build_index_module,
        "create_chroma_client",
        lambda persist_directory: FakeClient(),
    )
    monkeypatch.setattr(
        build_index_module,
        "iter_pathvqa_examples",
        lambda **options: iter(examples),
    )
    summary = build_index_module.build_index(make_config(tmp_path))

    image_store, text_store = FakeVectorStore.instances
    assert summary.qa_examples == 3
    assert summary.unique_images == 2
    assert len(text_store.upserts) == 2
    assert len(image_store.upserts) == 1
    assert sum(len(call["ids"]) for call in text_store.upserts) == 3
    assert sorted(
        len(metadata["example_ids"])
        for call in image_store.upserts
        for metadata in call["metadatas"]
    ) == [1, 2]


def test_limited_build_refuses_non_empty_collections(monkeypatch, tmp_path: Path):
    FakeVectorStore.instances = []
    FakeVectorStore.existing_count = 1
    monkeypatch.setattr(build_index_module, "ChromaVectorStore", FakeVectorStore)
    monkeypatch.setattr(
        build_index_module,
        "create_chroma_client",
        lambda persist_directory: FakeClient(),
    )
    monkeypatch.setattr(
        build_index_module,
        "PLIPEmbedder",
        lambda **options: pytest.fail("embedder should not be loaded"),
    )

    with pytest.raises(ValueError, match="limited builds require empty collections"):
        build_index_module.build_index(make_config(tmp_path), limit=1)
