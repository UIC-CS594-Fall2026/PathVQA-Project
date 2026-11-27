from pathlib import Path

import numpy as np
import pytest

from src.vector_store import ChromaVectorStore


class FakeCollection:
    def __init__(self, metadata):
        self.metadata = metadata
        self.upsert_call = None
        self.query_call = None

    def upsert(self, **options):
        self.upsert_call = options

    def query(self, **options):
        self.query_call = options
        query_count = len(options["query_embeddings"])
        return {
            "ids": [["train-000001"] for _ in range(query_count)],
            "distances": [[0.25] for _ in range(query_count)],
            "metadatas": [[{"split": "train"}] for _ in range(query_count)],
            "documents": [["What is shown?"] for _ in range(query_count)],
        }

    def count(self):
        return 0


class FakeClient:
    def __init__(self, collection_metadata=None):
        self.collection_metadata = collection_metadata
        self.collection = None
        self.options = None

    def get_or_create_collection(self, **options):
        self.options = options
        metadata = self.collection_metadata or options["metadata"]
        self.collection = FakeCollection(metadata)
        return self.collection


def make_store(tmp_path: Path):
    client = FakeClient()
    store = ChromaVectorStore(
        tmp_path,
        "pathvqa",
        "l2",
        client=client,
    )
    return store, client


def test_store_configures_metric_and_upserts_embeddings(tmp_path):
    store, client = make_store(tmp_path)

    store.upsert(
        ["train-000001"],
        np.array([[0.6, 0.8]], dtype=np.float32),
        metadatas=[{"split": "train"}],
        documents=["What is shown?"],
    )

    assert client.options["configuration"] == {"hnsw": {"space": "l2"}}
    assert client.collection.upsert_call["ids"] == ["train-000001"]
    np.testing.assert_allclose(
        client.collection.upsert_call["embeddings"],
        [[0.6, 0.8]],
    )
    assert client.collection.upsert_call["metadatas"] == [{"split": "train"}]
    assert client.collection.upsert_call["documents"] == ["What is shown?"]


def test_query_returns_search_results_and_passes_filter(tmp_path):
    store, client = make_store(tmp_path)

    results = store.query([0.6, 0.8], n_results=2, where={"split": "train"})

    assert client.collection.query_call["n_results"] == 2
    assert client.collection.query_call["where"] == {"split": "train"}
    assert results[0].record_id == "train-000001"
    assert results[0].distance == 0.25
    assert results[0].metadata == {"split": "train"}
    assert results[0].document == "What is shown?"


def test_query_many_returns_results_for_each_embedding(tmp_path):
    store, client = make_store(tmp_path)

    results = store.query_many([[0.6, 0.8], [0.8, 0.6]], n_results=2)

    assert len(client.collection.query_call["query_embeddings"]) == 2
    assert len(results) == 2
    assert all(result[0].record_id == "train-000001" for result in results)


def test_store_rejects_mismatched_existing_metric(tmp_path):
    client = FakeClient({"pathvqa:distance_metric": "cosine"})

    with pytest.raises(ValueError, match="configured for 'cosine', not 'l2'"):
        ChromaVectorStore(tmp_path, "pathvqa", "l2", client=client)


def test_upsert_rejects_duplicate_ids(tmp_path):
    store, _ = make_store(tmp_path)

    with pytest.raises(ValueError, match="ids must be unique"):
        store.upsert(["same", "same"], np.array([[1.0], [1.0]]))


def test_query_rejects_invalid_embedding(tmp_path):
    store, _ = make_store(tmp_path)

    with pytest.raises(ValueError, match="query embedding must be a non-empty 1D vector"):
        store.query([[1.0, 0.0]])
