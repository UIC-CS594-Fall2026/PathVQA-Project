import numpy as np
from PIL import Image
import pytest

from src.retrieval import PathVQARetriever


class FakeEmbedder:
    def __init__(self):
        self.texts = []
        self.images = []

    def encode_texts(self, texts):
        self.texts.extend(texts)
        return np.tile([[1.0, 0.0]], (len(texts), 1)).astype(np.float32)

    def encode_images(self, images):
        self.images.extend(images)
        return np.tile([[0.0, 1.0]], (len(images), 1)).astype(np.float32)


class FakeStore:
    def __init__(self):
        self.query_call = None

    def query_many(self, embeddings, n_results=5, where=None):
        self.query_call = (embeddings, n_results, where)
        return [[] for _ in embeddings]


def test_text_retrieval_embeds_query_and_applies_split_filter():
    embedder = FakeEmbedder()
    image_store = FakeStore()
    text_store = FakeStore()
    retriever = PathVQARetriever(embedder, image_store, text_store)

    results = retriever.search_by_text("What is shown?", n_results=3, split="train")

    assert results == []
    assert embedder.texts == ["What is shown?"]
    np.testing.assert_array_equal(text_store.query_call[0], [[1.0, 0.0]])
    assert text_store.query_call[1:] == (3, {"split": "train"})
    assert image_store.query_call is None


def test_image_retrieval_uses_image_collection():
    embedder = FakeEmbedder()
    image_store = FakeStore()
    text_store = FakeStore()
    retriever = PathVQARetriever(embedder, image_store, text_store)
    image = Image.new("RGB", (2, 2))

    retriever.search_by_image(image)

    assert embedder.images == [image]
    np.testing.assert_array_equal(image_store.query_call[0], [[0.0, 1.0]])
    assert image_store.query_call[1:] == (5, None)
    assert text_store.query_call is None


def test_retrieval_rejects_empty_text_query():
    retriever = PathVQARetriever(FakeEmbedder(), FakeStore(), FakeStore())

    with pytest.raises(ValueError, match="text query must not be empty"):
        retriever.search_by_text("  ")


def test_batch_text_retrieval_embeds_and_queries_each_input():
    embedder = FakeEmbedder()
    text_store = FakeStore()
    retriever = PathVQARetriever(embedder, FakeStore(), text_store)

    results = retriever.search_texts(["first", "second"], n_results=2)

    assert results == [[], []]
    assert embedder.texts == ["first", "second"]
    assert text_store.query_call[0].shape == (2, 2)
