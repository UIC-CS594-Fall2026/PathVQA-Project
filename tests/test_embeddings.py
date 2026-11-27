from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

import src.embeddings as embeddings


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def to(self, device):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeProcessor:
    def __init__(self):
        self.calls = []

    def __call__(self, **options):
        self.calls.append(options)
        count = len(options.get("images", options.get("text", [])))
        return {"features": FakeTensor(np.zeros((count, 1)))}


class FakeModel:
    config = SimpleNamespace(projection_dim=2)

    def __init__(self):
        self.image_batches = []
        self.text_batches = []

    def to(self, device):
        return self

    def eval(self):
        return self

    def get_image_features(self, features):
        count = len(features.values)
        self.image_batches.append(count)
        return SimpleNamespace(
            pooler_output=FakeTensor([[3.0, 4.0]] * count)
        )

    def get_text_features(self, features):
        count = len(features.values)
        self.text_batches.append(count)
        return FakeTensor([[0.0, 2.0]] * count)


class FakeTorch:
    @staticmethod
    def inference_mode():
        return nullcontext()


def make_embedder(monkeypatch, batch_size=2):
    model = FakeModel()
    processor = FakeProcessor()
    monkeypatch.setattr(
        embeddings,
        "_load_model_components",
        lambda model_id: (FakeTorch(), model, processor),
    )
    return embeddings.PLIPEmbedder(batch_size=batch_size, device="cpu"), model, processor


def test_encode_images_batches_and_unit_normalizes(monkeypatch):
    embedder, model, processor = make_embedder(monkeypatch)
    images = [Image.new("RGB", (2, 2)) for _ in range(3)]

    vectors = embedder.encode_images(images)

    assert model.image_batches == [2, 1]
    assert [len(call["images"]) for call in processor.calls] == [2, 1]
    np.testing.assert_allclose(vectors, [[0.6, 0.8]] * 3)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0] * 3)


def test_encode_texts_uses_text_processor_and_normalizes(monkeypatch):
    embedder, model, processor = make_embedder(monkeypatch)

    vectors = embedder.encode_texts(["what is shown?", "where is it?"])

    assert model.text_batches == [2]
    assert processor.calls[0]["padding"] is True
    assert processor.calls[0]["truncation"] is True
    np.testing.assert_allclose(vectors, [[0.0, 1.0]] * 2)


def test_encode_empty_input_returns_correct_embedding_shape(monkeypatch):
    embedder, _, _ = make_embedder(monkeypatch)

    vectors = embedder.encode_texts([])

    assert vectors.shape == (0, 2)
    assert vectors.dtype == np.float32


def test_encode_texts_rejects_non_string_values(monkeypatch):
    embedder, _, _ = make_embedder(monkeypatch)

    with pytest.raises(TypeError, match="text inputs must be strings"):
        embedder.encode_texts([1])
