from collections.abc import Iterable, Iterator
from itertools import islice
from typing import Any, Literal

import numpy as np
from PIL import Image


def _load_model_components(model_id: str) -> tuple[Any, Any, Any]:
    import torch
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_id)
    processor = CLIPProcessor.from_pretrained(model_id)
    return torch, model, processor


def _batches(values: Iterable[Any], batch_size: int) -> Iterator[list[Any]]:
    iterator = iter(values)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def _feature_tensor(output: Any) -> Any:
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    if isinstance(output, tuple):
        return output[0]
    return output


class PLIPEmbedder:
    def __init__(
        self,
        model_id: str = "vinid/plip",
        batch_size: int = 32,
        device: str = "auto",
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero")

        self._torch, self._model, self._processor = _load_model_components(model_id)
        self.device = self._resolve_device(device)
        self.batch_size = batch_size
        self._model.to(self.device)
        self._model.eval()

    def encode_images(self, images: Iterable[Image.Image]) -> np.ndarray:
        return self._encode(images, kind="image")

    def encode_texts(self, texts: Iterable[str]) -> np.ndarray:
        return self._encode(texts, kind="text")

    def _encode(
        self,
        values: Iterable[Image.Image] | Iterable[str],
        kind: Literal["image", "text"],
    ) -> np.ndarray:
        encoded_batches: list[np.ndarray] = []
        feature_method = (
            self._model.get_image_features
            if kind == "image"
            else self._model.get_text_features
        )

        for batch in _batches(values, self.batch_size):
            if kind == "image":
                if not all(isinstance(value, Image.Image) for value in batch):
                    raise TypeError("image inputs must be PIL images")
                model_inputs = self._processor(
                    images=batch,
                    return_tensors="pt",
                )
            else:
                if not all(isinstance(value, str) for value in batch):
                    raise TypeError("text inputs must be strings")
                model_inputs = self._processor(
                    text=batch,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                )

            model_inputs = {
                name: tensor.to(self.device)
                for name, tensor in model_inputs.items()
            }
            with self._torch.inference_mode():
                features = _feature_tensor(feature_method(**model_inputs))

            vectors = features.detach().cpu().numpy()
            if vectors.ndim != 2 or vectors.shape[0] != len(batch):
                raise ValueError("PLIP returned an unexpected embedding shape")
            if not np.isfinite(vectors).all():
                raise ValueError("PLIP returned non-finite embeddings")

            norms = np.linalg.norm(vectors, ord=2, axis=1, keepdims=True)
            if np.any(norms == 0):
                raise ValueError("PLIP returned a zero-length embedding")
            encoded_batches.append((vectors / norms).astype(np.float32, copy=False))

        if not encoded_batches:
            return np.empty(
                (0, self._model.config.projection_dim),
                dtype=np.float32,
            )
        return np.concatenate(encoded_batches, axis=0)

    def _resolve_device(self, requested_device: str) -> str:
        if requested_device != "auto":
            return requested_device
        if self._torch.cuda.is_available():
            return "cuda"
        mps = getattr(getattr(self._torch, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
