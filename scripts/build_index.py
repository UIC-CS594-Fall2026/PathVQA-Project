import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Iterator, TypeVar

import numpy as np
from PIL import Image

from src.config import load_config
from src.data_loader import PathVQAExample, iter_pathvqa_examples
from src.embeddings import PLIPEmbedder
from src.image_utils import image_id_from_pixels
from src.vector_store import (
    ChromaVectorStore,
    DistanceMetric,
    create_chroma_client,
)


ExampleT = TypeVar("ExampleT")


@dataclass(frozen=True)
class IndexBuildSummary:
    qa_examples: int
    unique_images: int


def _batches(values: Iterable[ExampleT], batch_size: int) -> Iterator[list[ExampleT]]:
    iterator = iter(values)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def _mapping_section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = config.get(name)
    if not isinstance(section, Mapping):
        raise ValueError(f"config section {name!r} must be a mapping")
    return section


def _required_string(section: Mapping[str, Any], key: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"config value {key!r} must be a non-empty string")
    return value


def _distance_metric(value: str) -> DistanceMetric:
    if value == "cosine":
        return "cosine"
    if value == "ip":
        return "ip"
    if value == "l2":
        return "l2"
    raise ValueError(f"unsupported Chroma distance metric: {value}")


def build_index(
    config: Mapping[str, Any],
    limit: int | None = None,
) -> IndexBuildSummary:
    if limit is not None and limit < 1:
        raise ValueError("limit must be greater than zero")

    dataset_config = _mapping_section(config, "dataset")
    embedding_config = _mapping_section(config, "embedding")
    store_config = _mapping_section(config, "vector_store")

    split = _required_string(dataset_config, "index_split")
    repository = _required_string(dataset_config, "repository")
    cache_dir = dataset_config.get("cache_dir")
    if cache_dir is not None and not isinstance(cache_dir, str):
        raise ValueError("dataset cache_dir must be a string")
    streaming = dataset_config.get("streaming", False)
    if not isinstance(streaming, bool):
        raise ValueError("dataset streaming must be a boolean")

    model_id = _required_string(embedding_config, "model_id")
    batch_size = embedding_config.get("batch_size")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("embedding batch_size must be a positive integer")
    device = _required_string(embedding_config, "device")

    persist_directory = _required_string(store_config, "persist_directory")
    image_collection = _required_string(store_config, "image_collection")
    text_collection = _required_string(store_config, "text_collection")
    if image_collection == text_collection:
        raise ValueError("image and text collections must have different names")
    distance_metric = _distance_metric(
        _required_string(store_config, "distance_metric")
    )

    client = create_chroma_client(persist_directory)
    image_store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=image_collection,
        distance_metric=distance_metric,
        client=client,
    )
    text_store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=text_collection,
        distance_metric=distance_metric,
        client=client,
    )
    if limit is not None and (image_store.count() or text_store.count()):
        raise ValueError(
            "limited builds require empty collections; use different collection names"
        )

    embedder = PLIPEmbedder(
        model_id=model_id,
        batch_size=batch_size,
        device=device,
    )
    examples = iter_pathvqa_examples(
        split=split,
        cache_dir=cache_dir,
        dataset_repository=repository,
        streaming=streaming,
    )
    if limit is not None:
        examples = islice(examples, limit)

    image_vectors: dict[str, np.ndarray] = {}
    image_example_ids: dict[str, list[str]] = defaultdict(list)
    qa_count = 0

    for batch in _batches(examples, batch_size):
        batch_image_ids = [image_id_from_pixels(example.image) for example in batch]
        text_documents = [
            f"Question: {example.question}\nAnswer: {example.answer}"
            for example in batch
        ]
        text_embeddings = embedder.encode_texts(text_documents)
        text_store.upsert(
            ids=[example.example_id for example in batch],
            embeddings=text_embeddings,
            metadatas=[
                {"split": split, "image_id": image_id}
                for image_id in batch_image_ids
            ],
            documents=text_documents,
        )

        new_images: dict[str, Image.Image] = {}
        for example, image_id in zip(batch, batch_image_ids):
            image_example_ids[image_id].append(example.example_id)
            if image_id not in image_vectors and image_id not in new_images:
                new_images[image_id] = example.image

        if new_images:
            new_image_ids = list(new_images)
            new_embeddings = embedder.encode_images(new_images.values())
            if new_embeddings.shape[0] != len(new_image_ids):
                raise ValueError("PLIP returned an unexpected number of image embeddings")
            image_vectors.update(zip(new_image_ids, new_embeddings))

        qa_count += len(batch)

    image_ids = list(image_vectors)
    for image_id_batch in _batches(image_ids, batch_size):
        image_store.upsert(
            ids=image_id_batch,
            embeddings=np.stack([image_vectors[image_id] for image_id in image_id_batch]),
            metadatas=[
                {
                    "split": split,
                    "example_ids": image_example_ids[image_id],
                }
                for image_id in image_id_batch
            ],
        )

    return IndexBuildSummary(qa_examples=qa_count, unique_images=len(image_vectors))


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PathVQA PLIP indexes in Chroma.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the YAML project configuration.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum number of QA examples to index.",
    )
    arguments = parser.parse_args()

    summary = build_index(load_config(arguments.config), limit=arguments.limit)
    print(
        f"Indexed {summary.qa_examples} QA examples and "
        f"{summary.unique_images} unique images."
    )


if __name__ == "__main__":
    main()
