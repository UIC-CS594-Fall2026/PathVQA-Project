import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import load_config
from src.embeddings import PLIPEmbedder
from src.retrieval import PathVQARetriever
from src.vector_store import ChromaVectorStore, create_chroma_client


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"config section {name!r} must be a mapping")
    return section


def create_retriever(config: dict[str, Any]) -> PathVQARetriever:
    embedding_config = _section(config, "embedding")
    store_config = _section(config, "vector_store")

    persist_directory = store_config["persist_directory"]
    distance_metric = store_config["distance_metric"]
    client = create_chroma_client(persist_directory)

    embedder = PLIPEmbedder(
        model_id=embedding_config["model_id"],
        batch_size=embedding_config["batch_size"],
        device=embedding_config["device"],
    )
    image_store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=store_config["image_collection"],
        distance_metric=distance_metric,
        client=client,
    )
    text_store = ChromaVectorStore(
        persist_directory=persist_directory,
        collection_name=store_config["text_collection"],
        distance_metric=distance_metric,
        client=client,
    )
    return PathVQARetriever(embedder, image_store, text_store)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search the PathVQA Chroma indexes.")
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--text", help="Text query for the question-and-answer index.")
    query.add_argument("--image", type=Path, help="Image query for the image index.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--split", help="Optional dataset split filter.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    arguments = parser.parse_args()

    retriever = create_retriever(dict(load_config(arguments.config)))
    if arguments.text is not None:
        results = retriever.search_by_text(
            arguments.text,
            n_results=arguments.top_k,
            split=arguments.split,
        )
    else:
        with Image.open(arguments.image) as image:
            results = retriever.search_by_image(
                image,
                n_results=arguments.top_k,
                split=arguments.split,
            )

    for rank, result in enumerate(results, start=1):
        print(f"{rank}. id={result.record_id} distance={result.distance:.4f}")
        if result.document:
            print(f"   {result.document}")
        if result.metadata:
            print(f"   {json.dumps(result.metadata, sort_keys=True)}")


if __name__ == "__main__":
    main()
