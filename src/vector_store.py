from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


DistanceMetric = Literal["cosine", "ip", "l2"]
MetadataScalar = str | int | float | bool
MetadataValue = (
    MetadataScalar
    | list[str]
    | list[int]
    | list[float]
    | list[bool]
)


@dataclass(frozen=True)
class SearchResult:
    record_id: str
    distance: float
    metadata: dict[str, MetadataValue] | None
    document: str | None


def create_chroma_client(persist_directory: str | Path) -> Any:
    from chromadb import PersistentClient

    return PersistentClient(path=str(persist_directory))


class ChromaVectorStore:
    def __init__(
        self,
        persist_directory: str | Path,
        collection_name: str,
        distance_metric: DistanceMetric,
        client: Any | None = None,
    ) -> None:
        if distance_metric not in {"cosine", "ip", "l2"}:
            raise ValueError(f"unsupported Chroma distance metric: {distance_metric}")
        if not collection_name.strip():
            raise ValueError("collection_name must be a non-empty string")

        if client is None:
            client = create_chroma_client(persist_directory)

        self._collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"pathvqa:distance_metric": distance_metric},
            configuration={"hnsw": {"space": distance_metric}},
        )
        stored_metric = (self._collection.metadata or {}).get(
            "pathvqa:distance_metric"
        )
        if stored_metric != distance_metric:
            raise ValueError(
                f"collection {collection_name!r} is configured for "
                f"{stored_metric!r}, not {distance_metric!r}"
            )

    def count(self) -> int:
        return int(self._collection.count())

    def upsert(
        self,
        ids: Sequence[str],
        embeddings: np.ndarray,
        metadatas: Sequence[Mapping[str, MetadataValue]] | None = None,
        documents: Sequence[str] | None = None,
    ) -> None:
        if not ids:
            if embeddings.size or metadatas or documents:
                raise ValueError("empty ids require empty embeddings and metadata")
            return
        if any(not isinstance(record_id, str) or not record_id for record_id in ids):
            raise ValueError("ids must be non-empty strings")
        if len(set(ids)) != len(ids):
            raise ValueError("ids must be unique within an upsert")

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(ids) or vectors.shape[1] == 0:
            raise ValueError("embeddings must be a non-empty 2D array matching ids")
        if not np.isfinite(vectors).all():
            raise ValueError("embeddings must contain only finite values")
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError("metadatas length must match ids")
        if documents is not None and len(documents) != len(ids):
            raise ValueError("documents length must match ids")

        options: dict[str, Any] = {
            "ids": list(ids),
            "embeddings": vectors.tolist(),
        }
        if metadatas is not None:
            options["metadatas"] = [dict(metadata) for metadata in metadatas]
        if documents is not None:
            options["documents"] = list(documents)
        self._collection.upsert(**options)

    def query(
        self,
        embedding: Sequence[float] | np.ndarray,
        n_results: int = 5,
        where: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        vector = np.asarray(embedding, dtype=np.float32)
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("query embedding must be a non-empty 1D vector")
        return self.query_many(
            vector.reshape(1, -1),
            n_results=n_results,
            where=where,
        )[0]

    def query_many(
        self,
        embeddings: Sequence[Sequence[float]] | np.ndarray,
        n_results: int = 5,
        where: Mapping[str, Any] | None = None,
    ) -> list[list[SearchResult]]:
        if n_results < 1:
            raise ValueError("n_results must be greater than zero")

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] == 0:
            raise ValueError("query embeddings must be a non-empty 2D array")
        if not np.isfinite(vectors).all():
            raise ValueError("query embeddings must contain only finite values")
        if vectors.shape[0] == 0:
            return []

        options: dict[str, Any] = {
            "query_embeddings": vectors.tolist(),
            "n_results": n_results,
            "include": ["metadatas", "documents", "distances"],
        }
        if where is not None:
            options["where"] = dict(where)
        results = self._collection.query(**options)

        result_fields = (
            results["ids"],
            results["distances"],
            results["metadatas"],
            results["documents"],
        )
        if any(len(field) != len(vectors) for field in result_fields):
            raise RuntimeError("Chroma returned an unexpected number of query results")

        all_results: list[list[SearchResult]] = []
        for ids, distances, metadatas, documents in zip(*result_fields):
            if not (len(ids) == len(distances) == len(metadatas) == len(documents)):
                raise RuntimeError("Chroma returned inconsistent result lengths")
            all_results.append(
                [
                    SearchResult(
                        record_id=record_id,
                        distance=float(distance),
                        metadata=metadata,
                        document=document,
                    )
                    for record_id, distance, metadata, document in zip(
                        ids,
                        distances,
                        metadatas,
                        documents,
                    )
                ]
            )
        return all_results
