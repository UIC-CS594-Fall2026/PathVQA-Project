from collections.abc import Mapping, Sequence
from typing import Any

from PIL import Image

from src.embeddings import PLIPEmbedder
from src.vector_store import ChromaVectorStore, SearchResult


class PathVQARetriever:
    def __init__(
        self,
        embedder: PLIPEmbedder,
        image_store: ChromaVectorStore,
        text_store: ChromaVectorStore,
    ) -> None:
        self._embedder = embedder
        self._image_store = image_store
        self._text_store = text_store

    def search_by_text(
        self,
        query: str,
        n_results: int = 5,
        split: str | None = None,
    ) -> list[SearchResult]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("text query must not be empty")
        return self.search_texts([query], n_results=n_results, split=split)[0]

    def search_texts(
        self,
        queries: Sequence[str],
        n_results: int = 5,
        split: str | None = None,
    ) -> list[list[SearchResult]]:
        if n_results < 1:
            raise ValueError("n_results must be greater than zero")
        if not all(isinstance(query, str) and query.strip() for query in queries):
            raise ValueError("text queries must be non-empty strings")
        if not queries:
            return []
        where = self._split_filter(split)
        query_embeddings = self._embedder.encode_texts(queries)
        return self._text_store.query_many(
            query_embeddings,
            n_results=n_results,
            where=where,
        )

    def search_by_image(
        self,
        image: Image.Image,
        n_results: int = 5,
        split: str | None = None,
    ) -> list[SearchResult]:
        if not isinstance(image, Image.Image):
            raise TypeError("image query must be a PIL image")
        return self.search_images([image], n_results=n_results, split=split)[0]

    def search_images(
        self,
        images: Sequence[Image.Image],
        n_results: int = 5,
        split: str | None = None,
    ) -> list[list[SearchResult]]:
        if n_results < 1:
            raise ValueError("n_results must be greater than zero")
        if not all(isinstance(image, Image.Image) for image in images):
            raise TypeError("image queries must be PIL images")
        if not images:
            return []
        where = self._split_filter(split)
        query_embeddings = self._embedder.encode_images(images)
        return self._image_store.query_many(
            query_embeddings,
            n_results=n_results,
            where=where,
        )

    @staticmethod
    def _split_filter(split: str | None) -> Mapping[str, Any] | None:
        if split is None:
            return None
        if not split.strip():
            raise ValueError("split filter must not be empty")
        return {"split": split}
