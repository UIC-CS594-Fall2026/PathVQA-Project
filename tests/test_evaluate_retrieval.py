from pathlib import Path

from PIL import Image

import scripts.evaluate_retrieval as evaluation
from src.data_loader import PathVQAExample
from src.image_utils import image_id_from_pixels
from src.vector_store import SearchResult


class FakeRetriever:
    def __init__(self, neighbor_image_id):
        self.neighbor_image_id = neighbor_image_id
        self.text_queries = []
        self.image_queries = []

    def search_texts(self, queries, n_results):
        self.text_queries.extend(queries)
        return [
            [
                SearchResult(
                    "train-000000",
                    0.125,
                    {"split": "train"},
                    "Question: training question?\nAnswer: training answer.",
                )
            ]
            for _ in queries
        ]

    def search_images(self, images, n_results):
        self.image_queries.extend(images)
        return [
            [
                SearchResult(
                    self.neighbor_image_id,
                    0.25,
                    {"example_ids": ["train-000000"]},
                    None,
                )
            ]
            for _ in images
        ]


def test_evaluation_writes_review_and_resolves_neighbor_thumbnails(
    monkeypatch,
    tmp_path: Path,
):
    query_image = Image.new("RGB", (4, 4), color=(1, 2, 3))
    neighbor_image = Image.new("RGB", (4, 4), color=(4, 5, 6))
    query = PathVQAExample(
        "test-000000",
        "test",
        query_image,
        "What is shown?",
        "A reference answer.",
    )
    training_example = PathVQAExample(
        "train-000000",
        "train",
        neighbor_image,
        "Training question?",
        "Training answer.",
    )
    neighbor_image_id = image_id_from_pixels(neighbor_image)
    retriever = FakeRetriever(neighbor_image_id)

    def examples_for_split(split, **options):
        return iter([query] if split == "test" else [training_example])

    monkeypatch.setattr(evaluation, "create_retriever", lambda config: retriever)
    monkeypatch.setattr(evaluation, "iter_pathvqa_examples", examples_for_split)

    summary = evaluation.evaluate_retrieval(
        {
            "dataset": {
                "repository": "test/pathvqa",
                "index_split": "train",
                "streaming": True,
            },
            "embedding": {"batch_size": 2},
        },
        split="test",
        top_k=1,
        output_directory=tmp_path / "review",
    )

    report = summary.report_path.read_text(encoding="utf-8")
    assert summary.examples == 1
    assert summary.top_k == 1
    assert retriever.text_queries == ["What is shown?"]
    assert retriever.image_queries == [query_image]
    assert "A reference answer." in report
    assert "training question?" in report
    assert "Distance: 0.1250" in report
    assert f"images/{neighbor_image_id}.jpg" in report
    assert (summary.report_path.parent / "images" / f"{neighbor_image_id}.jpg").is_file()
