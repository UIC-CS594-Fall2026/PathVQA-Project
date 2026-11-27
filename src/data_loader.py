from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset
from PIL import Image


@dataclass(frozen=True)
class PathVQAExample:
    example_id: str
    split: str
    image: Image.Image
    question: str
    answer: str


def iter_pathvqa_examples(
    split: str,
    cache_dir: str | Path | None = None,
    dataset_repository: str = "flaviagiammarino/path-vqa",
    streaming: bool = False,
) -> Iterable[PathVQAExample]:
    """Yield PathVQA rows with a stable ID for each QA example."""
    if not split.strip():
        raise ValueError("split must be a non-empty string")

    load_options: dict[str, Any] = {"split": split, "streaming": streaming}
    if cache_dir is not None:
        load_options["cache_dir"] = str(cache_dir)

    dataset = load_dataset(dataset_repository, **load_options)
    for index, row in enumerate(dataset):
        if not isinstance(row, Mapping):
            raise TypeError(f"{split} row {index} must be a mapping")

        missing_fields = {"image", "question", "answer"} - row.keys()
        if missing_fields:
            missing = ", ".join(sorted(missing_fields))
            raise ValueError(f"{split} row {index} is missing required fields: {missing}")

        image = row["image"]
        question = row["question"]
        answer = row["answer"]
        if not isinstance(image, Image.Image):
            raise TypeError(f"{split} row {index} has an invalid image")
        if not isinstance(question, str) or not isinstance(answer, str):
            raise TypeError(f"{split} row {index} must have string question and answer fields")

        yield PathVQAExample(
            example_id=f"{split}-{index:06d}",
            split=split,
            image=image,
            question=question,
            answer=answer,
        )
