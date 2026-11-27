import argparse
import html
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, TypeVar

from src.config import load_config
from src.data_loader import PathVQAExample, iter_pathvqa_examples
from src.image_utils import image_id_from_pixels, save_thumbnail
from src.vector_store import SearchResult
from scripts.query import create_retriever


ExampleT = TypeVar("ExampleT")


@dataclass(frozen=True)
class EvaluationSummary:
    examples: int
    split: str
    top_k: int
    report_path: Path


def _batches(values: Iterable[ExampleT], batch_size: int) -> Iterable[list[ExampleT]]:
    iterator = iter(values)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def _section(config: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    section = config.get(name)
    if not isinstance(section, Mapping):
        raise ValueError(f"config section {name!r} must be a mapping")
    return section


def _required_string(section: Mapping[str, Any], key: str) -> str:
    value = section.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"config value {key!r} must be a non-empty string")
    return value


def _render_result(result: SearchResult, rank: int) -> str:
    record_id = html.escape(result.record_id)
    distance = f"{result.distance:.4f}"
    return (
        f'<li><strong>{rank}. {record_id}</strong> '
        f'<span class="distance">Distance: {distance}</span>'
    )


def _render_case(
    example: PathVQAExample,
    text_results: list[SearchResult],
    image_results: list[SearchResult],
    query_image_id: str,
) -> str:
    example_id = html.escape(example.example_id)
    question = html.escape(example.question)
    answer = html.escape(example.answer)
    search_value = html.escape(example.question.casefold(), quote=True)
    content = [
        f'<details class="case" data-search="{search_value}">',
        f"<summary>{example_id}: {question}</summary>",
        '<div class="case-body">',
        f"<p><strong>Reference answer:</strong> {answer}</p>",
        '<div class="columns">',
        "<section><h3>Text query</h3><ol>",
    ]
    for rank, result in enumerate(text_results, start=1):
        document = html.escape(result.document or "")
        content.append(
            _render_result(result, rank)
            + f'<pre>{document}</pre></li>'
        )
    content.extend(
        [
            "</ol></section>",
            "<section><h3>Image query</h3>",
            f'<img class="query-image" loading="lazy" '
            f'src="images/{query_image_id}.jpg" alt="Query pathology image">',
            "<ol>",
        ]
    )
    for rank, result in enumerate(image_results, start=1):
        image_id = html.escape(result.record_id)
        metadata = result.metadata or {}
        example_ids = metadata.get("example_ids", [])
        if isinstance(example_ids, list):
            linked_examples = ", ".join(str(item) for item in example_ids)
        else:
            linked_examples = str(example_ids)
        content.append(
            f'<li><strong>{rank}. {image_id}</strong> '
            f'<span class="distance">Distance: {result.distance:.4f}</span>'
            f'<img class="neighbor-image" loading="lazy" '
            f'src="images/{image_id}.jpg" alt="Retrieved pathology image">'
            f"<p>Associated training examples: "
            f"{html.escape(linked_examples)}</p></li>"
        )
    content.extend(["</ol></section>", "</div></div></details>"])
    return "\n".join(content)


def _write_report_start(stream: Any, split: str, top_k: int) -> None:
    escaped_split = html.escape(split)
    stream.write(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>PathVQA {escaped_split} retrieval review</title>"
        "<style>"
        "body{font:15px/1.5 system-ui,sans-serif;max-width:1300px;"
        "margin:2rem auto;padding:0 1rem;color:#222}"
        "header{position:sticky;top:0;background:#fff;padding:.8rem 0;"
        "border-bottom:1px solid #ccc;z-index:2}"
        "input{width:min(700px,90%);padding:.6rem}"
        ".case{border-bottom:1px solid #ddd;padding:.7rem 0}"
        "summary{cursor:pointer;font-weight:600}"
        ".case-body{padding:.5rem 1rem}"
        ".columns{display:grid;grid-template-columns:1fr 1fr;gap:1.5rem}"
        "section{min-width:0}li{margin:0 0 1rem}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f4f4;"
        "padding:.7rem;border-radius:4px}"
        ".distance{color:#555;margin-left:.5rem;font-size:.9em}"
        ".query-image,.neighbor-image{display:block;max-width:320px;"
        "max-height:320px;object-fit:contain;background:#eee;margin:.5rem 0}"
        "@media(max-width:800px){.columns{grid-template-columns:1fr}}"
        "</style></head><body><header>"
        f"<h1>PathVQA {escaped_split} retrieval review</h1>"
        f"<p>Top {top_k} results per modality. Review relevance manually; "
        "the reference answer is shown only for comparison.</p>"
        '<label>Filter by question: <input id="filter" type="search" '
        'placeholder="Type to filter examples"></label></header><main>'
        "<script>"
        "document.addEventListener('DOMContentLoaded',()=>{"
        "const input=document.getElementById('filter');"
        "input.addEventListener('input',()=>{const term=input.value.toLowerCase();"
        "document.querySelectorAll('.case').forEach(item=>{"
        "item.hidden=!item.dataset.search.includes(term);});});});"
        "</script>"
    )


def _write_report_end(stream: Any) -> None:
    stream.write("</main></body></html>")


def _save_training_neighbor_images(
    image_ids: set[str],
    asset_directory: Path,
    split: str,
    cache_dir: str | None,
    repository: str,
    streaming: bool,
) -> None:
    pending = set(image_ids)
    if not pending:
        return

    examples = iter_pathvqa_examples(
        split=split,
        cache_dir=cache_dir,
        dataset_repository=repository,
        streaming=streaming,
    )
    for example in examples:
        image_id = image_id_from_pixels(example.image)
        if image_id in pending:
            save_thumbnail(example.image, asset_directory / f"{image_id}.jpg")
            pending.remove(image_id)
            if not pending:
                break

    if pending:
        missing = ", ".join(sorted(pending)[:5])
        raise RuntimeError(
            f"could not resolve {len(pending)} retrieved training images; "
            f"first missing IDs: {missing}"
        )


def evaluate_retrieval(
    config: Mapping[str, Any],
    split: str,
    top_k: int,
    output_directory: str | Path,
    limit: int | None = None,
) -> EvaluationSummary:
    if not split.strip():
        raise ValueError("split must be a non-empty string")
    if top_k < 1:
        raise ValueError("top_k must be greater than zero")
    if limit is not None and limit < 1:
        raise ValueError("limit must be greater than zero")

    dataset_config = _section(config, "dataset")
    embedding_config = _section(config, "embedding")
    batch_size = embedding_config.get("batch_size")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("embedding batch_size must be a positive integer")
    repository = _required_string(dataset_config, "repository")
    training_split = _required_string(dataset_config, "index_split")
    cache_dir = dataset_config.get("cache_dir")
    if cache_dir is not None and not isinstance(cache_dir, str):
        raise ValueError("dataset cache_dir must be a string")
    streaming = dataset_config.get("streaming", False)
    if not isinstance(streaming, bool):
        raise ValueError("dataset streaming must be a boolean")

    destination = Path(output_directory)
    asset_directory = destination / "images"
    destination.mkdir(parents=True, exist_ok=True)
    asset_directory.mkdir(parents=True, exist_ok=True)
    report_path = destination / "index.html"

    examples: Iterable[PathVQAExample] = iter_pathvqa_examples(
        split=split,
        cache_dir=cache_dir,
        dataset_repository=repository,
        streaming=streaming,
    )
    if limit is not None:
        examples = islice(examples, limit)

    retriever = create_retriever(dict(config))
    count = 0
    training_image_ids: set[str] = set()
    with report_path.open("w", encoding="utf-8") as report:
        _write_report_start(report, split, top_k)
        for batch in _batches(examples, batch_size):
            text_results = retriever.search_texts(
                [example.question for example in batch],
                n_results=top_k,
            )
            image_results = retriever.search_images(
                [example.image for example in batch],
                n_results=top_k,
            )
            if len(text_results) != len(batch) or len(image_results) != len(batch):
                raise RuntimeError("retriever returned an unexpected number of results")

            for example, text_neighbors, image_neighbors in zip(
                batch,
                text_results,
                image_results,
            ):
                query_image_id = image_id_from_pixels(example.image)
                save_thumbnail(
                    example.image,
                    asset_directory / f"{query_image_id}.jpg",
                )
                training_image_ids.update(
                    neighbor.record_id for neighbor in image_neighbors
                )
                report.write(
                    _render_case(
                        example,
                        text_neighbors,
                        image_neighbors,
                        query_image_id,
                    )
                )
                count += 1
        _write_report_end(report)

    _save_training_neighbor_images(
        training_image_ids,
        asset_directory,
        split=training_split,
        cache_dir=cache_dir,
        repository=repository,
        streaming=streaming,
    )
    return EvaluationSummary(
        examples=count,
        split=split,
        top_k=top_k,
        report_path=report_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a visual qualitative review of held-out retrieval."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--split", default="test", help="Held-out dataset split.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/examples/retrieval-review"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional limit for a small smoke run; omit to evaluate the full split.",
    )
    arguments = parser.parse_args()

    summary = evaluate_retrieval(
        load_config(arguments.config),
        split=arguments.split,
        top_k=arguments.top_k,
        output_directory=arguments.output_dir,
        limit=arguments.limit,
    )
    print(
        f"Wrote {summary.examples} {summary.split} examples with top-{summary.top_k} "
        f"results per modality to {summary.report_path}."
    )


if __name__ == "__main__":
    main()
