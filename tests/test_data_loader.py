from PIL import Image
import pytest

import src.data_loader as data_loader


def test_iter_pathvqa_examples_yields_rows_and_passes_load_options(monkeypatch, tmp_path):
    rows = [
        {
            "image": Image.new("RGB", (2, 2)),
            "question": " What is shown? ",
            "answer": " A tissue sample. ",
        }
    ]
    calls = []

    def fake_load_dataset(repository, **options):
        calls.append((repository, options))
        return rows

    monkeypatch.setattr(data_loader, "load_dataset", fake_load_dataset)

    examples = list(data_loader.iter_pathvqa_examples("train", tmp_path))

    assert calls == [
        (
            "flaviagiammarino/path-vqa",
            {
                "split": "train",
                "streaming": False,
                "cache_dir": str(tmp_path),
            },
        )
    ]
    assert len(examples) == 1
    assert examples[0].example_id == "train-000000"
    assert examples[0].question == " What is shown? "
    assert examples[0].answer == " A tissue sample. "


def test_iter_pathvqa_examples_rejects_rows_missing_required_fields(monkeypatch):
    monkeypatch.setattr(data_loader, "load_dataset", lambda *args, **kwargs: [{}])

    with pytest.raises(ValueError, match="missing required fields: answer, image, question"):
        list(data_loader.iter_pathvqa_examples("train"))


def test_iter_pathvqa_examples_rejects_invalid_images(monkeypatch):
    row = {"image": None, "question": "What is shown?", "answer": "Tissue"}
    monkeypatch.setattr(data_loader, "load_dataset", lambda *args, **kwargs: [row])

    with pytest.raises(TypeError, match="invalid image"):
        list(data_loader.iter_pathvqa_examples("test"))
