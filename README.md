# CS 594: Vector Databases — Programming Project

**University of Illinois Chicago | Fall 2026**

**Instructor:** A. Asudeh

**Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

## Project: VectorDB + RAG for Pathology

Pathology images contain rich visual information but often have limited descriptive metadata.

The goal of this programming project is to investigate whether existing image descriptions, combined with vector similarity search and retrieval-augmented generation (RAG), can provide useful descriptive information about pathology images.

Students will develop a system that integrates vector embeddings, vector database retrieval, and RAG to explore this question.

## Suggested Resources

**Dataset: PathVQA**

- 4,998 pathology images
- 32,799 question-answer pairs
- Derived from pathology textbooks and the Pathology Education Informational Resource (PEIR)

Dataset: https://huggingface.co/datasets/flaviagiammarino/path-vqa

**Embedding model: PLIP**

Pathology Language-Image Pretraining (PLIP) is a candidate model for generating pathology image embeddings.

Repository: https://github.com/pathologyfoundation/plip

These resources are recommended starting points. The implementation design and evaluation methodology should be documented by each team.

## Implemented So Far

- PathVQA is loaded from Hugging Face using the configured split.
- PLIP creates image embeddings and embeddings for each question-and-answer pair.
- Image and text vectors are stored in separate persistent Chroma collections, using the configured L2 distance metric.
- Repeated images are deduplicated by hashing their decoded RGB pixels; image metadata links each image to its QA example IDs.
- The default index split is `train`, and dataset loading is configured for streaming.

## Setup and Build the Index

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

Build both collections:

```bash
python -m scripts.build_index
```

The script reads settings from `configs/default.yaml`. Use `--config PATH` to provide another config file, or `--limit N` to build a small index in empty collections for a smoke test.

Search the question-and-answer collection with text:

```bash
python -m scripts.query --text "What does this image show?" --top-k 5
```

Search the image collection with an image file:

```bash
python -m scripts.query --image path/to/pathology-image.jpg --top-k 5
```

Use `--split train` to filter results by split. Chroma reports L2 distances, where smaller values indicate closer vectors.

## Qualitative Retrieval Review

Generate a visual review of every example in the held-out test split:

```bash
python -m scripts.evaluate_retrieval --split test --top-k 5
```

Open `outputs/examples/retrieval-review/index.html` in a browser to inspect each test question and reference answer, its text-retrieval neighbors, and the query/retrieved image thumbnails. Text searches use the question only; the reference answer is displayed for review and is not part of the query. The test examples are never added to Chroma. Use `--limit N` for a small smoke run; omit it to process the full split. Generated review files are local outputs and are not tracked by Git.

Run the unit tests with:

```bash
python -m pytest -q tests
```

## Project Documentation

Each team should update this README with:

- Team members and responsibilities
- System architecture and implementation choices
- Installation instructions and dependencies
- Instructions for running the system
- Evaluation methodology and experimental results
- Known limitations

## Academic Integrity and LLM Usage

All submitted work must be original.

Students must explicitly document how they used LLMs. LLMs may be used to understand concepts, locate and understand papers, and assist with syntax-level issues. LLM-generated algorithm designs and vibe coding are not permitted.

Refer to the course syllabus and slides for the complete academic integrity and late-submission policies.
