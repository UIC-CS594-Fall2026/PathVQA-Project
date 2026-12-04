# AI Usage Disclosure

## Tools

| Tool | Model | Used for |
|---|---|---|
| Claude (claude.ai) | Claude Opus | Concept explanations, design discussions, code, debugging, result interpretation, documentation |

Note: PLIP (embeddings) and gpt-4o-mini via OpenRouter (answer generation) are **components of the system**, not tools used to develop it.

## Project Evolution

- **October:** Planned the project: PathVQA train split as the database, test split as queries, PLIP embeddings, Chroma as the vector database, and four ways to give the LLM context (none, image, text, hybrid).
- **November:** Built the pipeline in a Colab notebook: duplicate and near-duplicate image removal, "facts" captions, an HNSW recall-vs-speed study, retrieval metrics, and 300 test questions answered under each condition. Then reorganized it into a script pipeline run locally, added an IVF comparison, and wrote the README.
- **December:** Extended the project: a lenient score (organ ↔ body system), regenerated LLM answers, and a scaling study on 100,000 extra pathology images to see how exact search, HNSW and IVF behave as the database grows. Running open models on Chameleon Cloud was planned and postponed.

**What was tested:** image vs text vs hybrid retrieval; whether retrieved cases improve LLM answers; HNSW vs IVF speed and recall; whether approximate search changes the answers; how query time grows with database size.

## Usage Summary

| Month | Area | What the AI did | Files affected | How I verified / modified it |
|---|---|---|---|---|
| Oct | Planning and design | Discussed options and trade-offs (dataset split, deduplication, captions, retrieval conditions, prompt, evaluation metrics) | None | I made the design choices; recorded in the project plan |
| Nov | Concepts | Explained embeddings, PLIP, cosine similarity, HNSW and IVF and their parameters (M, efConstruction, efSearch, nlist, nprobe), RRF fusion, McNemar test | None | Worked through each step's explanation before moving on |
| Nov | Code | Reorganized the notebook into the script pipeline (`main.py`, `src/`), added the IVF comparison, explained each step | `main.py`, `src/*.py` | Ran the full pipeline locally; results matched the notebook |
| Nov | Debugging | Diagnosed the macOS crash from PyTorch and FAISS loading two copies of OpenMP (fixed by running each step in its own process) | `main.py` | Reran the pipeline end to end |
| Nov | Results and documentation | Helped interpret results and drafted/edited the README | `README.md` | Checked every number against my output files |
| Dec | Code | Added the lenient score and synonym table, and the scaling-study scripts | `src/scoring.py`, `configs/answer_synonyms.json`, `src/embed_large.py`, `src/index_scaling.py` | Ran them on my machine and checked the outputs |
| Dec | Git and setup | Explained cloning, tagging, committing and `.gitignore` | `.gitignore` | I ran all git commands myself |
| Dec | Results and documentation | Interpreted the new results and shortened the README | `README.md`, `AI_USAGE.md` | Reviewed the final wording |

All experiments were run by me, and I chose what to report.
