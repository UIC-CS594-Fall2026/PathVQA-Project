# AI Usage Disclosure

## Tools

Claude Opus was used for concept explanations, design discussions, debugging, result interpretation, and documentation 

## Project Evolution

- **October:** Planned the project: PathVQA train split as the database, test split as queries, PLIP embeddings, Chroma as the vector database, and four ways to give the LLM context (none, image, text, hybrid).
- **November:** Built the pipeline in a Colab notebook: duplicate and near-duplicate image removal, "facts" captions, an HNSW recall-vs-speed study, retrieval metrics, and 300 test questions answered under each condition. Then reorganized it into a script pipeline run locally, added an IVF comparison, and wrote the README.
- **December:** Extended the project: a lenient score (organ ↔ body system), regenerated LLM answers, and a scaling study on 100,000 extra pathology images to see how exact search, HNSW and IVF behave as the database grows. Running open models on Chameleon Cloud was planned and postponed.

**What was tested:** image vs text vs hybrid retrieval; whether retrieved cases improve LLM answers; HNSW vs IVF speed and recall; whether approximate search changes the answers; how query time grows with database size.

## Usage Summary

| Month | What the AI did | Files affected | How I verified / modified it |
|---|---|---|---|
| Oct | Discussed design options and trade-offs: dataset split, deduplication, captions, retrieval conditions, prompt and evaluation metrics | None | I made the design choices; recorded in the project plan |
| Nov | Explained the concepts (embeddings, PLIP, cosine similarity, HNSW and IVF parameters, RRF fusion, McNemar test); reorganized the notebook into the script pipeline and added the IVF comparison; diagnosed the macOS PyTorch/FAISS crash; helped interpret results and draft the README | `main.py`, `src/*.py`, `README.md` | Worked through each step's explanation, ran the full pipeline locally, and checked results against the notebook and my output files |
| Dec | Added the lenient score, synonym table and scaling-study scripts; explained git setup; interpreted the new results and updated the README | `src/scoring.py`, `src/embed_large.py`, `src/index_scaling.py`, `configs/answer_synonyms.json`, `.gitignore`, `README.md`, `AI_USAGE.md` | Ran the code on my machine, checked the outputs, ran all git commands myself, and reviewed the final wording |
