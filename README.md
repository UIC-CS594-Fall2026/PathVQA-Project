# PathVQA RAG: Pathology Visual Question Answering with a Vector Database

CS 594 Vector Databases, Fall 2026, UIC

**Research question.** If an LLM cannot see a pathology image, does giving it
question/answer pairs from *similar* images help it answer questions about the new
image? Which way of finding "similar" works best: by image, by text, or both? And how
much does approximate nearest-neighbour search (HNSW) change the final answers,
compared with exact search?

---

## 1. System architecture and implementation choices

### Pipeline
```
PathVQA ─► 1. prepare_data ─► 2. embed ─► 3. index_study ─► 4. retrieval ─► 5. generation ─► 6. scoring

NCT-CRC-HE-100K ─► 7. embed_large ─► 8. index_scaling        (separate scaling study)
```
`main.py` runs steps 1–6 in order; steps 7–8 run when named. Each step is one file in `src/` with a `run()`
function, and steps pass results to each other through files in `data/` and `outputs/`.
Every step runs in its own Python process; this keeps PyTorch and FAISS from loading
two copies of OpenMP into one process, which crashes on macOS.

### How one question is answered
1. The test image and the test question are each turned into a PLIP vector.
2. **Image search:** test image vector → nearest train image vectors (top 50).
3. **Text search:** question vector → nearest train caption vectors (top 50).
4. **Hybrid:** the two lists are merged with Reciprocal Rank Fusion
   (score = Σ 1 / (60 + rank)); images ranked well in both lists rise to the top.
5. The top 5 train images become the context. Each is written as its own
   question/answer pairs ("Q: … A: … | Q: … A: …").
6. The LLM gets the 5 cases and the question, never the image, and answers with
   "yes"/"no" or a 1–5 word phrase.

### Steps and implementation choices
| Step | File | What it does | Key choices |
|---|---|---|---|
| 1 | `prepare_data.py` | Groups PathVQA rows into unique images, builds captions | Images identified by an md5 hash of their pixels (19,654 train rows → 2,599 images; 6,719 test rows → 858 images). Train is the database, the official test split is the queries; test images found in train are dropped. PathVQA has no captions, so each train image gets a **facts caption**: open-ended answers first, then questions answered "yes"; "no" answers are dropped because they describe what the image is *not*. |
| 2 | `embed.py` | PLIP embeddings, near-duplicate removal | **PLIP** (`vinid/plip`), a CLIP model trained on pathology images, so images and text share one 512-d space. Vectors are L2-normalized, so dot product = cosine similarity. A test image is a near-duplicate if some train image has PLIP cosine ≥ 0.90 **and** 64×64 grayscale pixel correlation ≥ 0.85 (both, because similar content is not the same picture); 27 test images dropped (858 → 831; 6,719 → 6,493 questions). |
| 3 | `index_study.py` | Exact vs HNSW vs IVF | Exact brute-force top 10 is the ground truth. **HNSW** via hnswlib (the library inside Chroma); **IVF** via FAISS `IndexIVFFlat` as a comparison. Each setting built with 3 seeds and averaged; latency measured single-threaded, one query at a time. Picks high / medium / low HNSW settings for step 5. |
| 4 | `retrieval.py` | Vector database + retrieval quality | **Chroma**, two collections (`train_images`, `train_captions`) with shared IDs (the image hash), cosine distance, built with the "high" HNSW setting. |
| 5 | `generation.py` | Asks the LLM | **gpt-4o-mini** via OpenRouter, temperature 0. One prompt template for all conditions; only the reference-cases block changes. Answers saved as they arrive, so reruns skip finished questions. |
| 6 | `scoring.py` | Scores answers, statistics, plots | No LLM calls, free to rerun. |
| 7 | `embed_large.py` | PLIP embeddings of 100,000 extra pathology images | **NCT-CRC-HE-100K** (H&E colorectal tissue patches, CC BY 4.0). Saved in chunks of 10,000, so a stopped run resumes. |
| 8 | `index_scaling.py` | Exact vs HNSW vs IVF at 10k / 30k / 99k vectors | 1,000 held-out images as queries. HNSW M ∈ {8, 16, 32}, efConstruction 100, ef 10–256; IVF nlist ∈ {½√N, √N, 2√N}, nprobe up to nlist/4. Reports the fastest setting reaching recall@10 ≥ 0.95 at each size. |

Shared code: `config.py` holds every setting (paths, models, top-k = 5, fusion depth
= 50, sample size = 300, API key from `.env`); `search_utils.py` holds the search tools
used by several steps (exact search, HNSW, IVF, recall, timing, RRF, Chroma search).

### Project structure
```
pathvqa-rag/
├── main.py                  runs the pipeline
├── .env                     your OpenRouter API key (not in Git)
├── .gitignore
├── requirements.txt
├── README.md
├── src/
│   ├── config.py            all settings
│   ├── search_utils.py      shared search tools
│   ├── prepare_data.py      step 1
│   ├── embed.py             step 2
│   ├── index_study.py       step 3
│   ├── retrieval.py         step 4
│   ├── generation.py        step 5
│   ├── scoring.py           step 6
│   ├── embed_large.py       step 7
│   └── index_scaling.py     step 8
├── configs/
│   └── answer_synonyms.json organ → body system table for the lenient score
├── data/                    created by the pipeline (not in Git)
│   ├── train_entries.pkl, test_entries.pkl, test_questions.csv
│   ├── embeddings.npz, test_entries_final.pkl, test_questions_final.csv
│   ├── chroma/              the vector database
│   └── large/               NCT-CRC-HE-100K embeddings, in chunks
└── outputs/                 results
    ├── index_sweep.csv, index_recall_latency.png, hnsw_downstream_settings.json
    ├── retrieval_all.csv, retrieval_generic.csv, retrieval_descriptive.csv
    ├── gen_<condition>_n300_k5.csv     LLM answers, one file per condition
    ├── gen_summary.csv, gen_significance.csv, gen_hnsw_downstream_summary.csv, gen_hnsw_downstream.png
    └── index_sweep_<size>.csv, scaling_summary.csv, scaling_plot.png
```

---

## 2. Installation and dependencies

Requires Python 3.10–3.12 and an [OpenRouter](https://openrouter.ai) API key (step 5 only).

```bash
cd pathvqa-rag
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
In VS Code: **Cmd/Ctrl+Shift+P → "Python: Select Interpreter"** → choose the one in `venv`.

Create a file named `.env` in the `pathvqa-rag` folder:
```
OPENROUTER_API_KEY=sk-or-your-key-here
```
`.env` is listed in `.gitignore`, so the key is never committed.

| Package | Used for |
|---|---|
| `torch`, `transformers` | Running PLIP |
| `datasets`, `pillow` | Loading PathVQA and its images |
| `numpy`, `pandas` | Vectors and result tables |
| `chromadb` | The vector database |
| `hnswlib` | HNSW index study |
| `faiss-cpu` | IVF index study |
| `openai`, `python-dotenv` | Calling the LLM through OpenRouter; reading `.env` |
| `scipy` | Significance tests |
| `matplotlib` | Plots |

Step 2 uses an NVIDIA or Apple Silicon GPU if available, otherwise the CPU (slower,
still fine). On Windows, `hnswlib` may need "Microsoft C++ Build Tools" to install.

---

## 3. Running the system

```bash
python3 main.py                      # run every step, in order
python3 main.py scoring              # run one step
python3 main.py retrieval scoring    # run several steps (always in pipeline order)
python3 main.py embed_large index_scaling   # the scaling study
```
Step names: `prepare_data`, `embed`, `index_study`, `retrieval`, `generation`, `scoring`,
`embed_large`, `index_scaling`.

- Run the full pipeline once first; each step reads files saved by the earlier steps.
- The first run downloads PathVQA and PLIP from Hugging Face.
- Step 5 makes 2,100 LLM calls (300 questions × 7 runs). Answers are saved as they
  arrive, so if it stops it can be restarted without paying for the same calls again.
- `embed_large` downloads about 15 GB and takes 1–2 hours on a laptop; it can be
  stopped and rerun, and continues from the last saved chunk.
- If a step fails, `main.py` stops and prints the command to resume from that step.
- All results are written to `outputs/`.

---

## 4. Evaluation methodology and experimental results

### 4.1 Index study (exact vs HNSW vs IVF)
**Method.** For every test query (831 images, 2,849 unique questions), exact
brute-force search over the 2,599 train vectors gives the true top 10. Each index
setting is scored by **recall@10** against it. Two versions are reported: *strict*
(same IDs) and *tie-aware* (as similar as the true 10th result). Tie-aware recall is
needed because 937 train images (36.1%) share an identical facts caption with another
image, so their caption vectors tie. Query latency is measured single-threaded, one
query at a time, together with build time and index size.
- HNSW: M ∈ {2, 4, 8, 16, 32}, efConstruction ∈ {10, 100}, efSearch from 10 to 256
- IVF: nlist ∈ {16, 32, 64, 128}, nprobe from 1 up to nlist

**Results.** Exact search takes about 70 µs per image query and 67 µs per text query.
The table shows the fastest setting of each index that reaches a given tie-aware
recall@10 (averaged over 3 builds; full results in `outputs/index_sweep_avg.csv`,
plot in `outputs/index_recall_latency.png`).

| Queries | Target recall | HNSW: fastest setting | IVF: fastest setting |
|---|---|---|---|
| image | ≥ 0.90 | 0.916 at 57 µs (M=8, efC=100, ef=10) | 0.901 at **14 µs** (nlist=64, nprobe=4) |
| image | ≥ 0.95 | 0.953 at 70 µs (M=32, efC=100, ef=10) | 0.954 at **20 µs** (nlist=32, nprobe=4) |
| image | ≥ 0.99 | 0.992 at 108 µs (M=8, efC=100, ef=32) | 0.994 at **34 µs** (nlist=32, nprobe=8) |
| text | ≥ 0.90 | 0.902 at 92 µs (M=8, efC=100, ef=24) | 0.924 at **34 µs** (nlist=128, nprobe=16) |
| text | ≥ 0.95 | 0.951 at 143 µs (M=16, efC=100, ef=32) | 0.966 at **51 µs** (nlist=64, nprobe=16) |
| text | ≥ 0.99 | 0.994 at 361 µs (M=16, efC=100, ef=128) | 0.996 at **88 µs** (nlist=64, nprobe=32) |

| | HNSW | IVF |
|---|---|---|
| Build time | 0.10–0.86 s | 0.005–0.010 s |
| Index size | 5.31–5.90 MB (grows with M) | 5.25–5.48 MB |

- **IVF beats HNSW at every recall level on this data**, by about 3–4× in query time,
  and builds about 100× faster. Sizes are similar because both mostly store the raw
  vectors (2,599 × 512 floats ≈ 5.2 MB); HNSW's links add up to ~0.7 MB at M=32.
- **HNSW is no faster than brute force here.** At 95% recall it matches exact search on
  images (70 µs) and is twice as slow on text. With only 2,599 vectors, scanning
  everything is one fast matrix multiplication, while HNSW pays a cost for every hop
  through the graph. IVF wins because scanning a few clusters is the same fast
  operation on a fraction of the data. HNSW's advantage is expected only at much
  larger scales (millions of vectors).
- **Build quality matters for HNSW.** efConstruction = 100 is far better than 10 for
  small M (image, M=2, ef=256: recall 0.93 vs 0.65), and very small graphs (M=2) vary
  between builds.
- **Text queries are harder than image queries** for both indexes: the text vectors
  are tightly bunched, because many questions are worded almost identically and many
  captions are identical. Ties also explain why *strict* recall on text stays at 0.971
  even when IVF scans every cluster, which is why tie-aware recall is reported.
- Chroma uses HNSW, so the main system uses HNSW; IVF is evaluated as a comparison only.

### 4.2 Retrieval quality
**Method.** Open-ended test questions only. A retrieved train image is **relevant** if
the correct answer appears as a whole phrase in its facts caption. 822 of 3,233
open questions (25%) have an answer that appears in no train image; no retrieval
method can succeed on them, so they are excluded (2,411 remain). Metrics on the top 10:
Hit@k (any relevant in top k), P@k, R@k and MRR@10, against an exact random baseline.
Questions are also split into **generic** (asked 20+ times in train, e.g. "what is
present?") and **descriptive**.

**Results (Hit@5 / MRR@10).**

| Method | All (n = 2,411) | Generic (n = 2,076) | Descriptive (n = 335) |
|---|---|---|---|
| image → images | **0.675** / **0.566** | **0.725** / **0.610** | 0.361 / 0.294 |
| question → captions | 0.071 / 0.063 | 0.040 / 0.037 | 0.263 / 0.220 |
| hybrid (RRF) | 0.616 / 0.425 | 0.647 / 0.441 | **0.427** / **0.325** |
| image → captions | 0.249 / 0.176 | 0.274 / 0.195 | 0.096 / 0.060 |
| random | 0.133 / 0.078 | 0.146 / 0.084 | 0.054 / 0.039 |

Chroma matches exact search closely (recall@50 0.9999 for images, 0.9975 for text).
Image retrieval is best overall. Text retrieval is no better than random on generic
questions: the 2,076 generic questions produce only 12 distinct top-10 lists, because
their wording is nearly identical. Text helps only on descriptive questions, where
hybrid is best.

### 4.3 Answer quality (RAG)
**Method.** 300 test questions (150 yes/no, 150 open; fixed seed) under four conditions:
`no_context`, `image`, `text`, `hybrid` (top 5 cases each). Answers are lowercased,
punctuation and articles removed. Yes/no: accuracy (first word). Open: exact match
(EM), token F1, "contains" (true answer appears in the prediction), and "lenient"
(also correct when the prediction names the organ and the answer names its body system,
or the other way round, e.g. lung ↔ respiratory, using `configs/answer_synonyms.json`). Conditions are
compared pairwise on the same questions with the **McNemar test** and 95% **bootstrap
confidence intervals**. No-LLM baselines: always "yes", and the most common train
answer for the same question. Answers in `outputs/gen_*_n300_k5.csv` (gpt-4o-mini via
OpenRouter, temperature 0, regenerated Dec 2026).

**Results.**

| Condition | Yes/no acc | Open EM | Open F1 | Open contains | Open lenient |
|---|---|---|---|---|---|
| no_context | 0.507 | 0.000 | 0.021 | 0.013 | 0.000 |
| image | 0.767 | **0.247** | **0.267** | **0.260** | **0.313** |
| text | 0.693 | 0.013 | 0.028 | 0.027 | 0.013 |
| hybrid | **0.780** | 0.140 | 0.164 | 0.153 | 0.167 |

| Comparison | Yes/no difference (p) | Open EM difference (p) |
|---|---|---|
| image vs no_context | +0.260 (p < 0.001) | +0.247 (p < 0.001) |
| hybrid vs no_context | +0.273 (p < 0.001) | +0.140 (p < 0.001) |
| text vs no_context | +0.187 (p < 0.001) | +0.013 (p = 0.50, n.s.) |
| image vs hybrid | −0.013 (p = 0.85, n.s.) | +0.107 (p < 0.001) |

- **Retrieved context helps.** Without context the LLM is at chance on yes/no and gets
  no open question exactly right. With image cases, open EM rises to 25%.
- **Exact match undercounts.** With lenient matching, image-retrieval answers rise from
  24.7% to 31.3% correct: 10 of the 150 open answers named the right organ or body system
  in a different form than the gold answer (e.g. "lung" for "respiratory").
- **Image is the best context source.** Hybrid ties image on yes/no but is
  significantly worse on open questions; the weak text ranking pushes useful cases out
  of the top 5.
- **The LLM answers open questions by reading the answer from the cases.** Open EM is
  0 whenever the answer is not in the 5 retrieved cases. Image retrieval puts it there
  for 51% of open questions (EM 0.49 when present), hybrid 42%, text 4%.
- **Yes/no context effects are partly wording.** Without context the LLM answers "yes"
  only 13% of the time (truth: 47%). The most common train answer for the same question
  scores 0.653 with no LLM, and 0.92 on generic yes/no questions, where text context
  also scores high (0.885, n = 26).

### 4.4 Effect of approximate search on answers
**Method.** The hybrid condition is rerun with lower-quality HNSW settings, chosen by
how much their hybrid top 5 overlaps with the exact-search top 5. The normal setting is
also run a second time to measure the LLM's own variation. Settings are compared with
McNemar tests against the high setting.

| HNSW setting | Overlap with exact top 5 | Yes/no acc | Open EM | p vs high (yes/no / open) |
|---|---|---|---|---|
| high | 0.979 | 0.780 | 0.140 | — |
| medium | 0.794 | 0.780 | 0.133 | 1.00 / 1.00 |
| low | 0.433 | 0.687 | 0.120 | **0.016** / 0.69 |
| high, rerun | 0.979 | 0.787 | 0.160 | 1.00 / 0.25 |

Answers are robust to moderate approximation: at about 80% overlap nothing changes
significantly. At about 43% overlap, yes/no accuracy drops significantly (0.780 →
0.687). The rerun shows the LLM's own variation is negligible.

### 4.5 Scaling: when does indexing pay off?
**Method.** The PathVQA database is too small to show why vector indexes exist, so a
separate study uses 100,000 H&E tissue patches from NCT-CRC-HE-100K (Kather et al.,
2018; CC BY 4.0), embedded with the same PLIP model. 1,000 random images are held out as
queries; databases of 10,000, 30,000 and 99,000 vectors are built from the rest. For each
size and index, the table reports the fastest setting that reaches recall@10 ≥ 0.95
against exact search (`outputs/scaling_summary.csv`; every setting is in
`outputs/index_sweep_<size>.csv`).

![Query time vs database size](outputs/scaling_plot.png)

| Vectors | Exact | HNSW (setting, recall) | IVF (setting, recall) | HNSW build | IVF build |
|---|---|---|---|---|---|
| 10,000 | 580 µs | 71 µs (M=8, ef=16; 0.975) | **27 µs** (nlist=100, nprobe=4; 0.972) | 2.7 s | 0.03 s |
| 30,000 | 2,785 µs | 94 µs (M=8, ef=16; 0.961) | **44 µs** (nlist=173, nprobe=4; 0.961) | 9.7 s | 0.15 s |
| 99,000 | 9,234 µs | 140 µs (M=16, ef=16; 0.968) | **82 µs** (nlist=314, nprobe=4; 0.964) | 46.6 s | 0.68 s |

- **Brute force grows linearly with the data:** about 16× slower from 10k to 99k vectors.
- **Both indexes grow far more slowly.** At 99,000 vectors HNSW is 66× faster than brute
  force and IVF 112×. This is the gap that makes indexing worthwhile; at 2,599 vectors
  (section 4.1) HNSW was no faster than brute force.
- **IVF is still faster here, but the gap is closing.** HNSW is 2.6× slower than IVF at
  10k, 2.1× at 30k and 1.7× at 99k. HNSW query time grew 2× over a 10× larger database,
  IVF's 3× (with nlist ≈ √N and a fixed nprobe, IVF scans a share of the data that shrinks
  only with √N). If the trend continued, the two would meet around a few million vectors;
  this is an extrapolation, not a measurement.
- **IVF builds about 70× faster.** At 99,000 vectors HNSW takes 47 s to build, IVF under
  1 s. Both indexes are about the size of the raw vectors (193 MB); HNSW's graph adds 7%.

---

## 5. Known limitations

- **Retrieval ceiling.** 25% of open-ended test answers appear in no train image, so no
  retrieval method can supply them, and the LLM never answered those correctly.
- **No real captions.** PathVQA has no image descriptions, so captions are built from
  question/answer pairs. The same facts strings are used to judge retrieval relevance.
  This does not leak answers, because queries are only the image or the question and
  test images are never in the database, but relevance is only as good as these strings.
- **Text retrieval mostly uses question wording.** It never looks at the image, and
  generic questions all retrieve the same cases. Its gains on yes/no come from wording
  patterns in PathVQA, not from understanding the slide.
- **The LLM never sees the image.** It reads answers off similar cases rather than
  doing pathology reasoning, and when cases contain several answers it picks the right
  one only about half the time.
- **Small evaluation sample.** 300 questions, with some groups small (26 generic yes/no
  questions), so their confidence intervals are wide. Only one LLM, one prompt and
  k = 5 were tested.
- **Strict scoring.** Exact match and token F1 count synonyms and equivalent phrasings
  as wrong. The lenient score only covers organ ↔ body-system pairs from a hand-written
  table; there is no expert or human evaluation.
- **Database size.** The RAG database has only 2,599 vectors, where brute force is
  already fast. The scaling study goes to 99,000 vectors, still below the millions where
  HNSW is usually expected to overtake IVF; it uses a different image set (colorectal
  tissue patches), one build per setting, and latency from one machine (single thread,
  including Python call overhead). IVF with large nlist has few vectors per cluster to
  train k-means on at the small sizes (FAISS warns about this).
- **The low HNSW setting varies between builds.** With very small M, graph quality
  depends on the random build; a previous run gave 53% overlap and no significant drop.
- **Fixed thresholds.** PLIP truncates text at 77 tokens, so long captions are cut.
  The near-duplicate thresholds were chosen by inspecting examples, not tuned
  systematically.
