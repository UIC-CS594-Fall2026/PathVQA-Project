# PathVQA RAG: Pathology Visual Question Answering with a Vector Database

**Done by:** Angela Santhosh George

---

**Research Question.** If an LLM cannot see a pathology image, does giving it
question/answer pairs from *similar* images help it answer questions about the new
image? Which way of finding "similar" works best: by image, by text, or both? And how
much does approximate nearest-neighbour search (HNSW) change the final answers,
compared with exact search?

---

## 1. System Architecture and Implementation Choices

### Pipeline
```
Main pipeline:  prepare_data → embed → index_study → retrieval → generation → scoring
Scaling study:  embed_large → index_scaling   (same search methods on 100,000 extra images)
```
### How a Question is Answered
1. The test image and the test question are each turned into a PLIP vector.
2. **Image search:** test image vector → nearest train image vectors (top 50).
3. **Text search:** question vector → nearest train caption vectors (top 50).
4. **Hybrid:** the two lists are merged with Reciprocal Rank Fusion
   (score = Σ 1 / (60 + rank)); images ranked well in both lists rise to the top.
5. The top 5 train images become the context. Each is written as its own
   question/answer pairs ("Q: … A: … | Q: … A: …").
6. The LLM gets the 5 cases and the question, never the image, and answers with
   "yes"/"no" or a 1–5 word phrase.

### Project Structure
```
pathvqa-rag/
├── main.py                  runs the pipeline steps in order
├── .env                     your OpenRouter API key (not in Git)
├── requirements.txt         Python packages to install
├── src/
│   ├── config.py            all settings in one place (paths, models, top-k, sample size)
│   ├── search_utils.py      shared search tools: exact search, HNSW, IVF, recall, RRF fusion
│   ├── prepare_data.py      1. loads PathVQA, removes duplicate images, builds a caption per image
│   ├── embed.py             2. turns images and text into PLIP vectors, drops near-duplicate test images
│   ├── index_study.py       3. compares exact search, HNSW and IVF on speed and recall
│   ├── retrieval.py         4. builds the Chroma database and checks how well retrieval finds answers
│   ├── generation.py        5. asks the LLM each question with and without retrieved cases
│   ├── scoring.py           6. scores the answers and tests which differences are real
│   ├── embed_large.py       7. turns 100,000 extra pathology images into vectors
│   └── index_scaling.py     8. repeats the index comparison at 10k, 30k and 99k vectors
├── configs/
│   └── answer_synonyms.json organ → body system pairs for the lenient score
├── data/                    files the pipeline creates (not in Git)
└── outputs/                 results: tables (.csv) and plots (.png)
```
**Key choices**
- **Captions:** PathVQA has no captions, so each image gets one built from its answers ("no" answers are left out).
- **Near-duplicates:** a test image is dropped if a train image matches it on both PLIP similarity (≥ 0.90) and pixels (≥ 0.85).
- **Models:** PLIP for embeddings, Chroma as the vector database, gpt-4o-mini (temperature 0) for answers.
---

## 2. Installation and Dependencies

Requires Python 3.10–3.12 and an [OpenRouter](https://openrouter.ai) API key.

```bash
cd pathvqa-rag
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Create a file named `.env` in the `pathvqa-rag` folder:
```
OPENROUTER_API_KEY=sk-or-your-key-here
```
All required packages are listed in `requirements.txt`. Install them with:
```bash
pip install -r requirements.txt
```
Step 2 uses an NVIDIA or Apple Silicon GPU if available, otherwise the CPU. On Windows, `hnswlib` may need "Microsoft C++ Build Tools" to install.

---

## 3. Running the System

```bash
python3 main.py                      # run every step, in order
python3 main.py scoring              # run one step
python3 main.py retrieval scoring    # run several steps (always in pipeline order)
python3 main.py embed_large index_scaling   # the scaling study
```
- Run the full pipeline once first; each step reads files saved by the earlier steps.
- The first run downloads PathVQA and PLIP from Hugging Face.
- Step 5 makes 2,100 LLM calls (300 questions × 7 runs). Answers are saved as they
  arrive, so if it stops it can be restarted without paying for the same calls again.
- `embed_large` downloads about 15 GB and takes 1–2 hours on a laptop; it can be
  stopped and rerun, and continues from the last saved chunk.
- If a step fails, `main.py` stops and prints the command to resume from that step.
- All results are written to `outputs/`.

---

## 4. Evaluation Methodology and Experimental Results

### 4.1 Index Study (Exact vs HNSW vs IVF)
**Method.** Exact brute-force search over the 2,599 train vectors gives the true top 10 for
every test query (831 images, 2,849 questions). Each index setting is scored by recall@10
against it, plus single-threaded query time, build time and size. Recall is *tie-aware*:
937 train images (36%) share a caption with another image, so some vectors tie.
- HNSW: M ∈ {2, 4, 8, 16, 32}, efConstruction ∈ {10, 100}, efSearch 10–256
- IVF: nlist ∈ {16, 32, 64, 128}, nprobe 1 up to nlist

**Results.** Exact search takes about 70 µs per query. Fastest setting of each index at each
recall target (averaged over 3 builds):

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
| Index size | 5.31–5.90 MB | 5.25–5.48 MB |

- **IVF beats HNSW at every recall level**: 3–4× faster queries and about 100× faster builds.
- **HNSW is no faster than brute force at this size.** With 2,599 vectors, scanning everything
  is one fast matrix multiplication; HNSW pays a cost for every hop through its graph.
- **Text queries are harder** for both indexes, because many questions and captions are
  near-identical, so the text vectors are tightly bunched.

### 4.2 Retrieval Quality
**Method.** Open-ended questions only. A retrieved train image is relevant if the correct
answer appears in its caption. 822 of 3,233 questions (25%) have an answer found in no train
image, so they are excluded (2,411 remain). Questions are split into **generic** (asked 20+
times in train, e.g. "what is present?") and **descriptive**.

**Results (Hit@5 / MRR@10).**

| Method | All (n = 2,411) | Generic (n = 2,076) | Descriptive (n = 335) |
|---|---|---|---|
| image → images | **0.675** / **0.566** | **0.725** / **0.610** | 0.361 / 0.294 |
| question → captions | 0.071 / 0.063 | 0.040 / 0.037 | 0.263 / 0.220 |
| hybrid (RRF) | 0.616 / 0.425 | 0.647 / 0.441 | **0.427** / **0.325** |
| image → captions | 0.249 / 0.176 | 0.274 / 0.195 | 0.096 / 0.060 |
| random | 0.133 / 0.078 | 0.146 / 0.084 | 0.054 / 0.039 |

Image retrieval is best overall. Text retrieval is no better than random on generic
questions, since their wording is nearly identical (2,076 questions produce only 12 distinct
result lists); it helps only on descriptive questions, where hybrid is best.

### 4.3 Answer Quality (RAG)
**Method.** 300 test questions (150 yes/no, 150 open) answered by gpt-4o-mini (temperature 0)
under four conditions: `no_context`, `image`, `text`, `hybrid` (top 5 cases each). Yes/no is
scored by accuracy; open questions by exact match (EM), token F1, "contains", and "lenient"
(EM that also accepts organ ↔ body system pairs, e.g. lung ↔ respiratory). Conditions are
compared on the same questions with the McNemar test.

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

- **Retrieved context helps.** Without it the LLM is at chance on yes/no and gets no open
  question right; with image cases, open EM rises to 25% (31% lenient).
- **Image is the best context source.** Hybrid ties it on yes/no but is worse on open
  questions, because the weak text ranking pushes useful cases out of the top 5.
- **The LLM copies answers from the cases.** Open EM is 0 whenever the answer is not in the
  5 cases; image retrieval puts it there for 51% of open questions, hybrid 42%, text 4%.

### 4.4 Effect of Approximate Search on Answers
**Method.** The hybrid condition is rerun with lower-quality HNSW settings, measured by how
much their top 5 overlaps with exact search. The normal setting is run twice to measure the
LLM's own variation.

| HNSW setting | Overlap with exact top 5 | Yes/no acc | Open EM | p vs high (yes/no / open) |
|---|---|---|---|---|
| high | 0.979 | 0.780 | 0.140 | — |
| medium | 0.794 | 0.780 | 0.133 | 1.00 / 1.00 |
| low | 0.433 | 0.687 | 0.120 | **0.016** / 0.69 |
| high, rerun | 0.979 | 0.787 | 0.160 | 1.00 / 0.25 |

At about 80% overlap nothing changes; at about 43%, yes/no accuracy drops significantly
(0.780 → 0.687).

### 4.5 Scaling: When Does Indexing Pay Off?
**Method.** 100,000 H&E tissue patches from NCT-CRC-HE-100K (Kather et al., 2018; CC BY 4.0),
embedded with PLIP. 1,000 images are held out as queries; databases of 10,000, 30,000 and
99,000 vectors are built from the rest. The table shows the fastest setting reaching
recall@10 ≥ 0.95.

![Query time vs database size](outputs/scaling_plot.png)

| Vectors | Exact | HNSW (setting, recall) | IVF (setting, recall) | HNSW build | IVF build |
|---|---|---|---|---|---|
| 10,000 | 580 µs | 71 µs (M=8, ef=16; 0.975) | **27 µs** (nlist=100, nprobe=4; 0.972) | 2.7 s | 0.03 s |
| 30,000 | 2,785 µs | 94 µs (M=8, ef=16; 0.961) | **44 µs** (nlist=173, nprobe=4; 0.961) | 9.7 s | 0.15 s |
| 99,000 | 9,234 µs | 140 µs (M=16, ef=16; 0.968) | **82 µs** (nlist=314, nprobe=4; 0.964) | 46.6 s | 0.68 s |

- **Brute force grows linearly**; both indexes grow far more slowly. At 99,000 vectors HNSW
  is 66× faster than brute force and IVF 112×.
- **IVF is still faster, but the gap is closing**: HNSW is 2.6× slower at 10k, 2.1× at 30k
  and 1.7× at 99k. If the trend continued, they would meet around a few million vectors
  (an extrapolation, not a measurement).
- **IVF builds about 70× faster** (0.7 s vs 47 s at 99k).

---

## 5. Limitations

- **The LLM never sees the image.** It can only copy answers from similar cases, and 25% of
  open-ended test answers appear in no train image, so no retrieval method can supply them.
- **Text retrieval mostly matches question wording.** Generic questions like "what is present?"
  all retrieve the same cases, so its gains come from wording patterns, not from the slide.
- **Small evaluation.** 300 questions, one LLM, one prompt and k = 5. Scoring is automatic
  (exact match plus a hand-written synonym table), with no expert review.
- **Small databases.** 2,599 vectors for the main pipeline and up to 99,000 in the scaling
  study, below the millions where HNSW is usually expected to beat IVF. Timings come from one laptop.

---

## 6. AI Usage

The use of AI tools in this project is documented in [AI_Usage.md](AI_Usage.md).
