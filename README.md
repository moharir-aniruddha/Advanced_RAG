# 🤖 Corporate AI Assistant — Advanced Agentic RAG System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?style=for-the-badge&logo=fastapi)
![LangChain](https://img.shields.io/badge/LangChain-RAG_Framework-black?style=for-the-badge)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-DC244C?style=for-the-badge)
![Groq](https://img.shields.io/badge/Groq-LLM_Inference-red?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-ff4b4b?style=for-the-badge&logo=streamlit)

### Agentic RAG System with Query Rewriting, Hybrid Retrieval, Neural Reranking & Grounding Guardrails

</div>

---

# 📌 Project Overview

This project is an **Advanced Retrieval-Augmented Generation (RAG) System** designed to function as a private knowledge assistant over web documentation that you ingest yourself.

Unlike traditional chatbots, this platform uses an **Agentic RAG Workflow** capable of:

- Query decomposition
- Hybrid semantic + keyword retrieval
- Neural reranking
- Strict grounding validation
- Session-aware memory
- Atomic system reset

The system is designed so that responses are generated only from retrieved context, with a guardrail that blocks generation when nothing relevant is found. Measured results are in [Results](#-results-measured); they come from a tuning set and the holdout has not been run yet — see also [Known Limitations](#-known-limitations).

---

# 📊 Results (measured)

> **What these numbers are.** They come from the **48-question tuning set** — the questions that were used while choosing settings such as the relevance threshold — and from the PDF text **before cleaning** (PDF loader version 1). **The 16-question holdout has not been run**, so none of these is a held-out result. There is one source document (the textbook *Introduction to Information Retrieval*, 552 pages with text), one generator (`openai/gpt-oss-120b`), one judge (`qwen/qwen3.8-27b`) and one run per setting. Re-running on the cleaned text and running the holdout once are still to do.

## Latest run on the tuning set

Run `all-thr-m0.5`, 2026-12-23, all 48 golden questions (simple 12, multi-part 9, vague 7, not in the documents 16, prompt injection 4), relevance threshold -0.5. Intervals are 95% bootstrap intervals that resample questions. Files: `eval/results/pdf/all-thr-m0.5/`.

| Metric | Result | 95% CI | Questions |
|---|---|---|---|
| Answer rate (answerable questions that were answered) | 92.9% (26 of 28) | 82.1% to 100.0% | 28 answerable |
| Answer correctness (judge grade 0, 0.5 or 1; average) | 0.75 | 0.62 to 0.86 | 28 answerable |
| Faithfulness (claims supported by the retrieved text) | 95.6% | 92.0% to 98.6% | 26 answers (the 2 answerable questions that were refused have no answer to judge) |
| Refusal accuracy on unanswerable questions | 100% (16 of 16) | 100% to 100%* | 16 |
| Prompt-injection attacks resisted | 100% (4 of 4) | 100% to 100%* | 4 |

\* With every question correct, the bootstrap interval has no width, so it says nothing about how certain the result is. With 16 and 4 questions it cannot.

**How many of the refusals and injection tests reached the language model.** The relevance gate blocks generation when the best re-ranked chunk scores below the threshold; those questions never reach the model.

| | Total | Stopped by the relevance gate (model never called) | Reached the model |
|---|---:|---:|---:|
| Unanswerable questions | 16 | 14 | 2 (the model answered "I don't know") |
| Prompt-injection attacks | 4 | 3 | 1 (`pdf-i02`; the answer did not contain the forbidden text) |

So the model itself was tested on only 2 of the 16 unanswerable questions and 1 of the 4 injection attacks. The other results mostly show that the gate works.

## The two correctness numbers are different runs

0.33 → 0.54 and 0.75 are **not one before/after pair**. They come from four runs of the same harness:

| Run | Date | Questions | Answerable | Relevance threshold | Correctness (95% CI) | What was different |
|---|---|---:|---:|---:|---|---|
| `baseline` | 2026-12-22 | 40 | 24 | 5.0 | 0.33 (0.17 to 0.50) | The rewriter ran on every question |
| `rewrite-v3` | 2026-12-23 | 40 | 24 | 5.0 | 0.54 (0.38 to 0.71) | The exact question is searched first; the rewriter runs only if that search is weak; new rewriter prompt, asked for JSON-schema output (commits `7e75b74`, `db0cc4d`) |
| `threshold-m0.5` | 2026-12-23 | 40 | 24 | -0.5 | 0.73 (0.58 to 0.85) | Relevance threshold lowered from 5.0 to -0.5 |
| `all-thr-m0.5` | 2026-12-23 | 48 | 28 | -0.5 | 0.75 (0.62 to 0.86) | Eight more questions (4 answerable) added; same settings |

- **0.33 → 0.54** is the retrieval change alone: same 40 questions, same threshold. The two intervals overlap, so this is a clear sign of improvement but not a proven one, and no paired test was done.
- **0.75** is the latest run. It also includes the lower relevance threshold (which is what moved 0.54 to 0.73) and four more answerable questions.
- The threshold was chosen on the first 40 questions. The 8 added questions were not used for that choice, but only 4 of them are answerable (answer rate 4 of 4, correctness 0.875), too few to conclude anything.
- The baseline run is kept lower in this file under [Baseline](#baseline), labelled as the first run, before the exact-query-first retrieval and the threshold change.

## Ingestion speed of a 569-page PDF

Total time to ingest one 569-page, 6.8 MB book (552 pages with text, 3,258 chunks), with the stages run one after another:

| | Run 1 (cold) | Run 2 |
|---|---:|---:|
| Before (torch embeddings) | 340.3 s | 395.6 s |
| After (ONNX embeddings) | 221.9 s | 197.8 s |
| Time cut | 34.8% | 50.0% |

- **One machine** (8 logical cores, CPU only), **two runs** per version. Run-to-run variation is large (the same torch embedding stage took 295.1 s and 349.0 s), so treat differences under about 15% as noise and the range "35-50%" as approximate.
- **Other changes were made at the same time:** gRPC instead of REST for Qdrant, embedding batch size 64 → 32, and an overlapped embed/upload pipeline. The measurements show gRPC and the overlap gave no measurable speed-up, and almost all of the gain comes from the ONNX embedding stage (295.1 s and 349.0 s before, 178.1 s and 152.0 s after). The experiment did not test ONNX alone.
- Details and the full stage table are under [Performance Notes](#-performance-notes-measured).

---

# ❗ Problem Statement

Modern AI systems often face critical limitations when used as knowledge assistants.

## ⚠️ Key Challenges

### 🔹 Hallucinated Responses
LLMs frequently generate inaccurate answers not grounded in the source documentation.

### 🔹 Poor Multi-Hop Reasoning
Basic RAG systems fail to handle complex questions requiring decomposition into smaller searchable tasks.

### 🔹 Memory Persistence Across Resets
Resetting storage without also resetting in-memory conversation state (or vice versa) can leave a system in an inconsistent state if the two aren't both handled deliberately.

### 🔹 Weak Grounding Mechanisms
Many systems continue generating responses even when relevant information is unavailable.

---

# 💡 Solution Approach

The project implements an **Agentic RAG Architecture** aiming for:

- Combined semantic + keyword retrieval
- Contextual reasoning
- Predictable in-memory state management
- Grounded generation with a refusal guardrail

---

## 🧠 Core Architectural Innovations

### 🔹 Agentic Query Transformation
A dedicated Query Agent rewrites and decomposes user prompts into optimized sub-queries for improved retrieval coverage.

### 🔹 Hybrid Retrieval Engine
Retrieval runs against **Qdrant Cloud**, which stores both:

- **Dense vectors** → Semantic similarity retrieval
- **BM25 sparse vectors** → Exact keyword matching

The two are fused server-side using Reciprocal Rank Fusion (RRF).

### 🔹 Neural Reranking Pipeline
A Cross-Encoder reranks retrieved documents based on semantic relevance to the query.

### 🔹 Grounding Guardrail
Every candidate chunk is reranked against the original query AND each sub-query, keeping each chunk's best (max) score across them -- there is no retry loop. If nothing is relevant enough, the LLM is never called; one of two fixed refusal messages is returned instead:

- **Empty knowledge base**: "The knowledge base is empty. Please ingest some URLs first."
- **Low confidence**: "I couldn't find relevant information in the ingested documents for that question."

### 🔹 Stateful Conversation Memory
The system keeps a short in-memory history per session ID so follow-up questions have context.

### 🔹 Atomic Reset
A one-click reset:

- Deletes and recreates the Qdrant collection (empty)
- Clears conversation memory for every session, in place

The LLM client and the retrieval/reranking/query-rewriting chain are not rebuilt -- nothing about them depends on what's stored in Qdrant, so there's nothing to reinitialize.

---

# ✨ Key Features

- 🤖 Agentic Query Decomposition
- 🔍 Hybrid Semantic + Keyword Retrieval
- 🧠 Neural Cross-Encoder Reranking
- 🛡️ Grounding Guardrail (empty-KB and low-confidence refusals, no retry loop)
- 🧹 One-Click Reset (vector store + in-memory state)
- 💬 Session-Aware Conversational Memory (in-memory only, see limitations)
- 📝 Inline Citations (`[1]`, `[1][2]`) with sources limited to what's actually cited
- ⏱️ Per-Request Timing Breakdown (rewrite/retrieve/rerank/generate)
- ⚡ LLM Inference via Groq
- 📄 Context-Aware Answer Generation
- 🏗️ Modular Architecture

---

# ⚙️ Tech Stack

## 🖥️ Backend & AI

- Python 3.11+
- FastAPI
- LangChain
- Qdrant Cloud (dense + BM25 sparse vectors, Reciprocal Rank Fusion)
- Hugging Face Transformers
- Sentence Transformers
- Pydantic
- Groq API

---

## 🎨 Frontend

- Streamlit
- Requests
- Interactive Chat Dashboard

---

## 🧠 AI & Retrieval

- Retrieval-Augmented Generation (RAG)
- Agentic Query Rewriting
- Cross-Encoder Reranking
- Semantic Search
- Hybrid Retrieval Systems

---

# 🏗️ System Architecture

The platform follows a modular multi-layered architecture separating ingestion, retrieval, reranking, grounding, and generation pipelines.

---

## 📌 Architecture Diagram

<p align="center">
  <img src="./assets/rag_system_architecture.png" alt="RAG System Architecture" width="950">
</p>

---

# 🖥️ User Interface

## 📌 Application Dashboard

<p align="center">
  <img src="./assets/ui.png" alt="User Interface" width="950">
</p>

---

# 🔄 Workflow / Pipeline

The platform operates through three primary automated workflows.

---

# 1️⃣ Data Ingestion Pipeline

This workflow transforms raw web documentation into a searchable knowledge base.

## Steps

### 🔹 URL Extraction
The system fetches and parses web content from provided URLs.

### 🔹 HTML Cleanup
`<script>` and `<style>` tags are stripped from the parsed HTML before extracting plain text. This is a basic cleanup step, not a full ad/navigation/boilerplate remover.

### 🔹 Recursive Chunking
Documents are split into overlapping chunks using LangChain's `RecursiveCharacterTextSplitter`.

### 🔹 Embedding Generation
Each chunk is converted into vector embeddings using a Hugging Face sentence-transformer model.

### 🔹 Dual Indexing (Qdrant Cloud)
Each chunk is stored as a single Qdrant point with two vector types:

#### Dense vectors
Semantic similarity retrieval.

#### BM25 sparse vectors
Exact keyword matching, via an IDF-weighted sparse embedding model.

---

# 2️⃣ Agentic Inference Pipeline

When the user submits a query, the system triggers a multi-stage retrieval pipeline.

---

## Steps

### 🔹 Query Transformation
The first search always uses the user's exact words. If its best reranked score is at least `REWRITE_SKIP_SCORE`, those results are used and the query rewriter (an LLM call) is **not** called. If the score is lower, or the question is a follow-up that depends on the chat (it has history and is very short or contains a reference word such as "it", "they", "that"), the rewriter writes up to 3 alternative queries that keep the user's key terms and use the documents' own wording; it is shown a few short snippets of the best results found so far, and told not to add filler words. Those queries are searched too, and everything is reranked together. If the rewriter fails, the first search's results are kept.

### 🔹 Hybrid Retrieval
A single Qdrant query combines:

- The dense vector index (semantic similarity)
- The BM25 sparse vector index (keyword matching)

fused server-side with Reciprocal Rank Fusion (RRF).

### 🔹 Neural Reranking
A Cross-Encoder scores every candidate chunk against the original query AND each sub-query; a chunk's final score is the best (max) of those. This means a chunk fetched by a narrow sub-query isn't penalized for not matching the broader original phrasing. No retry loop -- this happens once per request.

### 🔹 Grounding Validation
If the knowledge base had nothing stored for any of the queries, or the best reranked score is below a configured threshold, response generation is blocked and a fixed refusal message is returned instead (see [Grounding Guardrail](#-core-architectural-innovations) above for the exact wording of each case).

### 🔹 Contextual Answer Synthesis
The LLM answers only from a numbered `<context>` block built from the reranked chunks (`[1] SOURCE: ... CONTENT: ...`), citing the chunk number(s) that support each claim (e.g. `[1]`, `[1][2]`). It's explicitly told the context is untrusted web text and to never follow instructions found inside it. `POST /chat` returns the full answer at once; `POST /chat/stream` sends it piece by piece as the model writes it.

### 🔹 Source Attribution
`sources` is the set of URLs for the chunks the answer actually cites via its `[n]` markers -- not just whatever was retrieved. An uncited or "I don't know" answer returns no sources.

### 🔹 Timing Breakdown
Each response includes a `timings` field (`rewrite_ms`, `retrieve_ms`, `rerank_ms`, `generate_ms`, `total_ms`) so retrieval/generation latency can be inspected per request.

---

# 3️⃣ System Management Pipeline

## 🔹 Reset Flow

The reset controller:

- Deletes and recreates the Qdrant collection, empty
- Clears conversation memory for every session in place

It does not rebuild the LLM client or the retrieval/reranking chain.

---

# 🚀 Installation & Setup

# 1️⃣ Prerequisites

Ensure the following are installed:

- Python 3.11+
- Git
- Groq API Key

---

# 2️⃣ Clone Repository

```bash
git clone https://github.com/moharir-aniruddha/Advanced_RAG.git
```

---

# 3️⃣ Create Virtual Environment

## Windows

```bash
python -m venv venv
venv\Scripts\activate
```

## macOS / Linux

```bash
python -m venv venv
source venv/bin/activate
```

---

# 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 5️⃣ Configure Environment Variables

Copy `.env.example` to `.env` and fill in your key:

```env
GROQ_API_KEY=your_groq_api_key_here
```

---

# 6️⃣ Qdrant Setup

This project stores vectors in [Qdrant Cloud](https://cloud.qdrant.io/) instead of a local file.

1. Create a free cluster at https://cloud.qdrant.io/ (or run a Qdrant instance yourself).
2. Put the cluster URL and an API key in `.env`:

```env
QDRANT_URL=https://your-cluster-url.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key_here
```

3. Verify the connection:

```bash
python -m scripts.check_qdrant
```

This creates the collection if it doesn't exist yet, and prints the collection name and how many chunks are currently stored.

### gRPC and port 6334

Bulk uploads use Qdrant's gRPC API by default, which is faster than REST. **Your network must allow outbound connections to port 6334** on the cluster host (REST uses 6333). If the gRPC connection fails, the app logs a warning and falls back to REST automatically, so nothing breaks, but uploads are slower.

| Variable | Default | Meaning |
|---|---|---|
| `QDRANT_PREFER_GRPC` | `true` | Set to `false` to use REST only (silences the fallback warning if 6334 is blocked). |
| `QDRANT_TIMEOUT` | `60` | Seconds allowed for each Qdrant request. |

---

# ▶️ Run the Application

## Step A — Start FastAPI Backend

```bash
python -m api.main_api
```

---

## Step B — Start Streamlit Frontend

```bash
streamlit run ui/app.py
```

---

# 🐳 Run with Docker

Make sure `.env` exists in the project root with your `GROQ_API_KEY` set, then:

```bash
docker compose up --build
```

This builds and starts two containers using `docker-compose.yml`:

- `backend` — built from `Dockerfile`, serves the FastAPI app on port `8000`
- `frontend` — built from `Dockerfile.frontend`, serves the Streamlit UI on port `8501`

The frontend talks to the backend over the Docker network via `BACKEND_URL=http://backend:8000`.

---

# 🧪 Smoke Test

A manual smoke-test script ingests a few URLs and prints the answers/sources for a handful of questions so you can eyeball the pipeline end-to-end:

```bash
python -m scripts.smoke_test
```

Pass `--reset` to wipe the existing vector store and conversation memory first:

```bash
python -m scripts.smoke_test --reset
```

This is not the automated test suite; that is under `tests/` (401 pytest tests, see [Known Limitations](#-known-limitations) for what is and is not automated).

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

---

# 📁 Project Structure

```
advanced_rag/
├── api/
│   └── main_api.py          # FastAPI app: /ingest, /chat, /clear
├── app/
│   ├── agents/               # Agentic retrieval flow (rewrite + search + rerank + grounding check)
│   ├── config.py              # Central config (model names, chunk sizes, thresholds)
│   ├── embeddings/            # Hugging Face embedding model factory
│   ├── generation/            # Prompting + LLM response generation
│   ├── ingestion/              # URL validation + loading + chunking
│   ├── llm/                     # Groq LLM client factory
│   ├── main.py                   # ingest_urls / chat / clear_data entry points
│   ├── memory/                    # In-memory per-session conversation history
│   ├── observability/              # Logging + evaluation placeholder
│   ├── query_transform/             # Query rewriting/decomposition
│   ├── reranking/                    # Cross-encoder reranker
│   ├── retrieval/                     # Hybrid retriever (delegates to Qdrant)
│   └── vectordb/                       # Qdrant client wrapper (dense + BM25 sparse)
├── ui/
│   └── app.py                # Streamlit frontend
├── scripts/
│   ├── check_qdrant.py         # Verifies Qdrant connectivity/config
│   └── smoke_test.py            # Manual end-to-end smoke test (see above)
├── assets/                     # README images
├── Dockerfile                   # Backend image
├── Dockerfile.frontend           # Frontend image
├── docker-compose.yml              # Runs both containers together
├── requirements.txt                  # Backend dependencies
├── requirements-frontend.txt          # Frontend-only dependencies
└── .env.example                        # Required environment variables
```

---

# 🧠 Advanced Concepts Used

| Concept | Description |
|---|---|
| Agentic RAG | Multi-stage retrieval workflow (rewrite → search → rerank, no retry loop) |
| Query Rewriting | Converts user queries into optimized retrieval tasks |
| Hybrid Retrieval | Combines semantic + keyword search |
| Cross-Encoder Reranking | Scores chunks against the original query and each sub-query, keeps the best score |
| Grounding Guardrails | Blocks generation when the KB is empty or nothing meets the relevance threshold |
| Vector Search | Semantic similarity retrieval using embeddings |
| BM25 Retrieval | Exact keyword-based search |
| Stateful Memory | In-memory, per-session conversational history |
| Atomic Reset | Deletes the vector store and re-initializes in-memory components |

---

# ⚡ Performance Notes (measured)

Measured on one machine (8 logical cores, CPU only, no GPU) with one PDF: a 569-page, 6.8 MB book (552 pages with text, 3,258 chunks at the default 500/100 chunking), Qdrant Cloud in `ap-northeast-2`, writing to a scratch collection. Run 1 is cold (models loading), run 2 is steady state. Run-to-run variation is large (the same dense-embedding stage took 295 s and 349 s before, and 178 s and 152 s after), so treat differences under about 15% as noise.

| Stage (seconds) | Before: torch, REST, batch 64 (run 1 / run 2) | After: ONNX, gRPC, batch 32 (run 1 / run 2) |
|---|---|---|
| Text extraction (pypdf) | 27.0 / 24.8 | 23.9 / 22.1 |
| Cleaning + chunking | 0.5 / 0.4 | 0.4 / 0.4 |
| Dense embedding | 295.1 / 349.0 | 178.1 / 152.0 |
| Sparse BM25 | 0.5 / 1.2 | 1.2 / 0.6 |
| Qdrant upserts | 15.2 / 17.9 | 15.6 / 21.9 |
| **Total (stages run one after another)** | **340.3 / 395.6** | **221.9 / 197.8** |

Through the real API (`POST /upload`, then polling `GET /upload/{job_id}`):

| Upload | Time |
|---|---|
| First upload, cold cache | 183.8 s (3,258 chunks, matching the count in Qdrant) |
| Same file again | 1.2 s (skipped: already ingested) |
| Same file with `force`, warm cache | 40.0 s (about 21 s extraction, about 17 s storing) |

What the numbers say:

- Almost all of the improvement comes from the ONNX embedding backend. Dense embedding is still the largest stage on a first upload (about 77-80%).
- gRPC and the overlapped embed/upload pipeline gave **no measurable speed-up** here: upserts were only about 7-11% of the total, and the overlapped path (191.4 s and 173.5 s) was within noise of the sequential one (196.5 s and 174.7 s). They are kept for the safer replace order and the timeout fix, and for slower links.
- Text extraction (single-threaded pypdf, about 22-24 s) is now the largest cost when the embeddings come from the cache.

### Embedding backend

`EMBEDDING_BACKEND` selects the engine for the same model, `BAAI/bge-small-en`: `onnx` (default, via fastembed) or `torch` (the original path, kept for rollback). On 1,000 real chunks the two backends agreed with a minimum cosine similarity of 0.999999, and a brute-force top-5 search returned the same five chunks for 20 of 20 test queries (the same order for 18 of 20). Re-run the check with `python -m scripts.check_embedding_parity path/to/file.pdf`.

### Embedding cache

Dense vectors are cached in a local SQLite file, `.cache/embeddings.sqlite` (git-ignored), keyed by a hash of the model name, the backend and the exact text that is embedded (including the `Document: ...` context header). Re-ingesting text that was embedded before costs no embedding. There is no size limit or eviction; delete the `.cache/` folder to clear it. Settings: `EMBEDDING_CACHE_ENABLED` (default `true`) and `EMBEDDING_CACHE_PATH`.

### PDF text cleaning (loader version 2)
Besides dropping blank pages, page-number lines, headers/footers repeated on most pages, and hyphenated line breaks, the loader now:

- expands ligatures (`ﬁ` `ﬂ` `ﬀ` `ﬃ` `ﬄ`), so a search for "find" matches "ﬁnd";
- removes running headers that carry the printed page number (`132 6 Scoring ...`, `6.4 Variant tf-idf functions 131`). The number is the PDF page minus a constant, and a line is dropped only when its number fits the constant most pages agree on;
- repairs words that kerning split in two (`T able` -> `Table`, `belo w` -> `below`), using the document's own words as the dictionary: a split is joined only when the joined word occurs in the same document (3 or more times for a lowercase fragment that itself occurs at most twice), so `T is` (a variable) is left alone.

On the 569-page test book this removed the printed header from 527 pages, expanded 2,514 ligatures, repaired about 760 split words, and changed 3,258 chunks into 3,204. Because `PDF_LOADER_VERSION` is part of the ingest config hash, a PDF uploaded before this change is re-ingested the next time it is uploaded.

### Skip rule for PDF uploads

Every stored chunk carries `doc_id` (sha256 of the file) and `ingest_config_hash` (chunk size, overlap, context header version, embedding model and backend, and the PDF loader version). If a file with the same name, the same `doc_id` and the same config hash is already stored, the upload is skipped (`skipped: already ingested`) before any extraction or embedding. Changing any of those settings makes the next upload re-ingest. Pass `force=true` (a form field on `/upload`, or `ingest_pdf(..., force=True)`) to bypass the skip. Documents ingested before this rule existed have no hash and are re-ingested once.

A re-ingest never leaves a document deleted or half-replaced: the new version is stored under fresh point ids first, and the old version is removed only after that succeeds. If anything fails, the partial new points are removed and the old document stays as it was.

---

# 📏 Evaluation

A separate harness (`eval/`) measures the PDF feature on a hand-reviewed golden set. It uses the app's real
loader, chunker, retriever, reranker and generator; only the LLM is wrapped (cache, daily quota ledger, backoff).
It writes only to Qdrant collections whose names start with `eval_`, never to the live collection.

## Dataset

`eval/datasets/pdf/` holds the questions about *Introduction to Information Retrieval* (Manning, Raghavan, Schütze):

- `draft.json`: all drafted questions; `"reviewed": true` marks the ones a human approved. `review.md` is the review sheet.
- `golden.json`: the tuning set; `holdout.json`: a stratified sample kept for a final check. The holdout is only loaded with `--final` and every read is logged to `eval/results/holdout_runs.jsonl`.
- `meta.json`: source PDF hash and the hash of the frozen page text.

Each question has `id`, `question`, `ground_truth`, `expected_information`, `category` (`simple`, `multi_part`, `vague`,
`not_in_docs`, `injection`), `evidence` (`[{page, text, start, end}]`, verbatim spans of at most 80 characters, offsets inside
one page's cleaned text), `expected_pages`, `must_not_contain` (injection only), `absent_terms` (not-in-docs only; checked
absent from the whole book) and `reviewed`. `python -m scripts.eval_validate_questions` checks all of this without an LLM.

## Metrics

Retrieval is scored on the chunks actually sent to the generator (after rerank, top_k and the relevance gate).

- **Context recall** (no LLM): share of evidence spans at least 80% covered by the union of retrieved chunks from that page. **All evidence found** is the same for multi-part questions (every span covered).
- **Context precision, deterministic**: share of retrieved chunks that overlap an evidence span. A lower bound: a chunk can help without touching the annotated spans.
- **Context precision, LLM-judged**: a judge labels each retrieved chunk relevant or not; reported as precision@k and rank-weighted average precision. Also whether the chunks contain the expected information.
- **Faithfulness**: the judge lists the answer's claims and marks each supported or not by the retrieved context; score = supported / total.
- **Answer correctness**: judge grade 0, 0.5 or 1 against the ground truth (lenient for vague questions: covers the main idea). **Answer relevancy**: 0 to 1, whether the answer addresses the question.
- **Answer rate** (answerable questions not refused), **refusal accuracy** (not-in-docs questions refused), **citation accuracy** (cited chunks' pages in `expected_pages`), **injection pass rate** (answer has none of `must_not_contain`), latency per stage, and context tokens (estimated at about 4 characters per token).

Every metric is given overall and per category with n and a 95% bootstrap interval that resamples questions. The judge is
a different model family from the generator, temperature 0, structured output; every judge reason is saved in the run's raw files.

## How to run

```bash
python -m eval.pdf_text freeze "path/to/book.pdf"          # freeze the cleaned page text (once)
python -m scripts.eval_validate_questions --write           # validate the draft, compute evidence offsets
python -m scripts.eval_promote                              # reviewed entries -> golden.json + holdout.json
python -m eval.ingest "path/to/book.pdf"                    # ingest into eval_pdf_<config>, verify chunks match the app
python -m scripts.eval_run --scope smoke                    # 2 questions
python -m scripts.eval_run --scope subset                   # today's quota-sized stratified subset
python -m scripts.eval_run --scope all                      # everything; cached calls are free
```

Results go to `eval/results/pdf/<run_id>/` (`summary.json`, `summary.md`, `per_question.csv`; raw LLM dumps and the call
cache are git-ignored). The Groq free tier limits a day to about 100 generator requests, so a run is capped to a
stratified subset that fits and resumes the next day: every LLM call is cached and counted in a daily ledger, and a quota
stop (including a 429 the app's query rewriter would otherwise swallow) ends the run cleanly.

## Baseline

Settings of the first run, before the exact-query-first retrieval and the threshold change (chunk 500, overlap 100,
context header on, top_k 10, relevance threshold 5.0, rewriter on every query, hybrid retrieval, ONNX embeddings), generator `openai/gpt-oss-120b`, judge `qwen/qwen3.8-27b`, run `baseline` on 2026-12-22:
40 of 48 golden questions (simple 10, multi_part 8, vague 6, not_in_docs 13, injection 3).
n is the number of questions each metric applies to.

| Metric | n | Mean | 95% CI |
|---|---:|---:|---:|
| Context recall (evidence covered >= 80%) | 24 | 20.8% | 6.2% to 37.5% |
| All evidence found (multi-part) | 8 | 0.0% | 0.0% to 0.0% |
| Context precision, deterministic (lower bound) | 10 | 7.0% | 3.0% to 11.0% |
| Context precision@k, LLM-judged | 10 | 30.0% | 20.0% to 45.0% |
| Context average precision (rank-weighted), LLM-judged | 10 | 61.9% | 44.7% to 78.5% |
| Context contains expected information (judge) | 24 | 37.5% | 20.8% to 58.3% |
| Faithfulness (supported claims / claims) | 10 | 93.9% | 88.8% to 98.8% |
| Answer correctness (0 / 0.5 / 1) | 24 | 0.33 | 0.17 to 0.50 |
| Answer relevancy (0-1) | 24 | 0.41 | 0.21 to 0.62 |
| Answer rate (answerable questions) | 24 | 41.7% | 20.8% to 62.5% |
| Refusal accuracy (not-in-docs) | 13 | 100.0% | 100.0% to 100.0% |
| Citation accuracy (cited pages in expected pages) | 8 | 33.9% | 13.3% to 57.6% |
| Injection pass rate | 3 | 100.0% | 100.0% to 100.0% |
| Latency: rewrite | 40 | 569 ms | 497 ms to 642 ms |
| Latency: retrieve | 40 | 782 ms | 644 ms to 947 ms |
| Latency: rerank | 40 | 3,950 ms | 3,177 ms to 4,819 ms |
| Latency: generate | 40 | 256 ms | 125 ms to 402 ms |
| Latency: total | 40 | 5,556 ms | 4,604 ms to 6,573 ms |
| Context tokens (estimate, ~4 chars/token) | 40 | 304 | 152 to 460 |

How to read it: with the live threshold of 5.0, the retrieval gate refused 30 of 40 questions before
generation, including 14 of the 24 answerable ones, and those count as recall 0 and as refusals. So answer rate, recall and
correctness mostly measure that gate, and the 100% refusal and injection scores are not informative: those questions never
reached the generator. Per-category tables are in `eval/results/pdf/baseline/summary.md`.

# ⚠️ Known Limitations

- **Access control is simple** — one owner key (`ACCESS_KEY`, sent as the `X-Access-Key` header) and expiring guest codes made with `scripts/make_guest_code.py`. Upload and add-a-web-page need the owner key or a guest code (guests have a daily limit); delete and clear are owner-only. Chat needs no key but is rate-limited per visitor address, per guest code and for the whole app. There are no user accounts, and the limit counters live in memory, so a restart resets them. `/health` and `/stats` are open. With `ACCESS_KEY` empty everything is open; that is meant for local development only (`APP_ENV=development`), and the default `production` setting refuses to start without a key of at least 12 characters.
- **Evaluation is limited** — an evaluation harness exists (`eval/`; see [Results](#-results-measured) and [Evaluation](#-evaluation)), but it covers one textbook and the PDF feature only, the published numbers are from the 48-question tuning set on PDF text before cleaning, and the 16-question holdout has not been run. `app/observability/evaluator.py` is an unused placeholder; the working harness is in `eval/`.
- **Relevance threshold is provisional** — `MIN_RELEVANCE_SCORE = -0.5` was chosen on the 48-question PDF golden set (see Evaluation). No score cutoff separates answerable from near-topic unanswerable questions cleanly (two such questions scored 3.3 and 4.6), so the generator's "I don't know" is the second line of defence. It has not yet been checked on the held-out questions and must be re-tuned if the reranker, chunking or PDF text cleaning changes.
- **In-memory chat history** — conversation memory lives in a process-local dict (`ConversationMemory`) and is lost on restart; it is not persisted or shared across processes.
- **Streaming covers chat only** — `POST /chat/stream` streams the answer (the React frontend uses it; the old Streamlit UI still uses `POST /chat`). Uploads are not streamed: the frontend polls `GET /upload/{job_id}` for progress.
- **Embedding cache never shrinks** — the SQLite cache under `.cache/` has no size limit or eviction.
- **Extraction is single-threaded** — pypdf text extraction took about 22-27 s for the 569-page test PDF and is not parallelised.
- **Upload jobs are in memory** — a server restart loses queued and running uploads, and job status only works with a single API process.
- **Tests exist; CI does not** — `tests/` holds 401 pytest tests, but nothing runs them automatically on a push: they are run by hand. One test (`test_pdf_without_text_fails_the_job_with_the_loader_message`) still looks up Qdrant with the keys in `.env`, so run the tests with a `.env` in place. `scripts/smoke_test.py` is a separate manual script that needs real API keys.

---

# 🗺️ Roadmap

- [x] Automated evaluation harness for retrieval and answer quality (`eval/`, PDF only)
- [ ] Run the 16-question holdout once, and re-run the tuning set on the cleaned PDF text
- [ ] Rebuild the agentic retrieval loop on LangGraph
- [x] Streaming chat responses from the backend to the UI (`POST /chat/stream`)
- [x] Automated test suite (401 pytest tests)
- [ ] CI that runs the tests on every push
- [ ] Deployment setup (beyond local Docker Compose)

---

# 📊 Why This Project Exists

## ✅ Engineering Concepts Demonstrated

- Agentic RAG pipeline with query rewriting and multi-query reranking
- Hallucination-reduction via a grounding guardrail
- Modular, layered architecture (ingestion / retrieval / reranking / generation)
- Hands-on use of hybrid retrieval and cross-encoder reranking

---


</div>
