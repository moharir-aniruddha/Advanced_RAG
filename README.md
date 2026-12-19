# 🤖 Corporate AI Assistant — Advanced Agentic RAG System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?style=for-the-badge&logo=fastapi)
![LangChain](https://img.shields.io/badge/LangChain-RAG_Framework-black?style=for-the-badge)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-orange?style=for-the-badge)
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

The system is designed so that responses are generated only from retrieved context, with a guardrail that blocks generation when nothing relevant is found. No retrieval-quality or accuracy benchmarks have been run yet — see [Known Limitations](#-known-limitations).

---

# ❗ Problem Statement

Modern AI systems often face critical limitations when used as knowledge assistants.

## ⚠️ Key Challenges

### 🔹 Hallucinated Responses
LLMs frequently generate inaccurate answers not grounded in the source documentation.

### 🔹 Poor Multi-Hop Reasoning
Basic RAG systems fail to handle complex questions requiring decomposition into smaller searchable tasks.

### 🔹 Memory Persistence Across Resets
Deleting a vector database alone does not reset everything — in-memory chains and conversation history also need to be rebuilt.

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
The system combines:

- **FAISS Vector Search** → Semantic similarity retrieval
- **BM25 Retrieval** → Exact keyword matching

### 🔹 Neural Reranking Pipeline
A Cross-Encoder reranks retrieved documents based on semantic relevance to the query.

### 🔹 Strict Grounding Guardrails
If the top reranked document's relevance score falls below a configured threshold after retries, the system returns a fixed "I don't know" style response instead of calling the LLM.

### 🔹 Stateful Conversation Memory
The system keeps a short in-memory history per session ID so follow-up questions have context.

### 🔹 Atomic Reset
A one-click reset:

- Deletes the `vectorstore/` directory (FAISS index + the pickled BM25 document store)
- Re-creates the in-memory LLM, conversation memory, and generator/retriever/reranker chain

This clears both the files on disk and the current process's in-memory state. It does not affect any other running process.

---

# ✨ Key Features

- 🤖 Agentic Query Decomposition
- 🔍 Hybrid Semantic + Keyword Retrieval
- 🧠 Neural Cross-Encoder Reranking
- 🛡️ Grounding Guardrail (refuses to answer below a relevance threshold)
- 🧹 One-Click Reset (vector store + in-memory state)
- 💬 Session-Aware Conversational Memory (in-memory only, see limitations)
- 📚 Source URL Attribution
- ⚡ LLM Inference via Groq
- 📄 Context-Aware Answer Generation
- 🏗️ Modular Architecture

---

# ⚙️ Tech Stack

## 🖥️ Backend & AI

- Python 3.11+
- FastAPI
- LangChain
- FAISS
- BM25 Retrieval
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

### 🔹 Dual Indexing

#### FAISS
Stores vector embeddings for semantic similarity retrieval.

#### BM25
Stores keyword indexes for exact lexical matching.

---

# 2️⃣ Agentic Inference Pipeline

When the user submits a query, the system triggers a multi-stage retrieval pipeline.

---

## Steps

### 🔹 Query Transformation
The Query Agent rewrites and decomposes the user query into optimized retrieval tasks.

### 🔹 Hybrid Retrieval
The system simultaneously queries:

- FAISS Vector Index
- BM25 Keyword Index

### 🔹 Neural Reranking
A Cross-Encoder model reranks all retrieved documents based on semantic relevance.

### 🔹 Grounding Validation
If relevance confidence is below threshold after the configured number of retries, the system blocks response generation and returns a fixed message instead.

### 🔹 Contextual Answer Synthesis
The LLM generates a response using the retrieved context in the prompt (non-streaming; the full answer is returned at once).

### 🔹 Source Attribution
Source URLs for the documents used are returned alongside the answer.

---

# 3️⃣ System Management Pipeline

## 🔹 Reset Flow

The reset controller:

- Deletes the `vectorstore/` directory and recreates it empty
- Re-initializes the LLM client, conversation memory, and the generator/retriever/reranker chain in memory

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

This is not an automated test suite — see [Known Limitations](#-known-limitations).

---

# 📁 Project Structure

```
advanced_rag/
├── api/
│   └── main_api.py          # FastAPI app: /ingest, /chat, /clear
├── app/
│   ├── agents/               # Agentic retrieval loop (retry + grounding check)
│   ├── config.py              # Central config (model names, chunk sizes, thresholds)
│   ├── embeddings/            # Hugging Face embedding model factory
│   ├── generation/            # Prompting + LLM response generation
│   ├── ingestion/              # URL loading + chunking
│   ├── llm/                     # Groq LLM client factory
│   ├── main.py                   # ingest_urls / chat / clear_data entry points
│   ├── memory/                    # In-memory per-session conversation history
│   ├── observability/              # Logging + evaluation placeholder
│   ├── query_transform/             # Query rewriting/decomposition
│   ├── reranking/                    # Cross-encoder reranker
│   ├── retrieval/                     # Vector + BM25 + hybrid retrievers
│   └── vectordb/                       # FAISS + pickled document store management
├── ui/
│   └── app.py                # Streamlit frontend
├── scripts/
│   └── smoke_test.py          # Manual end-to-end smoke test (see above)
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
| Agentic RAG | Multi-stage retrieval workflow with retries |
| Query Rewriting | Converts user queries into optimized retrieval tasks |
| Hybrid Retrieval | Combines semantic + keyword search |
| Cross-Encoder Reranking | Neural reranking of retrieved documents |
| Grounding Guardrails | Blocks generation when nothing relevant is retrieved |
| Vector Search | Semantic similarity retrieval using embeddings |
| BM25 Retrieval | Exact keyword-based search |
| Stateful Memory | In-memory, per-session conversational history |
| Atomic Reset | Deletes the vector store and re-initializes in-memory components |

---

# ⚠️ Known Limitations

- **No authentication** — the FastAPI endpoints (`/ingest`, `/chat`, `/clear`) are open to anyone who can reach them.
- **No automated evaluation yet** — `app/observability/evaluator.py` is a placeholder; there is no measured retrieval-quality or answer-quality metric in this repo.
- **In-memory chat history** — conversation memory lives in a process-local dict (`ConversationMemory`) and is lost on restart; it is not persisted or shared across processes.
- **Duplicate chunks on re-ingestion** — ingesting the same URL twice appends new chunks without deduplicating against what's already stored, so the same content can end up indexed more than once.
- **Pickle-based document store** — the document list used to build the BM25 index (`vectorstore/documents.pkl`) is stored with Python's `pickle`, which is not a safe format to load from an untrusted source.
- **No streaming** — `chat()` returns the full answer in one response; token-by-token streaming is not implemented.
- **No test suite / CI** — `scripts/smoke_test.py` is a manual script, not automated tests.

---

# 🗺️ Roadmap

- [ ] Automated evaluation metrics for retrieval and answer quality
- [ ] Move off the file-based FAISS/pickle store to a proper vector database
- [ ] Rebuild the agentic retrieval loop on LangGraph
- [ ] Streaming responses from the backend to the UI
- [ ] Automated test suite and CI
- [ ] Deployment setup (beyond local Docker Compose)

---

# 📊 Why This Project Exists

## ✅ Engineering Concepts Demonstrated

- Agentic RAG pipeline with query rewriting and retries
- Hallucination-reduction via a grounding guardrail
- Modular, layered architecture (ingestion / retrieval / reranking / generation)
- Hands-on use of hybrid retrieval and cross-encoder reranking

---


</div>
