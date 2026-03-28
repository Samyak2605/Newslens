# NewsLens

**NewsLens** is an end-to-end GenAI news intelligence system that combines **hybrid retrieval**, **multi-document reasoning**, and **grounded generation** to help users explore, summarize, and analyze large collections of news articles.

It was built as a **production-style RAG application** with a modular backend, API layer, evaluation pipeline, and interactive web UI.

## Why This Project Stands Out

- Built a full **multi-document RAG system**, not just a single chatbot
- Combines **semantic search + BM25 + RRF fusion + reranking**
- Supports **search, summarization, conversational QA, and trend analysis**
- Returns **grounded answers with citations and latency metrics**
- Includes both a **FastAPI backend** and a **Gradio frontend**
- Designed with **evaluation, modularity, and deployment-readiness** in mind

## Core Capabilities

- **Hybrid Retrieval**
  - Semantic retrieval with `BAAI/bge-small-en-v1.5`
  - BM25 keyword retrieval
  - Reciprocal Rank Fusion (RRF)
  - Cross-encoder reranking with `cross-encoder/ms-marco-MiniLM-L-6-v2`

- **Grounded Generation**
  - Groq-powered answer generation with `llama-3.1-8b-instant`
  - One-line, short, and detailed summaries
  - Multi-document reasoning across retrieved articles
  - Citation-backed responses using headline + metadata

- **News Intelligence Workflows**
  - Search relevant documents
  - Summarize retrieved evidence
  - Chat over the news corpus
  - Analyze trends across multiple articles
  - Filter by category and date

- **System Features**
  - FastAPI endpoints for programmatic usage
  - Gradio UI for local interactive exploration
  - Config-driven structure
  - Logging and latency reporting
  - Evaluation dataset + RAGAS comparison pipeline

## Demo

Add your assets here before publishing:

- **Demo Video:** `demo/newslens-demo.mp4`
- **Screenshots:** `demo/search.png`, `demo/chat.png`, `demo/trends.png`

Suggested final section after you add your recording:

```md
## Demo

- Video walkthrough: [Watch Demo](./demo/newslens-demo.mp4)
- Search & Summarize UI
- Chat with News
- Trend Analysis
```

If you upload the demo to Loom, Google Drive, or YouTube, replace the local file link with the public URL.

## Architecture

```text
News Dataset
   ->
Data Cleaning + Document Creation
   ->
Chunking (size=300, overlap=30)
   ->
Embeddings + Chroma Vector Store
   +
BM25 Index
   ->
Hybrid Retrieval (RRF)
   ->
Cross-Encoder Reranking
   ->
Grounded Generation with Citations
   ->
FastAPI + Gradio UI
```

## Tech Stack

- **Backend:** Python, FastAPI
- **Frontend:** Gradio
- **Vector DB:** ChromaDB
- **Embedding Model:** `BAAI/bge-small-en-v1.5`
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **LLM Provider:** Groq
- **LLM Model:** `llama-3.1-8b-instant`
- **Evaluation:** RAGAS
- **Data Processing:** pandas, NumPy

## Dataset Handling

Dataset used:

- Path: `data/raw/news_dataset.json`
- Format: JSON Lines
- Fields: `category`, `headline`, `short_description`, `authors`, `date`

Processing rules:

- Load only the **first 20,000 rows**
- Drop rows where `short_description` length is **less than 30**
- Create documents as:

```text
headline + " — " + short_description
```

- Store metadata:

```json
{
  "category": "...",
  "authors": "...",
  "date": "...",
  "headline": "..."
}
```

- Chunking:
  - `chunk_size = 300`
  - `chunk_overlap = 30`

## API Endpoints

- `GET /health`
- `POST /search`
- `POST /summarize`
- `POST /chat`

Once the API is running, interactive docs are available at:

- [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

## Local Run

### 1. Create environment

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Add:

```env
GROQ_API_KEY=your_groq_api_key
```

### 3. Build the retrieval index

```bash
PYTHONPATH=src python scripts/build_index.py
```

### 4. Run the API

```bash
PYTHONPATH=src python scripts/run_api.py
```

### 5. Run the UI

If your system temp directory works normally:

```bash
PYTHONPATH=src python scripts/run_ui.py
```

If your macOS machine has temp-directory issues, use:

```bash
mkdir -p .tmp
TMPDIR=/Users/macbook/Desktop/NewsLens/.tmp PYTHONPATH=src python scripts/run_ui.py
```

### 6. Open locally

- API: [http://127.0.0.1:8000](http://127.0.0.1:8000)
- UI: [http://127.0.0.1:7860](http://127.0.0.1:7860)

## Example API Calls

### Health

```bash
curl http://127.0.0.1:8000/health
```

### Search

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query":"What are recent trends in AI?","category":"TECH","retrieval_mode":"hybrid_rerank","top_k":3}'
```

### Summarize

```bash
curl -X POST http://127.0.0.1:8000/summarize \
  -H "Content-Type: application/json" \
  -d '{"query":"What are recent trends in AI?","category":"TECH","retrieval_mode":"hybrid_rerank","summary_style":"short","top_k":3}'
```

### Chat

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"What are recent trends in AI?","messages":[{"role":"user","content":"Tell me about technology news."}],"category":"TECH","retrieval_mode":"hybrid_rerank","top_k":3}'
```

## Evaluation

The project includes an evaluation dataset and RAGAS-based comparison pipeline for:

- `semantic`
- `hybrid`
- `hybrid_rerank`

Metrics:

- `faithfulness`
- `answer_relevance`
- `context_precision`
- `context_recall`

Run evaluation:

```bash
PYTHONPATH=src python scripts/run_eval.py
```

## Project Structure

```text
NewsLens/
├── data/
│   ├── raw/
│   ├── evaluation/
│   └── vectorstore/
├── scripts/
├── src/newslens/
│   ├── api.py
│   ├── chunking.py
│   ├── config.py
│   ├── data_processing.py
│   ├── evaluation.py
│   ├── generation.py
│   ├── logging_utils.py
│   ├── retrieval.py
│   ├── schemas.py
│   ├── service.py
│   └── ui.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Resume-Ready Highlights

You can directly derive bullet points like these from the project:

- Built an end-to-end **multi-document RAG system** for news intelligence using **FastAPI, Gradio, ChromaDB, BM25, RRF, and reranking**
- Implemented **citation-grounded summarization, conversational retrieval, trend analysis, and metadata filtering**
- Designed a **hybrid retrieval pipeline** combining dense search, lexical retrieval, and cross-encoder reranking
- Created an **evaluation workflow** comparing retrieval strategies with **RAGAS metrics**

## Deployment Readiness

The system is currently strong as a:

- portfolio project
- local demo
- recruiter showcase
- base for cloud deployment

Before calling it enterprise production-ready, the next upgrades would be:

- Docker/containerization
- CI/CD
- automated tests
- observability and monitoring
- auth / rate limiting
- persistent secrets management

## Notes

- If Groq is unavailable, the app falls back to grounded local-style responses rather than failing hard
- Retrieval quality depends on the coverage of the provided news dataset
- For recruiter presentation, a **demo video + screenshots + this README** will significantly improve impact

## Author

**Samyak**

If you use this project on your resume, describe it as:

> Built NewsLens, a production-style multi-document RAG platform for news search, summarization, conversational retrieval, and trend analysis using FastAPI, Gradio, ChromaDB, hybrid retrieval, reranking, and Groq.
