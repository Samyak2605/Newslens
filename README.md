# NewsLens

NewsLens is a production-grade GenAI system for news intelligence that enables users to search, summarize, and analyze large-scale news data using Retrieval-Augmented Generation (RAG).

It combines hybrid retrieval, multi-document reasoning, and grounded LLM generation to deliver accurate, citation-backed insights across diverse news sources.

---

## Problem

Modern news consumption suffers from information overload and fragmented context across multiple sources. Traditional search systems return isolated documents but fail to synthesize insights across articles.

---

## Solution

NewsLens addresses this by building a hybrid RAG pipeline that performs multi-document reasoning over a news corpus, enabling:

- Context-aware search
- Multi-level summarization
- Conversational querying
- Trend analysis across articles

Unlike basic RAG chatbots, NewsLens supports **cross-document reasoning and trend synthesis**, making it closer to real-world GenAI systems used in production.

---

## Key Features

### Hybrid Retrieval Pipeline
- Semantic search using `BAAI/bge-small-en-v1.5`
- BM25 keyword retrieval
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`)

### Grounded Generation
- LLM-powered responses using Groq (`llama-3.1-8b-instant`)
- Strict grounding to retrieved context
- Citation-backed answers using metadata

### News Intelligence Workflows
- Search relevant articles
- Multi-level summarization (one-line, short, detailed)
- Chat over the news corpus (multi-turn)
- Trend analysis across multiple documents
- Category and time-based filtering

### System Capabilities
- Multi-document reasoning across retrieved evidence
- Query-aware retrieval with configurable modes
- Latency tracking for retrieval, reranking, and generation

---
https://github.com/user-attachments/assets/c958e298-0065-49d2-a6dc-c227c0fa9d5b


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


---

## Tech Stack

- Backend: FastAPI, Python
- Frontend: Gradio
- Vector Store: ChromaDB
- Embeddings: BAAI/bge-small-en-v1.5
- Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2
- LLM: Groq (llama-3.1-8b-instant)
- Evaluation: RAGAS
- Data Processing: pandas, NumPy

---

## Dataset Handling

Dataset:

- Path: `data/raw/news_dataset.json`
- Format: JSON Lines
- Fields: category, headline, short_description, authors, date

Processing:

- Load only first 20,000 rows
- Drop rows where `short_description` < 30 characters
- Construct documents:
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



