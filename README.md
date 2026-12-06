# RAG V1 — Chat with Your PDFs

## Project description

RAG V1 is a document question-answering system that turns static PDFs into searchable, conversational knowledge sources. Instead of sending an entire document to an LLM or relying on a plain vector search, the application builds a retrieval pipeline that extracts document structure, indexes meaningful passages, combines semantic and keyword matching, and supplies the most relevant evidence to a locally running language model.

A user uploads a PDF through the Streamlit interface. The FastAPI service validates the file, tracks its processing lifecycle, and runs the ingestion pipeline. The pipeline extracts paragraphs and tables, identifies headings and sections, removes repeated page headers and footers, and splits the content into chunks. Each chunk is embedded and stored in Qdrant, while PostgreSQL keeps document-level metadata and processing status.

When a question is submitted, the system retrieves candidate passages through both dense vector search and BM25 keyword search. It fuses the rankings with weighted Reciprocal Rank Fusion (RRF), applies a relevance threshold, and passes the selected passages to Ollama for answer generation. Responses include references to the source passages so users can trace an answer back to its document and page. When the retrieved evidence is not strong enough, the system returns a consistent fallback instead of intentionally guessing.

The goal of this project is to explore the engineering challenges behind a useful RAG system—not just connect an LLM to a vector database. It emphasizes document-aware ingestion, retrieval quality, grounded generation, evaluation, and the trade-offs involved in building a reliable local-first AI application.

**In short:** upload a PDF → parse and structure its content → index it → ask natural-language questions → get evidence-backed answers with page-level sources.

## What this project demonstrates

- Building an end-to-end RAG workflow with a separate API and user interface.
- Designing PDF ingestion that preserves useful structure, including headings and tables.
- Combining semantic retrieval with lexical search to improve candidate discovery.
- Using rank fusion and relevance thresholds to control what context reaches the LLM.
- Grounding generated responses in retrieved passages and exposing source information.
- Evaluating retrieval and answer behavior with answerable and unanswerable test questions.
- Running embeddings, vector search, and LLM inference locally rather than depending on a hosted model API.

## Key engineering focus

The central design decision is to treat retrieval as a first-class part of the application. A fluent LLM response is not necessarily a correct one; answer quality depends heavily on whether the right passages are extracted, indexed, retrieved, and passed into the context. RAG V1 therefore includes separate retrieval experiments, structured chunk metadata, hybrid search, and explicit handling for questions that the indexed documents cannot answer.



## Features

- **PDF upload and document tracking:** Upload PDFs through the UI. The API validates file type and size (50 MB maximum), stores uploads under a content-hash directory, and exposes document status and errors.
- **Background ingestion:** FastAPI schedules ingestion as a background task and reports progress through uploaded → parsing → chunking → indexing → ready (or failed). This uses in-process FastAPI BackgroundTasks, not a durable job queue.
- **Table-aware extraction:** PyMuPDF extracts page text and pdfplumber detects tables. Table rows are represented as readable Column: value pairs with headers repeated in each table chunk.
- **Section-aware chunking:** Headings are inferred from font size/boldness; section paths are prepended to chunks to preserve document context.
- **Repeated header/footer filtering:** Repeated text blocks are removed before chunking.
- **Hybrid retrieval:** Dense vector search with BGE embeddings is combined with BM25 keyword search using weighted Reciprocal Rank Fusion (RRF).
- **Grounded answers:** Ollama generates answers from retrieved sources and is instructed to cite them as [1], [2], etc. If the retrieved evidence is insufficient, the app returns: I could not find this in the document.
- **Duplicate upload detection:** A SHA-256 content hash identifies an already-indexed file and avoids reprocessing it.
- **Evaluation scripts:** Separate scripts measure retrieval behavior and end-to-end answer/citation/refusal behavior.

## Architecture

~~~text
                         ┌──────────────────────┐
                         │  Streamlit UI        │
                         │  Upload + Chat       │
                         └──────────┬───────────┘
                                    │ HTTP
                         ┌──────────▼───────────┐
                         │  FastAPI             │
                         │  /documents, /chat   │
                         └──────┬─────────┬─────┘
                                │         │
                     metadata   │         │ ingestion / retrieval
                                ▼         ▼
                         ┌──────────┐  ┌────────────────────────┐
                         │PostgreSQL│  │ PDF parsing + chunking  │
                         │documents │  └────────────┬───────────┘
                         └──────────┘               │ embeddings
                                                    ▼
                                             ┌──────────────┐
                                             │    Qdrant    │
                                             │ vector store │
                                             └──────┬───────┘
                                                    │
 Question ──► BGE dense search + BM25 ──► RRF fusion ──► top sources
                                                    │
                                                    ▼
                                             ┌──────────────┐
                                             │ Ollama       │
                                             │ qwen3.5:4b   │
                                             └──────┬───────┘
                                                    ▼
                                          Answer + page citations
~~~

### Retrieval and generation flow

1. **Ingestion:** Validate the PDF, extract text and tables, remove repeated page furniture, detect headings, and create text/table chunks.
2. **Embedding and indexing:** Encode chunks with BAAI/bge-small-en-v1.5 (384 dimensions) and store vectors plus document/page metadata in Qdrant.
3. **Retrieval:** Run dense vector search and BM25 keyword search, then combine their rankings using weighted RRF. The default sparse weight is 0.25 and can be changed with SPARSE_W.
4. **Grounding:** Keep up to five fused results whose dense similarity score is at least 0.5.
5. **Generation:** Send only those numbered sources and the question to Ollama. The prompt requires inline source references and a fixed refusal response when evidence is missing.

The optional TinyBERT cross-encoder reranker is available for experiments, but it is not used by the chat answer path.

## Tech stack

| Area | Technology |
|---|---|
| Language | Python |
| UI | Streamlit |
| API | FastAPI, Uvicorn, Pydantic |
| PDF parsing | PyMuPDF, pdfplumber |
| Embeddings | Sentence Transformers — BAAI/bge-small-en-v1.5 |
| Vector database | Qdrant |
| Keyword retrieval | BM25 via rank-bm25 |
| Rank fusion | Weighted Reciprocal Rank Fusion (RRF) |
| Optional reranker | Sentence Transformers CrossEncoder — TinyBERT |
| LLM runtime | Ollama — qwen3.5:4b |
| Metadata database | PostgreSQL via SQLAlchemy and psycopg |

## Project structure

~~~text
.
├── app/
│   ├── api.py             # FastAPI endpoints and background ingestion
│   ├── config.py          # Qdrant client and embedding model configuration
│   ├── db.py              # SQLAlchemy document model and PostgreSQL setup
│   ├── generate.py        # Retrieval, prompt construction, Ollama generation
│   ├── hybrid.py          # BM25 + dense retrieval and RRF fusion
│   ├── ingest.py          # PDF parsing, table extraction, chunking, indexing
│   ├── rerank.py          # Optional cross-encoder reranker
│   ├── retrievers.py      # Retriever modes used by evaluation
│   └── search.py          # Dense vector search
├── data/
│   └── eval_questions.csv # Answerable and unanswerable evaluation questions
├── eval_answers.py        # End-to-end answer, citation, and refusal evaluation
├── eval_retrieval.py      # Retrieval metrics and refusal-cutoff evaluation
├── smoke_test.py          # Checks Sentence Transformers + Qdrant connectivity
├── streamlit_app.py       # Upload, document status, and chat UI
└── requirements.txt
~~~

Runtime data is created locally:
- Uploaded PDFs: data/uploads/
- Evaluation output: eval_results/

These paths are excluded from version control by .gitignore.

## Prerequisites

- Python 3.12
- Docker
- Ollama
- Enough memory and disk space for the embedding model and local LLM

The examples below use Docker containers for Qdrant and PostgreSQL. Keep both containers running while using the application.

## Setup

### 1. Clone and install dependencies

~~~bash
git clone https://github.com/Gagan921/rag-v1.git
cd rag-v1

python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
~~~

### 2. Start Qdrant

~~~bash
docker run -d \
  --name rag-qdrant \
  -p 6333:6333 \
  -v qdrant_data:/qdrant/storage \
  qdrant/qdrant
~~~

Qdrant is available at http://localhost:6333.

### 3. Start PostgreSQL

The default connection string in app/db.py is:

~~~text
postgresql+psycopg://rag:ragdev@localhost:5432/rag
~~~

Start a local database with matching credentials:

~~~bash
docker run -d \
  --name rag-postgres \
  -e POSTGRES_USER=rag \
  -e POSTGRES_PASSWORD=ragdev \
  -e POSTGRES_DB=rag \
  -p 5432:5432 \
  -v rag_postgres_data:/var/lib/postgresql/data \
  postgres:16
~~~

To use another database, set DATABASE_URL before starting the API.

### 4. Start Ollama and download the model

Install and start [Ollama](https://ollama.com/download), then run:

~~~bash
ollama pull qwen3.5:4b
~~~

The generation code expects Ollama at http://localhost:11434.

### 5. Start the API

In one terminal, with the virtual environment activated:

~~~bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
~~~

The API initializes the PostgreSQL schema and creates the upload directory on startup. Health check:

~~~bash
curl http://localhost:8000/health
~~~

### 6. Start the Streamlit UI

In a second terminal:

~~~bash
source .venv/bin/activate
streamlit run streamlit_app.py
~~~

Open the local URL printed by Streamlit (usually http://localhost:8501). The UI uses API_URL, which defaults to http://localhost:8000; set it if your API runs elsewhere.

## Using the application

1. Open the Streamlit app.
2. In the sidebar, choose a PDF and click **Process document**.
3. Watch the document status until it becomes **ready**. Failed processing displays the error returned by the API.
4. Ask a question in the chat input.
5. Expand **Sources** under an answer to inspect the filename, page number, retrieval score, and supporting text.

Uploading the exact same PDF again after it has reached the ready state returns the existing document instead of re-indexing it.

## API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | API health check |
| POST | /documents | Upload and enqueue a PDF for background ingestion |
| GET | /documents | List documents and their processing states |
| GET | /documents/{doc_id} | Get one document's status and metadata |
| POST | /chat | Ask a question and return an answer with source passages |

Example chat request:

~~~bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the document say about transport?"}'
~~~

## Evaluation

The evaluation dataset is data/eval_questions.csv. Each row contains a question, expected page(s), a type (answerable or unanswerable), and expected answer keywords.

### Retrieval evaluation

eval_retrieval.py supports four modes:

- dense — dense vector search
- rerank — dense search followed by the cross-encoder
- hybrid — dense + BM25 with RRF (default)
- hybrid_rerank — hybrid retrieval followed by the cross-encoder

Run a retrieval experiment:

~~~bash
MODE=hybrid python eval_retrieval.py hybrid-baseline
MODE=dense python eval_retrieval.py dense-baseline
MODE=rerank python eval_retrieval.py dense-rerank
MODE=hybrid_rerank python eval_retrieval.py hybrid-rerank
~~~

The script reports recall@1, recall@3, recall@5, MRR, refusal rate, and average search latency.

### Answer evaluation

eval_answers.py runs the current answer-generation pipeline and checks answer keywords, whether citations point to expected pages, and refusal behavior:

~~~bash
python eval_answers.py hybrid-baseline
~~~

Results are written as timestamped JSON files under eval_results/. The answer evaluation currently uses the answer pipeline in app.generate (hybrid retrieval); setting MODE does not switch its retriever.

## Current limitations

- **Text-based PDFs only:** Scanned/image-only PDFs are not OCR-processed, and images are not indexed.
- **Local, single-user application:** Authentication, authorization, and tenant isolation are not implemented.
- **Background task durability:** Ingestion uses FastAPI's in-process BackgroundTasks; jobs are not persisted in a separate queue and may be interrupted if the API process stops.
- **Local service configuration:** Qdrant and Ollama URLs are currently configured in code. PostgreSQL can be overridden with DATABASE_URL.
- **Evaluation scope:** The checked-in evaluation set is small and based on one sample MCP guide. Answer correctness is keyword-based rather than judged by an LLM or human reviewer.
- **No production deployment configuration:** There is no container orchestration, production secrets setup, or deployment pipeline included yet.

## Roadmap

Potential next steps:

1. Move ingestion to a durable job queue with worker processes, retries, and recoverable job state.
2. Add authentication, user ownership, and document-level authorization.
3. Add tenant-aware filters to every vector query and tests for cross-tenant isolation.
4. Add OCR and image understanding for scanned and visual PDFs.
5. Add document deletion, re-indexing/version management, and storage lifecycle handling.
6. Add observability for ingestion, retrieval, latency, and model usage.
7. Expand the evaluation corpus and add stronger answer-quality evaluation.

---

Built as an iterative RAG engineering project, with emphasis on retrieval quality, source-grounded answers, and a clear path from a local prototype toward a production-ready service.
