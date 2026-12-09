# RAG V1: multi-tenant "chat with your PDFs"

A retrieval-augmented generation app built step by step as a hands-on version of a "productionizing a multimodal RAG application" design assignment. Upload PDFs, ask questions, and get answers that cite their source pages. Everything runs locally with free tools.

This is a learning project. It demonstrates production patterns (service split, durable async ingestion, tenant isolation, measured retrieval quality), but it is not hardened for real deployment.

<!-- ![App screenshot](docs/screenshot.png) -->

## Highlights

- **Measured, not guessed.** A retrieval eval and an answer eval (with held-out questions) were used to accept or reject every change. The small reranker I tried made recall worse, so it is off by default.
- **Table-aware, section-aware ingestion.** Tables become `Column: value` rows with their header, repeated headers and footers are removed, and every chunk is prefixed with its section path.
- **Hybrid retrieval.** Dense vectors plus BM25 (stopwords removed), fused with weighted Reciprocal Rank Fusion.
- **Grounded answers with citations.** The model answers only from numbered sources and must refuse when they do not contain the answer.
- **Durable async ingestion.** Uploads return immediately. A separate worker processes jobs from a PostgreSQL queue with retries, exponential backoff, crash recovery and a manual retry endpoint.
- **Tenant isolation inside the query.** Every vector search carries a server-built filter on `tenant_id` and `acl_principals`. An automated test checks cross-tenant and cross-user access.

## Architecture

```mermaid
flowchart LR
    UI[Streamlit UI] -->|JWT| API[FastAPI]
    API --> PG[(PostgreSQL<br/>users, documents, jobs)]
    API --> FS[(Local file storage)]
    API -->|scoped search| RET[Hybrid retrieval]
    RET --> QD[(Qdrant<br/>vectors + payload filters)]
    RET --> LLM[Ollama LLM]
    PG -->|claim job| W[Worker]
    W --> FS
    W -->|parse, chunk, embed| QD
    W -->|status updates| PG
```

| Component | Responsibility |
|---|---|
| Streamlit UI | Login, upload, live processing status, chat with sources. Talks only to the API. |
| FastAPI | Authentication, document and job records, scoped chat endpoint. Does no heavy processing. |
| Worker | Claims jobs (`SELECT ... FOR UPDATE SKIP LOCKED`), parses PDFs, embeds, indexes, retries on failure. Run several for more throughput. |
| PostgreSQL | Tenants, users, documents, ingestion jobs. Also serves as the job queue. |
| Qdrant | Vector search. Each chunk carries `tenant_id`, `owner_id`, `visibility`, `acl_principals`, page and section. |
| Ollama | Local LLM (`qwen3.5:4b`) that writes the cited answer. |

Ingestion flow: `uploaded -> queued -> parsing -> chunking -> indexing -> ready` (or `failed` after retries).

## Quick start (macOS)

Requirements: Python 3.12, Docker Desktop, and the [Ollama](https://ollama.com/download) app.

```bash
git clone https://github.com/Gagan921/rag-v1.git && cd rag-v1
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

docker compose up -d          # Qdrant + PostgreSQL
ollama pull qwen3.5:4b        # about 4 GB
```

Then start three processes, each in its own terminal (activate the venv in each and run `export TOKENIZERS_PARALLELISM=false`):

```bash
uvicorn app.api:app --port 8000                              # API
python -m app.worker                                         # ingestion worker
streamlit run streamlit_app.py --server.fileWatcherType none # UI at http://localhost:8501
```

Open http://localhost:8501, sign up with an organization name, upload a PDF, wait for **Ready**, and ask questions.

Notes from running this on an 8 GB Apple Silicon Mac:

- Embeddings run on CPU (`device="cpu"`) because the Apple GPU backend crashed PyTorch in testing.
- Do not install `pymupdf-layout` or `pymupdf4llm`. Their neural layout detector crashed PyMuPDF's `find_tables` with a segmentation fault, so tables are detected with pdfplumber instead.
- An answer takes roughly 10 to 15 seconds with a 4B model on CPU.

## Security model

- Passwords are hashed with scrypt. Sessions use signed JWTs, and the database decides the user's tenant and role on every request.
- Each document is `private` (only its owner) or `tenant` (everyone in the organization).
- Every chunk is stamped with its access list at ingestion. Every search and every BM25 index build is filtered by `tenant_id` and the caller's principals. A search without a valid scope raises an error instead of searching everything.
- Chunk IDs derive from the document ID, never the file hash, so two tenants uploading the same PDF cannot overwrite each other's chunks.
- Documents another user cannot see return 404, not 403.

Run the isolation test with the API and worker running. It creates two organizations and three users, then checks retrieval and API access:

```bash
python test_isolation.py   # expected to end with: ALL ISOLATION CHECKS PASSED
```

Not covered: workspaces and per-user sharing, document deletion, audit logs, rate limiting, email verification, password reset, PostgreSQL row-level security. Secrets default to development values, so set `JWT_SECRET` and a real database password for anything beyond local use.

## Evaluation

`data/eval_questions.csv` holds the questions, with expected pages, expected keywords and a type (`answerable` or `unanswerable`).

```bash
export EVAL_EMAIL=you@example.com     # a user who has uploaded the test document

MODE=hybrid python eval_retrieval.py my_run   # retrieval: recall@k, MRR (MODE: dense, rerank, hybrid, hybrid_rerank)
python eval_answers.py my_run                 # full pipeline: correctness, citations, refusals
SPARSE_W=0.5 python eval_answers.py my_run    # try another sparse weight (0 = dense order)
```

Results are saved as JSON in `eval_results/`.

### Results

Test document: an 8-page protocol guide. Final question set: 33 questions (27 answerable, 6 unanswerable), 10 of them written after tuning and never used to tune anything.

| Run | recall@1 | recall@3 | MRR | Answer / citation correctness |
|---|---|---|---|---|
| V1 baseline (flat chunks, dense) | 0.737 | 1.0 | 0.868 | 0.895 / 0.947 |
| + small reranker (TinyBERT) | 0.842 | 0.895 | 0.882 | rejected |
| + hybrid search, original chunks | 0.895 | 0.947 | 0.934 | 0.947 / 0.947 |
| New chunking, dense only | 0.895 | 1.0 | 0.939 | 1.0 / 1.0 |
| New chunking + hybrid, tenant-scoped (current) | 0.889 | 1.0 | 0.938 | 1.0 / 1.0 |

Refusal accuracy of the full pipeline is 6 of 6 on the unanswerable questions.

### What the experiments showed

- The small reranker lost a correct page, so it stays off. A stronger reranker is future work.
- Hybrid search helped on the original messy chunks. After the chunking fixes, dense and hybrid tie on this small document. Hybrid stays because exact-term matching matters on real documents (IDs, error codes) and it adds almost no latency.
- The largest gains came from ingestion quality: tables as structured rows, repeated headers removed, section labels on every chunk. The last failing question was fixed by labeling table chunks with their section and removing stopwords from BM25.
- A similarity-score cutoff alone rejected only 2 of 6 unanswerable questions, because on-topic but unanswerable questions score as high as real matches. Refusals work because the prompt requires them, and the answer eval confirms it.

## Project layout

```
app/
  api.py         FastAPI: auth, documents, retry, scoped chat
  worker.py      Job queue worker with retries and crash recovery
  db.py          SQLAlchemy models: tenants, users, documents, ingestion_jobs
  security.py    Password hashing, JWT, the mandatory Qdrant access filter
  ingest.py      PDF -> text and table chunks -> embeddings -> Qdrant
  search.py      Scoped dense search
  hybrid.py      Scoped BM25 + dense fusion (RRF)
  rerank.py      Optional cross-encoder reranker (off by default)
  retrievers.py  Retriever modes used by the evals
  generate.py    Retrieval + Ollama answer generation
  config.py      Qdrant client, embedding model, constants
streamlit_app.py     Login, upload, status, chat
eval_retrieval.py    Retrieval metrics
eval_answers.py      Answer metrics
test_isolation.py    Cross-tenant isolation test
data/eval_questions.csv
docker-compose.yml
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `DATABASE_URL` | local Postgres from `docker-compose.yml` | Database connection |
| `JWT_SECRET` | dev-only value | Token signing key. Always change it outside local use. |
| `API_URL` | `http://localhost:8000` | Where Streamlit finds the API |
| `SPARSE_W` | `0.25` | Weight of BM25 in fusion |
| `BACKOFF_BASE_S` | `20` | Worker retry delays: 20s, 40s, 80s |
| `WORKER_POLL_S` | `2` | How often the worker checks for jobs |
| `EVAL_EMAIL` | none | User the eval scripts run as |

## Limitations

- One short document in the eval set, so recall@5 is easy to reach. The results show the pipeline works, not that it scales.
- Answer correctness uses a keyword check, not an LLM judge or human review.
- Scanned PDFs (no text layer) are not supported, and images are not indexed yet.
- Files live on local disk, and the job queue is PostgreSQL. A larger deployment would use object storage and a dedicated queue.

## Possible next steps

- Request logging with latency, token counts and retrieved chunks, plus an audit log
- Document deletion and changing visibility after upload
- Image understanding with vision captions
- Unit tests and CI
