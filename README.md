# RAG V1: Chat with your PDF

A small, measured RAG (retrieval-augmented generation) app built as the hands-on V1 for a "productionizing a multimodal RAG application" assignment. Upload a PDF, ask questions, and get answers that cite their source pages. Everything runs locally and for free.

**Stack:** Python 3.12, PyMuPDF + pdfplumber (parsing), `bge-small-en-v1.5` (embeddings), Qdrant (vector store), BM25 (keyword search), Ollama with `qwen3.5:4b` (answers), Streamlit (UI).

## How it works

```
PDF -> parse text + tables -> section-aware chunks -> embeddings -> Qdrant
                                                                      |
Question -> dense search + BM25 -> RRF fusion -> top 5 chunks -> LLM -> answer + page citations
```

Key design points:

- **Table-aware ingestion.** Tables are detected with pdfplumber and stored as readable `Column: value` rows, with the header repeated in every table chunk.
- **Section-aware chunks.** Headings are detected by font size, and the section path (for example `6. MCP Client > 6.1 Elicitation`) is prepended to every chunk before embedding.
- **Header/footer removal.** Text blocks repeated on at least half the pages are dropped.
- **Hybrid retrieval.** Dense search plus BM25 (stopwords removed), fused with weighted Reciprocal Rank Fusion. The default sparse weight is 0.25.
- **Grounded answers.** The LLM may use only the numbered sources, must cite them like `[1]`, and must reply "I could not find this in the document." when the sources do not contain the answer.
- **Idempotent re-ingestion.** Chunk IDs come from the file hash, page and chunk position. Re-ingesting a file first deletes that document's old chunks.

## Project layout

```
app/
  config.py        Qdrant client, embedding model, constants
  ingest.py        PDF -> text/table chunks -> embeddings -> Qdrant
  search.py        Dense search
  hybrid.py        BM25 + dense fusion (RRF)
  rerank.py        Optional cross-encoder reranker (not used by default)
  retrievers.py    Retriever modes used by the evals
  generate.py      Retrieval + Ollama answer generation
streamlit_app.py   Upload, processing status, chat with sources
eval_retrieval.py  Retrieval metrics (recall@k, MRR, refusal by score)
eval_answers.py    Answer metrics (correctness, citations, refusals)
smoke_test.py      Checks embeddings + Qdrant work together
data/eval_questions.csv   Evaluation questions
```

## Setup (macOS)

Requirements: Python 3.12, Docker Desktop, and the [Ollama](https://ollama.com/download) app.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# vector database
docker run -d --name qdrant -p 6333:6333 -v qdrant_data:/qdrant/storage qdrant/qdrant

# language model (about 4 GB)
ollama pull qwen3.5:4b

python smoke_test.py   # should print: Top hit: Qdrant is a vector database.
```

`requirements.txt` should contain: `streamlit`, `pymupdf`, `pdfplumber`, `qdrant-client`, `sentence-transformers`, `rank-bm25`, `python-dotenv`, `requests`.

Notes from running this on an 8 GB Apple Silicon Mac:

- Embeddings run on CPU (`device="cpu"`) because the Apple GPU backend crashed PyTorch in testing.
- Do **not** install `pymupdf-layout` or `pymupdf4llm`. Their neural layout detector crashed `find_tables` with a segmentation fault, which is why tables are detected with pdfplumber instead.
- Set `TOKENIZERS_PARALLELISM=false` when running scripts.

## Run it

```bash
export TOKENIZERS_PARALLELISM=false

# index a PDF
python -m app.ingest data/your-file.pdf

# ask from the command line
python -m app.generate "your question"

# or use the web UI
streamlit run streamlit_app.py --server.fileWatcherType none
```

## Evaluation

Questions live in `data/eval_questions.csv` with expected pages, expected keywords, and a type (`answerable` or `unanswerable`).

```bash
# retrieval only: MODE is dense, rerank, hybrid or hybrid_rerank
MODE=hybrid python eval_retrieval.py my_run

# full pipeline: generates answers and checks keywords, citations and refusals
python eval_answers.py my_run

# try another sparse weight (0 = dense order)
SPARSE_W=0.5 python eval_answers.py my_run
```

Results are saved as JSON in `eval_results/`.

### Results

Test document: an 8-page MCP beginner guide. The final set has 33 questions (27 answerable, 6 unanswerable). 10 of them were written after tuning and never used to tune anything.

| Run | recall@1 | recall@3 | MRR | Answer / citation correctness |
|---|---|---|---|---|
| V1 baseline (flat chunks, dense) | 0.737 | 1.0 | 0.868 | 0.895 / 0.947 |
| + reranker (TinyBERT cross-encoder) | 0.842 | 0.895 | 0.882 | not run (rejected) |
| + hybrid search, original chunks | 0.895 | 0.947 | 0.934 | 0.947 / 0.947 |
| New chunking, dense only | 0.895 | 1.0 | 0.939 | 1.0 / 1.0 |
| New chunking, hybrid (final), held-out set included | 0.889 | 1.0 | 0.938 | 1.0 / 1.0 |

What the experiments showed:

- The small reranker **hurt** recall (it dropped a correct page), so it is off by default. A stronger reranker is a future option.
- Hybrid search helped on the original messy chunks. After the chunking fixes, dense and hybrid are tied on this small document. Hybrid is kept because exact-term matching matters on real documents (IDs, error codes), and it adds almost no latency.
- The biggest gains came from **ingestion quality**: tables as structured rows, repeated headers removed, and section labels on every chunk.
- A similarity-score cutoff alone rejects only 2 of 6 unanswerable questions, because on-topic but unanswerable questions score as high as real matches. Refusals work because the prompt requires them, which the answer eval confirms (6 of 6).
- Average time per answer is about 11 seconds on a CPU-only 8 GB Mac.

### Limitations

- One short document, so recall@5 is easy to reach. The results do not show behavior on large corpora.
- Answer correctness uses a keyword check, not an LLM judge or human review.
- Scanned PDFs (no text layer) are not supported yet. Images are not indexed.
- Single user, local only: no authentication, no tenant isolation, synchronous ingestion.

## Roadmap toward production

Planned next, following the design submission:

1. FastAPI backend wrapping `ingest`, `search` and `generate`
2. PostgreSQL for users, documents, versions and ingestion jobs; object storage for files
3. Asynchronous ingestion with a job queue, workers, status flow (`uploaded -> parsing -> chunking -> indexing -> ready`) and retries
4. Tenant and permission filters on every Qdrant query, with a cross-tenant leak test
5. Image understanding (vision captions) and richer table handling
6. Observability: tracing, latency and cost tracking
