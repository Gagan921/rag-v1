import hashlib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import select

from app.db import Document, SessionLocal, init_db

UPLOAD_DIR = Path("data/uploads")
MAX_BYTES = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="RAG API", lifespan=lifespan)


def doc_to_dict(d: Document):
    return {
        "id": d.id, "filename": d.filename, "status": d.status, "error": d.error,
        "chunk_count": d.chunk_count, "created_at": d.created_at, "updated_at": d.updated_at,
    }


def set_status(doc_id: str, status: str, **fields):
    with SessionLocal() as s:
        d = s.get(Document, doc_id)
        d.status = status
        for k, v in fields.items():
            setattr(d, k, v)
        s.commit()


def run_ingestion(doc_id: str, path: str):
    from app.ingest import ingest_pdf  # imported lazily: it loads the embedding model
    try:
        n = ingest_pdf(path, on_status=lambda st: set_status(doc_id, st))
        if n == 0:
            set_status(doc_id, "failed", error="No text found (scanned PDF?)")
        else:
            set_status(doc_id, "ready", chunk_count=n, error=None)
    except Exception as e:  # noqa: BLE001
        set_status(doc_id, "failed", error=str(e)[:500])


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/documents", status_code=202)
def upload_document(background: BackgroundTasks, file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large (limit 50 MB)")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File does not look like a PDF")

    content_hash = hashlib.sha256(data).hexdigest()[:16]
    with SessionLocal() as s:
        existing = s.scalars(
            select(Document).where(Document.content_hash == content_hash, Document.status == "ready")
        ).first()
        if existing:  # same bytes already indexed: skip parsing and embedding
            return {**doc_to_dict(existing), "duplicate": True}

        folder = UPLOAD_DIR / content_hash
        folder.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename).name
        path = folder / safe_name
        path.write_bytes(data)

        doc = Document(filename=safe_name, content_hash=content_hash, storage_path=str(path))
        s.add(doc)
        s.commit()
        result = {**doc_to_dict(doc), "duplicate": False}

    background.add_task(run_ingestion, result["id"], str(path))
    return result


@app.get("/documents")
def list_documents():
    with SessionLocal() as s:
        docs = s.scalars(select(Document).order_by(Document.created_at.desc())).all()
        return [doc_to_dict(d) for d in docs]


@app.get("/documents/{doc_id}")
def get_document(doc_id: str):
    with SessionLocal() as s:
        d = s.get(Document, doc_id)
        if not d:
            raise HTTPException(404, "Document not found")
        return doc_to_dict(d)


class ChatRequest(BaseModel):
    question: str


@app.post("/chat")
def chat(req: ChatRequest):
    from app.generate import answer
    text, hits = answer(req.question.strip())
    return {
        "answer": text,
        "sources": [
            {"filename": h.payload["filename"], "page": h.payload["page"],
             "score": round(float(h.score), 3), "text": h.payload["text"]}
            for h in hits
        ],
    }
