import hashlib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import select

from app.db import Document, Job, SessionLocal, init_db, now

UPLOAD_DIR = Path("data/uploads")
MAX_BYTES = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="RAG API", lifespan=lifespan)


def latest_job(s, doc_id):
    return s.scalars(
        select(Job).where(Job.document_id == doc_id).order_by(Job.created_at.desc())
    ).first()


def doc_to_dict(d: Document, job: Job | None = None):
    out = {
        "id": d.id, "filename": d.filename, "status": d.status, "error": d.error,
        "chunk_count": d.chunk_count, "created_at": d.created_at, "updated_at": d.updated_at,
    }
    if job:
        out.update(job_status=job.status, attempt=job.attempt, max_attempts=job.max_attempts)
    return out


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/documents", status_code=202)
def upload_document(file: UploadFile = File(...)):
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
            select(Document).where(Document.content_hash == content_hash, Document.status != "failed")
        ).first()
        if existing:  # same bytes already indexed or in progress: do no new work
            return {**doc_to_dict(existing, latest_job(s, existing.id)), "duplicate": True}

        folder = UPLOAD_DIR / content_hash
        folder.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename).name
        path = folder / safe_name
        path.write_bytes(data)

        doc = Document(filename=safe_name, content_hash=content_hash,
                       storage_path=str(path), status="queued")
        s.add(doc)
        s.flush()
        job = Job(document_id=doc.id)   # document and job are saved in one transaction
        s.add(job)
        s.commit()
        return {**doc_to_dict(doc, job), "duplicate": False}


@app.get("/documents")
def list_documents():
    with SessionLocal() as s:
        docs = s.scalars(select(Document).order_by(Document.created_at.desc())).all()
        return [doc_to_dict(d, latest_job(s, d.id)) for d in docs]


@app.get("/documents/{doc_id}")
def get_document(doc_id: str):
    with SessionLocal() as s:
        d = s.get(Document, doc_id)
        if not d:
            raise HTTPException(404, "Document not found")
        return doc_to_dict(d, latest_job(s, doc_id))


@app.post("/documents/{doc_id}/retry", status_code=202)
def retry_document(doc_id: str):
    with SessionLocal() as s:
        d = s.get(Document, doc_id)
        if not d:
            raise HTTPException(404, "Document not found")
        if d.status != "failed":
            raise HTTPException(409, "Only failed documents can be retried")
        job = latest_job(s, doc_id)
        if job is None:
            job = Job(document_id=d.id)
            s.add(job)
        else:
            job.status, job.attempt, job.run_after = "queued", 0, now()
            job.locked_at, job.last_error = None, None
        d.status, d.error = "queued", None
        s.commit()
        return doc_to_dict(d, job)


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
