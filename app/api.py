import hashlib
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import jwt
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError

from app.db import Document, Job, SessionLocal, Tenant, User, init_db, now
from app.security import Scope, decode_token, hash_password, make_token, verify_password

UPLOAD_DIR = Path("data/uploads")
MAX_BYTES = 50 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="RAG API", lifespan=lifespan)


# ---------- authentication ----------
@dataclass
class AuthUser:
    id: str
    tenant_id: str
    role: str
    email: str

    @property
    def scope(self) -> Scope:
        return Scope(tenant_id=self.tenant_id, user_id=self.id)


def current_user(authorization: str | None = Header(default=None)) -> AuthUser:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing bearer token")
    try:
        claims = decode_token(authorization.split(" ", 1)[1])
    except jwt.PyJWTError:
        raise HTTPException(401, "Invalid or expired token")
    with SessionLocal() as s:   # the database decides tenant and role, not the token
        u = s.get(User, claims.get("sub"))
        if not u or u.tenant_id != claims.get("tid"):
            raise HTTPException(401, "Invalid or expired token")
        return AuthUser(id=u.id, tenant_id=u.tenant_id, role=u.role, email=u.email)


def user_dict(u: User):
    return {"id": u.id, "tenant_id": u.tenant_id, "email": u.email, "role": u.role}


def check_credentials(email: str, password: str):
    if "@" not in email or len(email) > 255:
        raise HTTPException(400, "Enter a valid email address")
    if len(password) < 8:
        raise HTTPException(400, "Password must be at least 8 characters")


class SignupRequest(BaseModel):
    email: str
    password: str
    tenant_name: str


class LoginRequest(BaseModel):
    email: str
    password: str


class NewUserRequest(BaseModel):
    email: str
    password: str
    role: str = "member"


@app.post("/auth/signup", status_code=201)
def signup(req: SignupRequest):
    email = req.email.strip().lower()
    check_credentials(email, req.password)
    name = req.tenant_name.strip()
    if not name:
        raise HTTPException(400, "Organization name is required")
    with SessionLocal() as s:
        if s.scalars(select(User).where(User.email == email)).first():
            raise HTTPException(409, "Email already registered")
        tenant = Tenant(name=name[:200])
        s.add(tenant)
        s.flush()
        user = User(tenant_id=tenant.id, email=email,
                    password_hash=hash_password(req.password), role="admin")
        s.add(user)
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            raise HTTPException(409, "Email already registered")
        return {"token": make_token(user), "user": user_dict(user)}


@app.post("/auth/login")
def login(req: LoginRequest):
    email = req.email.strip().lower()
    with SessionLocal() as s:
        user = s.scalars(select(User).where(User.email == email)).first()
        if not user or not verify_password(req.password, user.password_hash):
            raise HTTPException(401, "Invalid email or password")
        return {"token": make_token(user), "user": user_dict(user)}


@app.get("/me")
def me(user: AuthUser = Depends(current_user)):
    return {"id": user.id, "tenant_id": user.tenant_id, "email": user.email, "role": user.role}


@app.post("/tenant/users", status_code=201)
def add_tenant_user(req: NewUserRequest, user: AuthUser = Depends(current_user)):
    if user.role != "admin":
        raise HTTPException(403, "Only organization admins can add users")
    if req.role not in ("member", "admin"):
        raise HTTPException(400, "Role must be 'member' or 'admin'")
    email = req.email.strip().lower()
    check_credentials(email, req.password)
    with SessionLocal() as s:
        if s.scalars(select(User).where(User.email == email)).first():
            raise HTTPException(409, "Email already registered")
        new = User(tenant_id=user.tenant_id, email=email,
                   password_hash=hash_password(req.password), role=req.role)
        s.add(new)
        try:
            s.commit()
        except IntegrityError:
            s.rollback()
            raise HTTPException(409, "Email already registered")
        return user_dict(new)


# ---------- documents (every query is limited to what this user may see) ----------
def visible(user: AuthUser):
    return (Document.tenant_id == user.tenant_id,
            or_(Document.visibility == "tenant", Document.owner_id == user.id))


def get_visible_doc(s, doc_id: str, user: AuthUser) -> Document:
    d = s.scalars(select(Document).where(Document.id == doc_id, *visible(user))).first()
    if not d:
        raise HTTPException(404, "Document not found")   # 404, not 403: do not reveal it exists
    return d


def latest_job(s, doc_id):
    return s.scalars(
        select(Job).where(Job.document_id == doc_id).order_by(Job.created_at.desc())
    ).first()


def doc_to_dict(d: Document, job: Job | None = None):
    out = {
        "id": d.id, "filename": d.filename, "status": d.status, "error": d.error,
        "visibility": d.visibility, "owner_id": d.owner_id, "chunk_count": d.chunk_count,
        "created_at": d.created_at, "updated_at": d.updated_at,
    }
    if job:
        out.update(job_status=job.status, attempt=job.attempt, max_attempts=job.max_attempts)
    return out


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/documents", status_code=202)
def upload_document(
    file: UploadFile = File(...),
    visibility: str = Form("private"),
    user: AuthUser = Depends(current_user),
):
    if visibility not in ("private", "tenant"):
        raise HTTPException(400, "visibility must be 'private' or 'tenant'")
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File too large (limit 50 MB)")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File does not look like a PDF")

    content_hash = hashlib.sha256(data).hexdigest()[:16]
    with SessionLocal() as s:
        # duplicates are only detected among this user's own documents
        existing = s.scalars(select(Document).where(
            Document.tenant_id == user.tenant_id, Document.owner_id == user.id,
            Document.content_hash == content_hash, Document.status != "failed",
        )).first()
        if existing:
            return {**doc_to_dict(existing, latest_job(s, existing.id)), "duplicate": True}

        doc = Document(tenant_id=user.tenant_id, owner_id=user.id, visibility=visibility,
                       filename=Path(file.filename).name, content_hash=content_hash,
                       storage_path="", status="queued")
        s.add(doc)
        s.flush()
        folder = UPLOAD_DIR / user.tenant_id / doc.id
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / doc.filename
        path.write_bytes(data)
        doc.storage_path = str(path)
        job = Job(document_id=doc.id)
        s.add(job)
        s.commit()
        return {**doc_to_dict(doc, job), "duplicate": False}


@app.get("/documents")
def list_documents(user: AuthUser = Depends(current_user)):
    with SessionLocal() as s:
        docs = s.scalars(
            select(Document).where(*visible(user)).order_by(Document.created_at.desc())
        ).all()
        return [doc_to_dict(d, latest_job(s, d.id)) for d in docs]


@app.get("/documents/{doc_id}")
def get_document(doc_id: str, user: AuthUser = Depends(current_user)):
    with SessionLocal() as s:
        d = get_visible_doc(s, doc_id, user)
        return doc_to_dict(d, latest_job(s, d.id))


@app.post("/documents/{doc_id}/retry", status_code=202)
def retry_document(doc_id: str, user: AuthUser = Depends(current_user)):
    with SessionLocal() as s:
        d = get_visible_doc(s, doc_id, user)
        if d.owner_id != user.id and user.role != "admin":
            raise HTTPException(403, "Only the owner or an admin can retry this document")
        if d.status != "failed":
            raise HTTPException(409, "Only failed documents can be retried")
        job = latest_job(s, d.id)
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
def chat(req: ChatRequest, user: AuthUser = Depends(current_user)):
    from app.generate import answer
    text, hits = answer(req.question.strip(), user.scope)
    return {
        "answer": text,
        "sources": [
            {"filename": h.payload["filename"], "page": h.payload["page"],
             "score": round(float(h.score), 3), "text": h.payload["text"]}
            for h in hits
        ],
    }
