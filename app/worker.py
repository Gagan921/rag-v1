import datetime as dt
import os
import time

from sqlalchemy import and_, or_, select

from app.db import Document, Job, SessionLocal, init_db, now

POLL_S = float(os.getenv("WORKER_POLL_S", "2"))
BACKOFF_BASE_S = float(os.getenv("BACKOFF_BASE_S", "20"))   # retry delays: 20s, 40s, 80s...
LOCK_TIMEOUT_MIN = 20                                       # a "running" job older than this is presumed crashed


def set_doc(doc_id, status, **fields):
    with SessionLocal() as s:
        d = s.get(Document, doc_id)
        d.status = status
        for k, v in fields.items():
            setattr(d, k, v)
        s.commit()


def claim_job():
    """Atomically claim one runnable job. Safe with several workers (SKIP LOCKED)."""
    t = now()
    stale = t - dt.timedelta(minutes=LOCK_TIMEOUT_MIN)
    with SessionLocal() as s:
        job = s.scalars(
            select(Job)
            .where(or_(
                and_(Job.status == "queued", Job.run_after <= t),
                and_(Job.status == "running", Job.locked_at < stale),   # recover from a crashed worker
            ))
            .order_by(Job.run_after)
            .limit(1)
            .with_for_update(skip_locked=True)
        ).first()
        if job is None:
            return None
        doc = s.get(Document, job.document_id)
        job.status = "running"
        job.locked_at = t
        job.attempt += 1                      # a crashed run still counts as an attempt
        if job.attempt > job.max_attempts:
            job.status = "dead"
            job.last_error = "Worker stopped repeatedly while processing this job"
            doc.status, doc.error = "failed", job.last_error
            s.commit()
            return None
        info = (job.id, doc.id, doc.storage_path, job.attempt, job.max_attempts)
        s.commit()
        return info


def finish_ok(job_id, doc_id, n):
    with SessionLocal() as s:
        job, doc = s.get(Job, job_id), s.get(Document, doc_id)
        job.status, job.locked_at, job.last_error = "done", None, None
        doc.status, doc.chunk_count, doc.error = "ready", n, None
        s.commit()


def finish_failed(job_id, doc_id, error, attempt, max_attempts, permanent=False):
    error = error[:500]
    with SessionLocal() as s:
        job, doc = s.get(Job, job_id), s.get(Document, doc_id)
        job.last_error, job.locked_at = error, None
        if permanent or attempt >= max_attempts:
            job.status = "dead"
            doc.status, doc.error = "failed", error
            print(f"   -> failed for good: {error}", flush=True)
        else:
            delay = BACKOFF_BASE_S * 2 ** (attempt - 1)
            job.status = "queued"
            job.run_after = now() + dt.timedelta(seconds=delay)
            doc.status = "queued"
            doc.error = f"Attempt {attempt}/{max_attempts} failed: {error} Retrying in {int(delay)}s."
            print(f"   -> attempt {attempt} failed, retrying in {int(delay)}s: {error}", flush=True)
        s.commit()


def run_job(job_id, doc_id, path, attempt, max_attempts):
    from app.ingest import ingest_pdf   # imported here: it loads the embedding model
    try:
        with SessionLocal() as s:
            d = s.get(Document, doc_id)
            meta = {"document_id": d.id, "tenant_id": d.tenant_id,
                    "owner_id": d.owner_id, "visibility": d.visibility}
        n = ingest_pdf(path, on_status=lambda st: set_doc(doc_id, st), meta=meta)
    except Exception as e:  # noqa: BLE001
        finish_failed(job_id, doc_id, f"{type(e).__name__}: {e}", attempt, max_attempts)
        return
    if n == 0:   # nothing to index: retrying cannot help
        finish_failed(job_id, doc_id, "No text found (scanned PDF?)", attempt, max_attempts, permanent=True)
    else:
        finish_ok(job_id, doc_id, n)
        print(f"   -> ready, {n} chunks", flush=True)


def main():
    init_db()
    from app.config import get_model
    get_model()   # load the embedding model once, up front
    print(f"Worker started (poll {POLL_S}s, backoff base {BACKOFF_BASE_S}s). Ctrl+C to stop.", flush=True)
    while True:
        try:
            info = claim_job()
        except Exception as e:  # noqa: BLE001
            print("Database error, retrying:", e, flush=True)
            time.sleep(5)
            continue
        if info is None:
            time.sleep(POLL_S)
            continue
        print(f"[job {info[0][:8]}] attempt {info[3]}/{info[4]}: {info[2]}", flush=True)
        run_job(*info)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nWorker stopped.")
