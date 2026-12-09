import hashlib
import re
import sys
import uuid
from collections import Counter
from pathlib import Path

import pdfplumber
import pymupdf
from qdrant_client.models import (
    Distance, FieldCondition, Filter, FilterSelector, MatchValue, PayloadSchemaType,
    PointStruct, VectorParams,
)

from app.config import COLLECTION, VECTOR_SIZE, get_client, get_model


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def norm(text: str) -> str:
    """Normalize so 'Page 6' and 'Page 7' count as the same header."""
    return re.sub(r"\d+", "#", " ".join(text.split())).lower()


def chunk_text(text: str, max_chars: int = 800, overlap: int = 100):
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            cut = text.rfind(". ", start + max_chars // 2, end)
            if cut != -1:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        nxt = text.find(" ", start)
        if nxt != -1 and nxt < end:
            start = nxt + 1
    return chunks


def table_chunks(rows, max_chars: int = 1500):
    rows = [[" ".join((c or "").split()) for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if len(rows) < 2:
        return []
    headers = [h or f"col{i + 1}" for i, h in enumerate(rows[0])]
    head = f"Table with columns: {', '.join(headers)}."
    lines = [" | ".join(f"{h}: {v}" for h, v in zip(headers, r) if v) for r in rows[1:]]
    chunks, cur = [], head
    for ln in lines:
        if len(cur) + len(ln) + 1 > max_chars and cur != head:
            chunks.append(cur)
            cur = head
        cur += "\n" + ln
    chunks.append(cur)
    return chunks


def read_block(b):
    """Text, size and boldness of a PyMuPDF 'dict' block."""
    lines, sizes, bolds = [], [], []
    for l in b.get("lines", []):
        t = " ".join("".join(s["text"] for s in l["spans"]).split())
        if t:
            lines.append(t)
        for s in l["spans"]:
            if s["text"].strip():
                sizes.append(s["size"])
                bolds.append(bool(s["flags"] & 16) or "bold" in s["font"].lower())
    if not lines:
        return None
    return {"bbox": b["bbox"], "text": "\n".join(lines), "n_lines": len(lines),
            "size": max(sizes), "bold": all(bolds)}


def heading_depth(text):
    m = re.match(r"^(\d+(?:\.\d+)*)\.?\s", text)
    return len(m.group(1).split(".")) if m else 1


def push_heading(stack, text):
    d = heading_depth(text)
    while stack and stack[-1][0] >= d:
        stack.pop()
    stack.append((d, text[:90]))


def section_path(stack):
    return " > ".join(t for _, t in stack)[:200]


def ensure_collection():
    client = get_client()
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )
        for field in ("tenant_id", "acl_principals", "doc_id"):
            client.create_payload_index(
                COLLECTION, field_name=field, field_schema=PayloadSchemaType.KEYWORD
            )


def delete_doc(doc_id: str):
    get_client().delete(
        COLLECTION,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        ),
    )


def ingest_pdf(path: str, on_status=None, meta: dict | None = None) -> int:
    meta = meta or {}
    status = on_status or (lambda s: None)
    pdf_path = Path(path)
    doc_id = meta.get("document_id") or file_hash(pdf_path)   # unique per document, never shared between tenants
    tenant_id, owner_id = meta.get("tenant_id"), meta.get("owner_id")
    if not tenant_id or not owner_id:
        raise ValueError("tenant_id and owner_id are required: refusing to index chunks without an owner")
    visibility = meta.get("visibility", "private")
    access = {
        "tenant_id": tenant_id, "owner_id": owner_id, "visibility": visibility,
        "acl_principals": [f"t:{tenant_id}"] if visibility == "tenant" else [f"u:{owner_id}"],
    }
    status("parsing")
    doc = pymupdf.open(pdf_path)

    # Pass 1: read blocks and tables per page
    pages, counts = [], Counter()
    with pdfplumber.open(pdf_path) as plumb:
        for page_no, page in enumerate(doc, start=1):
            try:
                tables = plumb.pages[page_no - 1].find_tables()
            except Exception:
                tables = []
            rects = [pymupdf.Rect(t.bbox) for t in tables]
            blocks = []
            for b in page.get_text("dict", sort=True)["blocks"]:
                if b.get("type") != 0:
                    continue
                info = read_block(b)
                if info and not any(pymupdf.Rect(info["bbox"]).intersects(r) for r in rects):
                    blocks.append(info)
            for key in {norm(b["text"]) for b in blocks}:
                counts[key] += 1
            pages.append((page_no, blocks, [(t.bbox, t.extract()) for t in tables]))

    threshold = max(3, len(doc) * 0.5)
    repeated = {k for k, c in counts.items() if c >= threshold}

    # Body font size = most common size by amount of text
    size_weight = Counter()
    for _, blocks, _ in pages:
        for b in blocks:
            if norm(b["text"]) not in repeated:
                size_weight[round(b["size"], 1)] += len(b["text"])
    body = size_weight.most_common(1)[0][0] if size_weight else 10

    def is_heading(b):
        return (b["n_lines"] <= 2 and len(b["text"]) <= 100
                and (b["size"] >= body * 1.12 or (b["bold"] and b["size"] >= body * 0.95)))

    status("chunking")
    # Pass 2: section-aware chunks, heading carried across pages
    stack, headings_seen = [], []
    records, n_tables = [], 0
    for page_no, blocks, tables in pages:
        events = [(b["bbox"][1], "block", b) for b in blocks if norm(b["text"]) not in repeated]
        events += [(bbox[1], "table", rows) for bbox, rows in tables]
        events.sort(key=lambda e: e[0])

        buf, idx = [], 0
        def flush():
            global_idx = None
            nonlocal buf, idx
            if buf:
                sec = section_path(stack)
                for chunk in chunk_text(" ".join(buf)):
                    records.append({"page": page_no, "idx": idx, "type": "text",
                                    "section": sec, "text": chunk})
                    idx += 1
            buf = []

        t_i = 0
        for _, kind, item in events:
            if kind == "block":
                if is_heading(item):
                    flush()
                    push_heading(stack, item["text"].replace("\n", " "))
                    headings_seen.append(f"p{page_no}: {item['text'][:70]}")
                else:
                    buf.append(item["text"].replace("\n", " "))
            else:
                flush()
                sec = section_path(stack)
                for c_i, chunk in enumerate(table_chunks(item)):
                    records.append({"page": page_no, "idx": 1000 + t_i * 10 + c_i,
                                    "type": "table", "section": sec, "text": chunk})
                    n_tables += 1
                t_i += 1
        flush()

    if not records:
        print("No text found. This may be a scanned PDF (we'll handle OCR later).")
        return 0

    for r in records:
        if r["section"]:
            r["text"] = f"[Section: {r['section']}] {r['text']}"

    status("indexing")
    vectors = get_model().encode(
        [r["text"] for r in records], normalize_embeddings=True,
        batch_size=32, show_progress_bar=True,
    )

    ensure_collection()
    delete_doc(doc_id)
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}:{r['page']}:{r['type']}:{r['idx']}")),
            vector=vec.tolist(),
            payload={"doc_id": doc_id, "filename": pdf_path.name, "page": r["page"],
                     "chunk_index": r["idx"], "chunk_type": r["type"],
                     "section": r["section"], "text": r["text"], **access},
        )
        for r, vec in zip(records, vectors)
    ]
    get_client().upsert(COLLECTION, points=points)

    try:
        from app.hybrid import invalidate
        invalidate()
    except Exception:
        pass

    print("\nHeadings detected (body font size %.1f):" % body)
    for h in headings_seen:
        print("  ", h)
    print(f"\nIndexed {len(points)} chunks ({n_tables} table chunks) from {len(doc)} pages; "
          f"removed {len(repeated)} repeated header/footer blocks. doc_id={doc_id}")
    return len(points)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m app.ingest data/your-file.pdf")
        sys.exit(1)
    ingest_pdf(sys.argv[1])
