import os
import re
from types import SimpleNamespace

from rank_bm25 import BM25Okapi

from app.config import COLLECTION, get_client
from app.search import search

SPARSE_W = float(os.getenv("SPARSE_W", "0.25"))

STOP = set("""a an the is are was were be been being what which who whom how does do did
of to in on for and or it its that this these those with by as at from when why can should
could would will i my me we you your there their if each used use also than then so such
about into over under between""".split())

_cache = {"n": None, "points": None, "bm25": None}


def tokenize(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def _load():
    client = get_client()
    n = client.count(COLLECTION, exact=True).count
    if _cache["n"] != n:
        points, offset = [], None
        while True:
            batch, offset = client.scroll(
                COLLECTION, limit=256, offset=offset, with_payload=True, with_vectors=False
            )
            points += batch
            if offset is None:
                break
        _cache.update(
            n=n, points=points,
            bm25=BM25Okapi([tokenize(p.payload["text"]) for p in points]),
        )
    return _cache["points"], _cache["bm25"]


def search_hybrid(query, top_k=5, candidates=20, k_rrf=60):
    dense = search(query, top_k=candidates)
    points, bm25 = _load()
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(points)), key=lambda i: scores[i], reverse=True)[:candidates]
    sparse = [points[i] for i in order if scores[i] > 0]

    fused, items = {}, {}
    for lst, w in ((dense, 1.0), (sparse, SPARSE_W)):
        for rank, p in enumerate(lst, start=1):
            fused[p.id] = fused.get(p.id, 0.0) + w / (k_rrf + rank)
            items.setdefault(p.id, p)
    dense_score = {p.id: p.score for p in dense}

    ranked = sorted(fused, key=fused.get, reverse=True)[:top_k]
    # score = dense cosine (0.0 for keyword-only hits) so the refusal cutoff keeps working
    return [
        SimpleNamespace(id=i, payload=items[i].payload, score=dense_score.get(i, 0.0))
        for i in ranked
    ]


def invalidate():
    _cache["n"] = None
