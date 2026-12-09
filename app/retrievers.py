from app.generate import MIN_SCORE
from app.hybrid import search_hybrid
from app.rerank import rerank
from app.search import search


def get_retriever(mode, scope):
    if mode == "dense":
        return (lambda q, k: search(q, scope, top_k=k)), MIN_SCORE
    if mode == "rerank":
        return (lambda q, k: rerank(q, search(q, scope, top_k=20), top_k=k)), -8.0
    if mode == "hybrid":
        return (lambda q, k: search_hybrid(q, scope, top_k=k)), MIN_SCORE
    if mode == "hybrid_rerank":
        return (lambda q, k: rerank(q, search_hybrid(q, scope, top_k=20), top_k=k)), -8.0
    raise ValueError(f"unknown MODE: {mode}")
