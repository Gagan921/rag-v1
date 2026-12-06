from sentence_transformers import CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-TinyBERT-L-2-v2"
RERANK_MIN = 0.0  # placeholder; we'll tune it from the eval output

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANK_MODEL, device="cpu")
    return _reranker


def rerank(query, hits, top_k=5):
    if not hits:
        return []
    pairs = [(query, h.payload["text"]) for h in hits]
    scores = get_reranker().predict(pairs)
    for h, s in zip(hits, scores):
        h.score = float(s)
    return sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]
