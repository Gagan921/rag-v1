import sys

from app.config import COLLECTION, QUERY_PREFIX, get_client, get_model


def search(query: str, top_k: int = 5):
    vec = get_model().encode(QUERY_PREFIX + query, normalize_embeddings=True)
    result = get_client().query_points(
        COLLECTION, query=vec.tolist(), limit=top_k, with_payload=True
    )
    return result.points


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python -m app.search "your question"')
        sys.exit(1)
    for rank, hit in enumerate(search(" ".join(sys.argv[1:])), start=1):
        p = hit.payload
        print(f"\n#{rank}  score={hit.score:.3f}  {p['filename']}  page {p['page']}")
        print(p["text"][:300] + ("..." if len(p["text"]) > 300 else ""))


def search_reranked(query: str, top_k: int = 5, candidates: int = 20):
    from app.rerank import rerank
    return rerank(query, search(query, top_k=candidates), top_k=top_k)
