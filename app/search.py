import sys

from app.config import COLLECTION, QUERY_PREFIX, get_client, get_model
from app.security import qdrant_filter


def search(query: str, scope, top_k: int = 5):
    flt = qdrant_filter(scope)   # raises if there is no valid scope
    client = get_client()
    if not client.collection_exists(COLLECTION):
        return []
    vec = get_model().encode(QUERY_PREFIX + query, normalize_embeddings=True)
    return client.query_points(
        COLLECTION, query=vec.tolist(), query_filter=flt, limit=top_k, with_payload=True
    ).points


if __name__ == "__main__":
    import os

    from app.security import scope_for_email

    if len(sys.argv) < 2:
        print('Usage: EVAL_EMAIL=you@example.com python -m app.search "your question"')
        sys.exit(1)
    scope = scope_for_email(os.environ.get("EVAL_EMAIL", ""))
    for rank, hit in enumerate(search(" ".join(sys.argv[1:]), scope), start=1):
        p = hit.payload
        print(f"\n#{rank}  score={hit.score:.3f}  {p['filename']}  page {p['page']}")
        print(p["text"][:300] + ("..." if len(p["text"]) > 300 else ""))
