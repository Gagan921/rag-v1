from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

QDRANT_URL = "http://localhost:6333"
COLLECTION = "docs_v1"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTOR_SIZE = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_model = None
_client = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model


def get_client():
    global _client
    if _client is None:
        _client = QdrantClient(url=QDRANT_URL)
    return _client
