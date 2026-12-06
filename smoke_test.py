from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "smoke_test"

model = SentenceTransformer(MODEL, device="cpu")
client = QdrantClient(url="http://localhost:6333")

if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)
client.create_collection(
    COLLECTION,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

texts = [
    "Qdrant is a vector database.",
    "Bananas are rich in potassium.",
    "FastAPI is a Python web framework.",
]
vectors = model.encode(texts, normalize_embeddings=True)
client.upsert(
    COLLECTION,
    points=[
        PointStruct(id=i, vector=v.tolist(), payload={"text": t})
        for i, (v, t) in enumerate(zip(vectors, texts))
    ],
)

q = model.encode("Which database stores embeddings?", normalize_embeddings=True)
hits = client.query_points(COLLECTION, query=q.tolist(), limit=1).points
print("Top hit:", hits[0].payload["text"], "| score:", round(hits[0].score, 3))
