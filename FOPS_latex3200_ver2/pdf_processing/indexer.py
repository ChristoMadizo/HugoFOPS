"""
Tworzenie kolekcji Qdrant i upload punktów.
"""
from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance, VectorParams, PointStruct,
    SparseVectorParams, SparseIndexParams,
)


def create_collection(client: QdrantClient, collection_name: str):
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(
        collection_name=collection_name,
        vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)},
        sparse_vectors_config={"sparse": SparseVectorParams(
            index=SparseIndexParams(on_disk=False)
        )},
    )


def upload_to_qdrant(points: list[PointStruct], cfg):
    """
    Tworzy kolekcję od zera i uploaduje punkty batchami po 100.
    cfg musi mieć: QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME.
    """
    client = QdrantClient(host=cfg.QDRANT_HOST, port=cfg.QDRANT_PORT)
    create_collection(client, cfg.COLLECTION_NAME)
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(collection_name=cfg.COLLECTION_NAME, points=points[i:i + batch_size])
    print(f"Uploaded {len(points)} points to '{cfg.COLLECTION_NAME}'")
