"""
Qdrant vector database: connection and collection helpers.

Qdrant runs in Docker (docker compose up -d). For a Docker-less local copy:
    export QDRANT_MODE=local      (data goes to qdrant_data/)

Run directly to check the connection and list the collections:
    python backend/embedding/qdrant.py
"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from config import qdrant_settings

_client = None


def get_client():
    global _client
    if _client is None:
        _client = QdrantClient(**qdrant_settings())
    return _client


def create_collection(name, vector_size, recreate=False):
    """Creates an empty cosine-similarity collection. recreate=True deletes the old one first."""
    client = get_client()
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(collection_name=name,
                                 vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE))
        print(f"Collection created: {name}")


def point_count(name):
    client = get_client()
    return client.get_collection(name).points_count if client.collection_exists(name) else 0


def show_collections():
    client = get_client()
    collections = client.get_collections().collections
    print(f"Qdrant is reachable. {len(collections)} collection(s):")
    for c in collections:
        print(f"  {c.name}: {point_count(c.name)} points")


if __name__ == "__main__":
    try:
        show_collections()
    except Exception as error:
        print(f"Could not reach Qdrant ({type(error).__name__}). Is Docker Desktop running? "
              "Start it with: docker compose up -d")
