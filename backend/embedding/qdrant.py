import sys
import uuid
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from config import qdrantSettings

sharedClient = None


# parçanın kalıcı kimliği: pdf + bölüm + parça no + metin aynıysa id de aynı kalır
def chunkId(chunk):
    text = chunk.get("text", "").strip()
    key = f'{chunk.get("doc_id")}|{chunk.get("section_id")}|{chunk.get("part")}|{text}'
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def getClient():
    global sharedClient
    if sharedClient is None:
        sharedClient = QdrantClient(**qdrantSettings())
    return sharedClient


def createCollection(name, vectorSize, recreate=False):
    client = getClient()
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        # cosine benzerliği ile arama yapılacak
        vectorConfig = VectorParams(size=vectorSize, distance=Distance.COSINE)
        client.create_collection(collection_name=name, vectors_config=vectorConfig)
        print(f"Collection created: {name}")


def pointCount(name):
    client = getClient()
    if not client.collection_exists(name):
        return 0
    return client.get_collection(name).points_count


def showCollections():
    client = getClient()
    collections = client.get_collections().collections
    print(f"Qdrant is reachable. {len(collections)} collection(s):")
    for c in collections:
        print(f"  {c.name}: {pointCount(c.name)} points")


if __name__ == "__main__":
    try:
        showCollections()
    except Exception as error:
        print(f"Could not reach Qdrant ({type(error).__name__}). Is Docker Desktop running? "
              "Start it with: docker compose up -d")
