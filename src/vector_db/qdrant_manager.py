from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams
)


QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
VECTOR_SIZE = 1024


COLLECTIONS = [
    "education_mevzuat_bge",
    "education_semantic_ctx_bge",
    "education_semantic_ctx",
    "education_semantic",
    "education_chonkie",
    "education_langchain"
]



import os as _os
from pathlib import Path as _Path


def _qdrant_ayarlari():
    # Varsayılan: Docker gerektirmeyen yerel mod (veriler proje/qdrant_data klasöründe).
    # Docker'daki Qdrant'ı kullanmak için terminalde: export QDRANT_MODE=docker
    if _os.environ.get("QDRANT_MODE") == "docker":
        return {"host": QDRANT_HOST, "port": QDRANT_PORT}
    return {"path": str(_Path(__file__).resolve().parents[2] / "qdrant_data")}


client = QdrantClient(
    **_qdrant_ayarlari()
)


def collection_exists(collection_name):

    return client.collection_exists(
        collection_name=collection_name
    )



def create_collection(collection_name):

    if collection_exists(collection_name):

        print(
            f"'{collection_name}' zaten mevcut."
        )

        return


    client.create_collection(

        collection_name=collection_name,

        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE
        )
    )


    print(
        f"'{collection_name}' başarıyla oluşturuldu."
    )



def create_all_collections():

    print("=" * 60)
    print("QDRANT COLLECTION OLUŞTURMA")
    print("=" * 60)

    for collection_name in COLLECTIONS:

        create_collection(
            collection_name
        )



def show_collections():

    collections = client.get_collections()

    print("\n" + "=" * 60)
    print("MEVCUT QDRANT COLLECTION'LARI")
    print("=" * 60)

    for collection in collections.collections:

        collection_info = client.get_collection(
            collection_name=collection.name
        )

        print(
            f"\nCollection: {collection.name}"
        )

        print(
            f"Point sayısı: "
            f"{collection_info.points_count}"
        )



if __name__ == "__main__":

    create_all_collections()

    show_collections()