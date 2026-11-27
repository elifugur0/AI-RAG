import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct


QDRANT_HOST = "localhost"
QDRANT_PORT = 6333

MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]



DATASETS = {

    "semantic": {
        "collection": "education_semantic",
        "file": "ogretmenlikKanunu_semantic_chunks.json"
    },

    "chonkie": {
        "collection": "education_chonkie",
        "file": "ogretmenlikKanunu_chonkie_token_256_chunks.json"
    },

    "langchain": {
        "collection": "education_langchain",
        "file": "ogretmenlikKanunu_langchain_chunks.json"
    }
}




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


print("mxbai modeli yükleniyor...")

model = SentenceTransformer(
    MODEL_NAME
)

print("Model başarıyla yüklendi.")


def load_chunks(file_name):

    json_path = (
        PROJECT_ROOT
        / "data"
        / "chunks"
        / file_name
    )

    print("\nChunk dosyası okunuyor:")
    print(json_path)

    with open(
        json_path,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    print(
        f"Toplam chunk sayısı: {len(chunks)}"
    )

    return chunks


def create_payload(
    chunk,
    chunking_method
):

    payload = dict(chunk)

    payload["chunking_method"] = chunking_method

    return payload


def upload_chunks(
    chunks,
    collection_name,
    chunking_method
):

    print(
        f"\n'{collection_name}' için "
        "embedding ve yükleme başlıyor..."
    )

    for index, chunk in enumerate(
        chunks,
        start=1
    ):

        text = chunk.get(
            "text",
            ""
        ).strip()

        if not text:

            print(
                f"{index}. chunk boş olduğu için atlandı."
            )

            continue


        embedding = model.encode(
            text,
            normalize_embeddings=True
        )


        point = PointStruct(

            id=index,

            vector=embedding.tolist(),

            payload=create_payload(
                chunk,
                chunking_method
            )
        )


        client.upsert(

            collection_name=collection_name,

            points=[point]
        )

        print(
            f"{index}/{len(chunks)} "
            f"Qdrant'a yüklendi."
        )

    print(
        f"\n'{collection_name}' yükleme işlemi tamamlandı."
    )


def show_point_count(
    collection_name
):

    collection_info = client.get_collection(
        collection_name=collection_name
    )

    print("\n" + "=" * 60)
    print("QDRANT YÜKLEME SONUCU")
    print("=" * 60)

    print(
        f"Collection: {collection_name}"
    )

    print(
        f"Point sayısı: "
        f"{collection_info.points_count}"
    )



if __name__ == "__main__":

    # Komut satırından yöntem verilebilir: python qdrant_uploader.py semantic
    # Verilmezse üç yöntemin hepsi yüklenir.
    import sys as _sys

    methods = _sys.argv[1:] or list(DATASETS)

    for chunking_method in methods:

        dataset = DATASETS[
            chunking_method
        ]

        if client.get_collection(dataset["collection"]).points_count:
            print(f"\n'{dataset['collection']}' zaten dolu, atlanıyor.")
            continue

        chunks = load_chunks(
            dataset["file"]
        )

        upload_chunks(
            chunks=chunks,
            collection_name=dataset["collection"],
            chunking_method=chunking_method
        )

        show_point_count(
            dataset["collection"]
        )
