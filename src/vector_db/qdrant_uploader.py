import json
from pathlib import Path

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct


QDRANT_HOST = "localhost"
QDRANT_PORT = 6333

MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"
BGE_M3 = "BAAI/bge-m3"   # çok dilli, Türkçe dahil, ~2.3 GB

PROJECT_ROOT = Path(__file__).resolve().parents[2]



DATASETS = {

    # Yapay zeka kaynakları (kitap bölümleri, ders notu, makaleler)
    # Parçalar: python src/kaynak_hazirla.py
    "kaynak_bge": {
        "collection": "ai_kaynaklar_bge",
        "file": "kaynak_chunks.json",
        "model": BGE_M3
    },

    # Aynı parçalar, kendi kaynaklarımızla fine-tune edilmiş bge-m3 ile
    # (src/finetune/mac_egitim.py -> models/bge-m3-ai). Model değişince bütün
    # parçaların vektörleri de yeniden hesaplanmalı, o yüzden ayrı koleksiyon.
    # Yükleme: python src/vector_db/qdrant_uploader.py kaynak_bge_ft
    "kaynak_bge_ft": {
        "collection": "ai_kaynaklar_bge_ft",
        "file": "kaynak_chunks.json",
        "model": str(PROJECT_ROOT / "models" / "bge-m3-ai")
    },

    # Tam fine-tuning (Colab T4, 24/24 katman, kelime tablosu donuk) -> models/bge-m3-ai-tam
    # Yükleme: python src/vector_db/qdrant_uploader.py kaynak_bge_ft_tam
    "kaynak_bge_ft_tam": {
        "collection": "ai_kaynaklar_bge_ft_tam",
        "file": "kaynak_chunks.json",
        "model": str(PROJECT_ROOT / "models" / "bge-m3-ai-tam")
    },

    # v2: zor negatiflerle, 2 tur (src/finetune/colab_egitim_v2.py) -> models/bge-m3-ai-v2
    # Yükleme: python src/vector_db/qdrant_uploader.py kaynak_bge_ft_v2
    "kaynak_bge_ft_v2": {
        "collection": "ai_kaynaklar_bge_ft_v2",
        "file": "kaynak_chunks.json",
        "model": str(PROJECT_ROOT / "models" / "bge-m3-ai-v2")
    },
}




import os as _os
from pathlib import Path as _Path


def _qdrant_ayarlari():
    # Varsayılan: Docker'da çalışan Qdrant sunucusu (docker compose up -d).
    # Docker'sız yerel mod için terminalde: export QDRANT_MODE=yerel
    #   (veriler proje/qdrant_data klasörüne yazılır)
    if _os.environ.get("QDRANT_MODE", "docker") != "yerel":
        return {"host": QDRANT_HOST, "port": QDRANT_PORT}
    return {"path": str(_Path(__file__).resolve().parents[2] / "qdrant_data")}


client = QdrantClient(
    **_qdrant_ayarlari()
)



# Adım 5: model artık her veri setinde ayrı seçilebiliyor.
# Modeller ilk kullanıldığında yüklenir (ikisini birden açmaz).
_MODELLER = {}


def get_model(name):
    if name not in _MODELLER:
        print(f"{name} modeli yükleniyor...")
        m = SentenceTransformer(name)
        m.max_seq_length = 512   # parçalarımız kısa, hız için yeterli
        _MODELLER[name] = m
        print("Model başarıyla yüklendi.")
    return _MODELLER[name]

model = None  # aşağıda her veri seti için seçiliyor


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

    # 32'şerli gruplar hâlinde: tek tek yüklemekten çok daha hızlı.
    # id = sıra numarası (1'den başlar); BM25 tarafı da aynı numarayı kullanır.
    GRUP = 32
    kayitlar = [
        (index, chunk) for index, chunk in enumerate(chunks, start=1)
        if chunk.get("text", "").strip()
    ]
    for bas in range(0, len(kayitlar), GRUP):
        grup = kayitlar[bas: bas + GRUP]
        vektorler = model.encode(
            [chunk["text"].strip() for _, chunk in grup],
            normalize_embeddings=True,
            batch_size=GRUP
        )
        points = [
            PointStruct(
                id=index,
                vector=vektor.tolist(),
                payload=create_payload(chunk, chunking_method)
            )
            for (index, chunk), vektor in zip(grup, vektorler)
        ]
        client.upsert(collection_name=collection_name, points=points)
        print(f"{min(bas + GRUP, len(kayitlar))}/{len(kayitlar)} Qdrant'a yüklendi.", flush=True)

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

        if dataset.get("model", "").startswith("/") and not Path(dataset["model"]).exists():
            print(f"\n'{chunking_method}' atlanıyor: model klasörü yok ({dataset['model']})")
            continue

        model = get_model(dataset.get("model", MODEL_NAME))

        if not client.collection_exists(dataset["collection"]):
            from qdrant_client.models import Distance, VectorParams
            client.create_collection(
                collection_name=dataset["collection"],
                vectors_config=VectorParams(
                    size=model.get_embedding_dimension(),
                    distance=Distance.COSINE,
                ),
            )
            print(f"'{dataset['collection']}' oluşturuldu.")

        chunks = load_chunks(
            dataset["file"]
        )

        # Koleksiyon bu parça dosyasıyla zaten dolduysa atla. Parça sayısı
        # değiştiyse (yeni PDF eklendi) numaralar kaydığı için koleksiyon
        # silinip baştan doldurulur; BM25 tarafı da aynı numaraları kullanıyor.
        dolu = client.get_collection(dataset["collection"]).points_count
        beklenen = sum(1 for c in chunks if c.get("text", "").strip())
        def _ayni_metin():
            # Sayı aynı olsa da parçalar değişmiş olabilir: ilk, orta ve son parçanın metnini karşılaştır
            dolu_parcalar = [(i, c) for i, c in enumerate(chunks, start=1) if c.get("text", "").strip()]
            ornek = [dolu_parcalar[0], dolu_parcalar[len(dolu_parcalar) // 2], dolu_parcalar[-1]]
            noktalar = {p.id: p.payload for p in client.retrieve(dataset["collection"], ids=[i for i, _ in ornek])}
            return all(noktalar.get(i, {}).get("text") == c.get("text") for i, c in ornek)
        if dolu == beklenen and _ayni_metin():
            print(f"\n'{dataset['collection']}' zaten güncel ({dolu} parça), atlanıyor.")
            continue
        if dolu:
            print(f"\n'{dataset['collection']}' eski ({dolu} parça, şimdi {beklenen}, ya da parçalar değişmiş); baştan yükleniyor.")
            boyut = client.get_collection(dataset["collection"]).config.params.vectors.size
            from qdrant_client.models import Distance, VectorParams
            client.delete_collection(dataset["collection"])
            client.create_collection(
                collection_name=dataset["collection"],
                vectors_config=VectorParams(size=boyut, distance=Distance.COSINE),
            )

        upload_chunks(
            chunks=chunks,
            collection_name=dataset["collection"],
            chunking_method=chunking_method
        )

        show_point_count(
            dataset["collection"]
        )
