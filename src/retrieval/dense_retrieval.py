from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


# =========================================================
# AYARLAR
# =========================================================

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333

MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"

COLLECTIONS = {
    "Semantic": "education_semantic",
    "Chonkie": "education_chonkie",
    "LangChain": "education_langchain"
}

TOP_K = 5


# =========================================================
# TEST SORULARI
# =========================================================

TEST_QUESTIONS = [

    # -----------------------------------------------------
    # POZİTİF SORULAR
    # Kaynakta cevabı bulunan sorular
    # -----------------------------------------------------

    "Disiplin cezasına nasıl itiraz edilir?",

    "Öğretmen adayına savunma yapması için en az kaç gün verilir?",

    "Öğretmen adayları hakkında disiplin soruşturması açmaya kim yetkilidir?",

    "Akademiden çıkarma cezası alan öğretmen adayı sözleşmeli öğretmen olabilir mi?",

    "Disiplin soruşturması en geç kaç gün içinde sonuçlandırılmalıdır?",


    # -----------------------------------------------------
    # NEGATİF SORULAR
    # Kaynakta cevabı bulunmaması beklenen sorular
    # -----------------------------------------------------

    "Öğretmen adaylarına ücretsiz yemek verilir mi?",

    "Öğretmen adaylarına servis hizmeti sağlanır mı?",

    "Öğretmen adaylarının yurt ücretleri Bakanlık tarafından karşılanır mı?"
]


# =========================================================
# QDRANT BAĞLANTISI
# =========================================================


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


# =========================================================
# EMBEDDING MODELİ
# =========================================================

print("mxbai modeli yükleniyor...")

model = SentenceTransformer(MODEL_NAME)

print("Model başarıyla yüklendi.")


# =========================================================
# DENSE RETRIEVAL
# =========================================================

def dense_search(
    collection_name,
    method_name,
    question_vector
):

    response = client.query_points(
        collection_name=collection_name,
        query=question_vector.tolist(),
        limit=TOP_K,
        with_payload=True
    )

    results = response.points

    print("\n" + "=" * 80)
    print(f"{method_name.upper()} SONUÇLARI")
    print("=" * 80)

    for rank, result in enumerate(results, start=1):

        payload = result.payload or {}

        print("\n" + "-" * 80)

        print(f"SONUÇ {rank}")
        print(f"Score: {result.score:.4f}")

        print(
            "Kanun:",
            payload.get(
                "law_name",
                "Bilinmiyor"
            )
        )

        print(
            "Madde:",
            payload.get(
                "article_number",
                "Bilinmiyor"
            )
        )

        print(
            "Madde Başlığı:",
            payload.get(
                "article_title",
                "Bilinmiyor"
            )
        )

        print(
            "Chunking:",
            payload.get(
                "chunking_method",
                "Bilinmiyor"
            )
        )

        print("\nMetin:")

        print(
            payload.get(
                "text",
                "Metin bulunamadı."
            )
        )


# =========================================================
# TEK BİR SORUYU TÜM COLLECTION'LARDA TEST ET
# =========================================================

def compare_collections(question):

    print("\n\n")
    print("#" * 80)
    print("TEST SORUSU")
    print("#" * 80)

    print(question)

    # Aynı soru yalnızca bir kez embedding'e çevrilir.
    question_vector = model.encode(
        question,
        normalize_embeddings=True
    )

    print(
        "\nSoru vector boyutu:",
        len(question_vector)
    )

    # Aynı query vector üç collection'da aranır.
    for method_name, collection_name in COLLECTIONS.items():

        dense_search(
            collection_name=collection_name,
            method_name=method_name,
            question_vector=question_vector
        )


# =========================================================
# TÜM TEST SORULARINI ÇALIŞTIR
# =========================================================

def run_dense_tests():

    print("\n" + "#" * 80)
    print("DENSE RETRIEVAL TESTİ")
    print("#" * 80)

    print(
        f"Toplam test sorusu: {len(TEST_QUESTIONS)}"
    )

    print(
        f"Her soru için getirilecek sonuç: Top-{TOP_K}"
    )

    for question_number, question in enumerate(
        TEST_QUESTIONS,
        start=1
    ):

        print("\n\n")
        print("*" * 80)

        print(
            f"SORU {question_number}/{len(TEST_QUESTIONS)}"
        )

        print("*" * 80)

        compare_collections(question)


# =========================================================
# PROGRAM
# =========================================================

if __name__ == "__main__":

    run_dense_tests()