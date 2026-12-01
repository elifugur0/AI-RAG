import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient


PROJECT_ROOT = Path(__file__).resolve().parents[2]

QDRANT_HOST = "localhost"
QDRANT_PORT = 6333

MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"

RETRIEVAL_TOP_K = 10
FINAL_TOP_K = 5

RRF_K = 60


DATASETS = {
    "Semantic": {
        "collection": "education_semantic",
        "file": "ogretmenlikKanunu_semantic_chunks.json"
    },

    "Chonkie": {
        "collection": "education_chonkie",
        "file": "ogretmenlikKanunu_chonkie_token_256_chunks.json"
    },

    "LangChain": {
        "collection": "education_langchain",
        "file": "ogretmenlikKanunu_langchain_chunks.json"
    }
}



TEST_QUESTIONS = [
    "Disiplin cezasına nasıl itiraz edilir?",

    "Öğretmen adayına savunma yapması için en az kaç gün verilir?",

    "Öğretmen adayları hakkında disiplin soruşturması açmaya kim yetkilidir?",

    "Akademiden çıkarma cezası alan öğretmen adayı sözleşmeli öğretmen olabilir mi?",

    "Disiplin soruşturması en geç kaç gün içinde sonuçlandırılmalıdır?"
]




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


print("mxbai modeli yükleniyor...")

model = SentenceTransformer(
    MODEL_NAME
)

print("Model başarıyla yüklendi.")



def tokenize(text):

    text = text.lower()

    tokens = re.findall(
        r"[a-zçğıöşü0-9]+",
        text
    )

    return tokens


def load_chunks(file_name):

    file_path = (
        PROJECT_ROOT
        / "data"
        / "chunks"
        / file_name
    )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    return chunks


def create_bm25_index(chunks):

    tokenized_corpus = []

    for chunk in chunks:

        text = chunk.get(
            "text",
            ""
        )

        tokenized_corpus.append(
            tokenize(text)
        )

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    return bm25



def dense_search(
    collection_name,
    question_vector
):

    response = client.query_points(
        collection_name=collection_name,
        query=question_vector.tolist(),
        limit=RETRIEVAL_TOP_K,
        with_payload=True
    )

    results = []

    for rank, point in enumerate(
        response.points,
        start=1
    ):

        results.append(
            {
                "id": point.id,
                "rank": rank,
                "score": point.score,
                "payload": point.payload or {}
            }
        )

    return results



def bm25_search(
    question,
    chunks,
    bm25
):

    question_tokens = tokenize(
        question
    )

    scores = bm25.get_scores(
        question_tokens
    )

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )[:RETRIEVAL_TOP_K]

    results = []

    for rank, index in enumerate(
        ranked_indices,
        start=1
    ):

        results.append(
            {
                
                "id": index + 1,
                "rank": rank,
                "score": float(scores[index]),
                "payload": chunks[index]
            }
        )

    return results



def reciprocal_rank_fusion(
    dense_results,
    bm25_results
):

    combined = {}




    for result in dense_results:

        point_id = result["id"]

        if point_id not in combined:

            combined[point_id] = {
                "id": point_id,
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
                "payload": result["payload"]
            }

        combined[point_id]["dense_rank"] = result["rank"]

        combined[point_id]["dense_score"] = result["score"]

        combined[point_id]["rrf_score"] += (
            1 / (RRF_K + result["rank"])
        )



    for result in bm25_results:

        point_id = result["id"]

        if point_id not in combined:

            combined[point_id] = {
                "id": point_id,
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
                "payload": result["payload"]
            }

        combined[point_id]["bm25_rank"] = result["rank"]

        combined[point_id]["bm25_score"] = result["score"]

        combined[point_id]["rrf_score"] += (
            1 / (RRF_K + result["rank"])
        )



    final_results = sorted(
        combined.values(),
        key=lambda result: result["rrf_score"],
        reverse=True
    )

    return final_results[:FINAL_TOP_K]


def print_hybrid_results(
    method_name,
    results
):

    print("\n" + "=" * 80)

    print(
        f"{method_name.upper()} - HYBRID SONUÇLARI"
    )

    print("=" * 80)

    for rank, result in enumerate(
        results,
        start=1
    ):

        payload = result["payload"]

        print("\n" + "-" * 80)

        print(
            f"SONUÇ {rank}"
        )

        print(
            f"RRF Score: {result['rrf_score']:.6f}"
        )

        print(
            "Dense Rank:",
            result["dense_rank"]
        )

        print(
            "Dense Score:",
            result["dense_score"]
        )

        print(
            "BM25 Rank:",
            result["bm25_rank"]
        )

        print(
            "BM25 Score:",
            result["bm25_score"]
        )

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


def test_dataset(
    method_name,
    dataset,
    question,
    question_vector
):

    chunks = load_chunks(
        dataset["file"]
    )

    bm25 = create_bm25_index(
        chunks
    )


    
    dense_results = dense_search(
        collection_name=dataset["collection"],
        question_vector=question_vector
    )


    
    bm25_results = bm25_search(
        question=question,
        chunks=chunks,
        bm25=bm25
    )


    
    hybrid_results = reciprocal_rank_fusion(
        dense_results=dense_results,
        bm25_results=bm25_results
    )


    print_hybrid_results(
        method_name=method_name,
        results=hybrid_results
    )


def run_hybrid_tests():

    print("\n" + "#" * 80)
    print("HYBRID RETRIEVAL TESTİ")
    print("#" * 80)

    print(
        f"Toplam test sorusu: {len(TEST_QUESTIONS)}"
    )

    print(
        f"Dense/BM25 aday sayısı: Top-{RETRIEVAL_TOP_K}"
    )

    print(
        f"Final Hybrid sonuç sayısı: Top-{FINAL_TOP_K}"
    )

    print(
        f"RRF k değeri: {RRF_K}"
    )


    for question_number, question in enumerate(
        TEST_QUESTIONS,
        start=1
    ):

        print("\n\n" + "*" * 80)

        print(
            f"SORU {question_number}/{len(TEST_QUESTIONS)}"
        )

        print("*" * 80)

        print("\nSoru:")
        print(question)


        
        question_vector = model.encode(
            question,
            normalize_embeddings=True
        )


        for method_name, dataset in DATASETS.items():

            test_dataset(
                method_name=method_name,
                dataset=dataset,
                question=question,
                question_vector=question_vector
            )



if __name__ == "__main__":

    run_hybrid_tests()