import json
import re
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from answerability import check_answerability


PROJECT_ROOT = Path(__file__).resolve().parents[2]

GENERATION_PATH = (
    PROJECT_ROOT
    / "src"
    / "generation"
)

if str(GENERATION_PATH) not in sys.path:
    sys.path.append(
        str(GENERATION_PATH)
    )

from answer_generator import generate_answer



QDRANT_HOST = "localhost"
QDRANT_PORT = 6333


import os as _os
from pathlib import Path as _Path


def _qdrant_ayarlari():
    # Varsayılan: Docker gerektirmeyen yerel mod (veriler proje/qdrant_data klasöründe).
    # Docker'daki Qdrant'ı kullanmak için terminalde: export QDRANT_MODE=docker
    if _os.environ.get("QDRANT_MODE") == "docker":
        return {"host": QDRANT_HOST, "port": QDRANT_PORT}
    return {"path": str(_Path(__file__).resolve().parents[2] / "qdrant_data")}


client = QDRANTClient = QdrantClient(
    **_qdrant_ayarlari()
)


MODEL_NAME = (
    "mixedbread-ai/"
    "mxbai-embed-large-v1"
)

print("mxbai modeli yükleniyor...")

model = SentenceTransformer(
    MODEL_NAME
)

print("Model başarıyla yüklendi.")



DENSE_TOP_K = 10
BM25_TOP_K = 10
FINAL_TOP_K = 5

RRF_K = 60


DATASETS = {

    "semantic": {
        "collection":
            "education_semantic",

        "file":
            "ogretmenlikKanunu_semantic_chunks.json"
    },

    "chonkie": {
        "collection":
            "education_chonkie",

        "file":
            "ogretmenlikKanunu_chonkie_token_256_chunks.json"
    },

    "langchain": {
        "collection":
            "education_langchain",

        "file":
            "ogretmenlikKanunu_langchain_chunks.json"
    }
}


def tokenize(text):

    return re.findall(
        r"[a-zçğıöşü0-9]+",
        text.lower()
    )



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

    tokenized_chunks = [
        tokenize(
            chunk.get(
                "text",
                ""
            )
        )
        for chunk in chunks
    ]

    bm25 = BM25Okapi(
        tokenized_chunks
    )

    return bm25



def dense_search(
    question,
    collection_name,
    top_k=DENSE_TOP_K
):

    question_vector = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()


    response = client.query_points(
        collection_name=collection_name,
        query=question_vector,
        limit=top_k,
        with_payload=True
    )


    results = []


    for rank, point in enumerate(
        response.points,
        start=1
    ):

        results.append({
            "id":
                point.id,

            "rank":
                rank,

            "score":
                point.score,

            "payload":
                point.payload
        })


    return results



def bm25_search(
    question,
    chunks,
    bm25,
    top_k=BM25_TOP_K
):

    tokenized_question = tokenize(
        question
    )


    scores = bm25.get_scores(
        tokenized_question
    )


    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )[:top_k]


    results = []


    for rank, index in enumerate(
        ranked_indices,
        start=1
    ):

        results.append({
            "id":
                index + 1,

            "rank":
                rank,

            "score":
                float(
                    scores[index]
                ),

            "payload":
                chunks[index]
        })


    return results


def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    rrf_k=RRF_K
):

    fused_results = {}


    for result in dense_results:

        point_id = result["id"]

        if point_id not in fused_results:

            fused_results[
                point_id
            ] = {
                "id":
                    point_id,

                "payload":
                    result["payload"],

                "rrf_score":
                    0.0,

                "dense_rank":
                    None,

                "dense_score":
                    None,

                "bm25_rank":
                    None,

                "bm25_score":
                    None
            }


        fused_results[
            point_id
        ]["dense_rank"] = (
            result["rank"]
        )


        fused_results[
            point_id
        ]["dense_score"] = (
            result["score"]
        )


        fused_results[
            point_id
        ]["rrf_score"] += (
            1
            /
            (
                rrf_k
                + result["rank"]
            )
        )


    for result in bm25_results:

        point_id = result["id"]

        if point_id not in fused_results:

            fused_results[
                point_id
            ] = {
                "id":
                    point_id,

                "payload":
                    result["payload"],

                "rrf_score":
                    0.0,

                "dense_rank":
                    None,

                "dense_score":
                    None,

                "bm25_rank":
                    None,

                "bm25_score":
                    None
            }


        fused_results[
            point_id
        ]["bm25_rank"] = (
            result["rank"]
        )


        fused_results[
            point_id
        ]["bm25_score"] = (
            result["score"]
        )


        fused_results[
            point_id
        ]["rrf_score"] += (
            1
            /
            (
                rrf_k
                + result["rank"]
            )
        )


    ranked_results = sorted(
        fused_results.values(),
        key=lambda item:
            item["rrf_score"],
        reverse=True
    )


    return ranked_results



def hybrid_retrieve(
    question,
    chunking_method="semantic"
):

    if chunking_method not in DATASETS:

        raise ValueError(
            "Geçersiz chunking yöntemi: "
            f"{chunking_method}"
        )


    dataset = DATASETS[
        chunking_method
    ]


    chunks = load_chunks(
        dataset["file"]
    )


    bm25 = create_bm25_index(
        chunks
    )


    dense_results = dense_search(
        question=question,
        collection_name=(
            dataset["collection"]
        )
    )


    bm25_results = bm25_search(
        question=question,
        chunks=chunks,
        bm25=bm25
    )


    hybrid_results = (
        reciprocal_rank_fusion(
            dense_results=(
                dense_results
            ),
            bm25_results=(
                bm25_results
            )
        )
    )


    return hybrid_results[
        :FINAL_TOP_K
    ]


def ask_question(
    question,
    chunking_method="semantic"
):

    question = question.strip()



    if not question:

        return {
            "success": False,
            "answerable": False,
            "question": question,
            "answer":
                "Lütfen bir soru giriniz.",
            "sources": []
        }



    retrieval_results = (
        hybrid_retrieve(
            question=question,
            chunking_method=(
                chunking_method
            )
        )
    )


    answerability_result = (
        check_answerability(
            question=question,
            retrieval_results=(
                retrieval_results
            )
        )
    )


    answerable = (
        answerability_result.get(
            "answerable",
            False
        )
    )


    reason = (
        answerability_result.get(
            "reason",
            ""
        )
    )


    if not answerable:

        return {
            "success": True,
            "answerable": False,
            "question": question,
            "answer":
                "Üzgünüm, şu an buna "
                "cevap veremiyorum.",
            "reason":
                reason,
            "sources": []
        }



    answer = generate_answer(
        question=question,
        retrieval_results=(
            retrieval_results
        )
    )


    sources = []


    for result in retrieval_results:

        payload = result.get(
            "payload",
            {}
        )


        source = {
            "law_name":
                payload.get(
                    "law_name"
                ),

            "article_number":
                payload.get(
                    "article_number"
                ),

            "article_title":
                payload.get(
                    "article_title"
                ),

            "start_page":
                payload.get(
                    "start_page"
                ),

            "end_page":
                payload.get(
                    "end_page"
                ),

            "text":
                payload.get(
                    "text",
                    ""
                ),

            "rrf_score":
                result.get(
                    "rrf_score"
                ),

            "dense_score":
                result.get(
                    "dense_score"
                ),

            "bm25_score":
                result.get(
                    "bm25_score"
                )
        }


        sources.append(
            source
        )




    return {
        "success": True,
        "answerable": True,
        "question": question,
        "answer": answer,
        "reason": reason,
        "chunking_method":
            chunking_method,
        "sources": sources
    }



def print_answer(result):

    print(
        "\n"
        + "=" * 80
    )

    print(
        "RAG SONUCU"
    )

    print(
        "=" * 80
    )


    print(
        "\nSoru:"
    )

    print(
        result.get(
            "question",
            ""
        )
    )


    print(
        "\nAnswerable:"
    )

    print(
        result.get(
            "answerable",
            False
        )
    )


    print(
        "\nCevap:"
    )

    print(
        result.get(
            "answer",
            ""
        )
    )


    reason = result.get(
        "reason"
    )


    if reason:

        print(
            "\nAnswerability Reason:"
        )

        print(
            reason
        )


    sources = result.get(
        "sources",
        []
    )


    if sources:

        print(
            "\nKaynaklar:"
        )


        for index, source in enumerate(
            sources,
            start=1
        ):

            print(
                "\n"
                + "-" * 60
            )

            print(
                f"Kaynak {index}"
            )

            print(
                "Kanun:",
                source.get(
                    "law_name"
                )
            )

            print(
                "Madde:",
                source.get(
                    "article_number"
                )
            )

            print(
                "Başlık:",
                source.get(
                    "article_title"
                )
            )



if __name__ == "__main__":

    question = input(
        "\nSorunuzu yazın: "
    )


    result = ask_question(
        question=question,
        chunking_method="semantic"
    )


    print_answer(
        result
    )