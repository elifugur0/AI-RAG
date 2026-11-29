import json
import re
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from answerability import check_answerability
from turkce import tokenize, sorgu_genislet  # Türkçe küçültme + kök + rakam/eş anlam
from sorgu_donustur import mevzuat_diline_cevir, soruyu_tamamla  # arama için çeviri + sohbet bağlamı
from reranker import yeniden_sirala  # cross-encoder ile adayları yeniden sırala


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


# Adım 5: model artık her veri setinde ayrı seçilebiliyor.
# Modeller ilk kullanıldığında yüklenir (ikisini birden açmaz).
BGE_M3 = "BAAI/bge-m3"   # çok dilli, Türkçe dahil, ~2.3 GB
_MODELLER = {}


def get_model(name):
    if name not in _MODELLER:
        print(f"{name} modeli yükleniyor...")
        m = SentenceTransformer(name)
        m.max_seq_length = 512   # parçalarımız kısa, hız için yeterli
        _MODELLER[name] = m
        print("Model başarıyla yüklendi.")
    return _MODELLER[name]



DENSE_TOP_K = 30
BM25_TOP_K = 30
ADAY_SAYISI = 30  # RRF'den reranker'a giden aday sayısı
FINAL_TOP_K = 8   # reranker sonrası GPT'ye giden parça sayısı

RRF_K = 60


DEFAULT_METHOD = "mevzuat_bge"   # 29.11 testi: 23/24 + tuzak (37 belge). Eski: semantic_ctx_bge (sadece 7528)


DATASETS = {

    # 31 kanun + 6 yönetmelik/sözleşme (src/mevzuat_hazirla.py ile hazırlandı)
    "mevzuat_bge": {
        "collection":
            "education_mevzuat_bge",

        "file":
            "mevzuat_chunks.json",

        "model":
            BGE_M3,

        # aramadan önce soruyu GPT ile mevzuat diline çevir
        "sorgu_donustur":
            True,

        # RRF adaylarını cross-encoder ile yeniden sırala
        "rerank":
            True
    },

    "semantic_ctx_bge": {
        "collection":
            "education_semantic_ctx_bge",

        "file":
            "ogretmenlikKanunu_semantic_ctx_chunks.json",

        "model":
            BGE_M3
    },

    "semantic_ctx": {
        "collection":
            "education_semantic_ctx",

        "file":
            "ogretmenlikKanunu_semantic_ctx_chunks.json"
    },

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


# tokenize artık turkce.py dosyasında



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
    top_k=DENSE_TOP_K,
    model_name=MODEL_NAME
):

    question_vector = get_model(model_name).encode(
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

    # soruya kanun dilindeki karşılıkları da ekle (ör. "tayin" -> "yer değiştirme")
    tokenized_question = tokenize(
        sorgu_genislet(question)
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



_BM25_CACHE = {}

# son aramada kullanılan mevzuat dilindeki sorgu (arayüz/test göstersin diye)
SON_ARAMA_SORGUSU = {"metin": None}


def rrf_coklu(listeler, rrf_k=RRF_K):
    """Birden fazla sonuç listesini Reciprocal Rank Fusion ile birleştirir."""
    toplam = {}
    for liste in listeler:
        for r in liste:
            e = toplam.setdefault(r["id"], {"id": r["id"], "payload": r["payload"], "rrf_score": 0.0,
                                            "dense_rank": None, "dense_score": None,
                                            "bm25_rank": None, "bm25_score": None})
            e["rrf_score"] += 1 / (rrf_k + r["rank"])
    return sorted(toplam.values(), key=lambda x: x["rrf_score"], reverse=True)


def hybrid_retrieve(
    question,
    chunking_method=DEFAULT_METHOD
):

    if chunking_method not in DATASETS:

        raise ValueError(
            "Geçersiz chunking yöntemi: "
            f"{chunking_method}"
        )


    dataset = DATASETS[
        chunking_method
    ]


    if chunking_method not in _BM25_CACHE:
        _chunks = load_chunks(dataset["file"])
        _BM25_CACHE[chunking_method] = (_chunks, create_bm25_index(_chunks))

    chunks, bm25 = _BM25_CACHE[chunking_method]


    def ara(sorgu):
        return (
            dense_search(question=sorgu, collection_name=dataset["collection"],
                         model_name=dataset.get("model", MODEL_NAME)),
            bm25_search(question=sorgu, chunks=chunks, bm25=bm25),
        )

    dense_results, bm25_results = ara(question)

    # Sorgu yeniden yazma: günlük dil -> mevzuat dili. İki sorgunun
    # 4 sonuç listesi RRF ile birleştirilir.
    SON_ARAMA_SORGUSU["metin"] = None
    if dataset.get("sorgu_donustur"):
        cevrilmis = mevzuat_diline_cevir(question)
        if cevrilmis:
            SON_ARAMA_SORGUSU["metin"] = cevrilmis
            dense2, bm25_2 = ara(cevrilmis)
            hybrid_results = rrf_coklu([dense_results, bm25_results, dense2, bm25_2])
            if dataset.get("rerank"):
                secilenler = yeniden_sirala(question, hybrid_results[:ADAY_SAYISI], FINAL_TOP_K)
            else:
                secilenler = hybrid_results[:FINAL_TOP_K]
            return madde_butunle(secilenler, chunks)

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


    if dataset.get("rerank"):
        secilenler = yeniden_sirala(question, hybrid_results[:ADAY_SAYISI], FINAL_TOP_K)
    else:
        secilenler = hybrid_results[:FINAL_TOP_K]
    return madde_butunle(secilenler, chunks)


# Bir maddenin bir parçası bulunduysa aynı maddenin diğer parçalarını da ekle.
# Örn. 7528 Madde 12'nin 2. parçası (4 gün) bulununca 3. parça (6 gün) da gelsin.
# Toplam parça sayısı AZAMI_PARCA ile sınırlı.
AZAMI_PARCA = 12


def madde_butunle(sonuclar, chunks):
    if not chunks or "doc_id" not in chunks[0]:
        return sonuclar          # eski tek-kanunlu veri setleri: dokunma
    gruplar = {}
    for i, c in enumerate(chunks, start=1):
        gruplar.setdefault((c.get("doc_id"), c.get("article_label")), []).append((i, c))
    secili = {r["id"] for r in sonuclar}
    cikti = []
    for r in sonuclar:
        cikti.append(r)
        p = r.get("payload", {})
        for i, c in gruplar.get((p.get("doc_id"), p.get("article_label")), []):
            if len(sonuclar) + (len(cikti) - len([x for x in cikti if x["id"] in secili])) >= AZAMI_PARCA:
                break
            if i not in secili and all(x["id"] != i for x in cikti):
                cikti.append({"id": i, "payload": c, "rrf_score": 0.0, "dense_rank": None,
                              "dense_score": None, "bm25_rank": None, "bm25_score": None,
                              "kardes_parca": True})
    return cikti


def ask_question(
    question,
    chunking_method=DEFAULT_METHOD,
    gecmis=None
):

    question = question.strip()

    # Sohbet bağlamı: "peki mazeret varsa?" gibi eksik soruyu önceki
    # soru-cevaplara bakarak tek başına anlaşılır hale getir. Sonraki tüm
    # adımlar (arama, cevaplanabilirlik, cevap) bu tam soruyla çalışır.
    tam_soru = None
    if question and gecmis:
        tam_soru = soruyu_tamamla(question, gecmis)
        if tam_soru and tam_soru.strip() != question:
            question = tam_soru.strip()
        else:
            tam_soru = None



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
            "arama_sorgusu": SON_ARAMA_SORGUSU["metin"],
            "tam_soru": tam_soru,
            "answerable": False,
            "question": question,
            "answer":
                "Üzgünüm, şu an buna "
                "cevap veremiyorum.",
            "reason":
                reason,
            "sources": [],
            # teşhis için: reddedilse de hangi maddeler gelmişti
            "retrieved_labels": [
                (str(r.get("payload", {}).get("law_number") or r.get("payload", {}).get("doc_id") or "") + " "
                 + (r.get("payload", {}).get("article_label")
                    or f"Madde {r.get('payload', {}).get('article_number')}")).strip()
                for r in retrieval_results
            ]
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

            "law_number":
                payload.get("law_number"),

            "doc_id":
                payload.get("doc_id"),

            "doc_type":
                payload.get("doc_type"),

            "rg_tarih":
                payload.get("rg_tarih"),

            "rg_sayi":
                payload.get("rg_sayi"),

            "article_label":
                payload.get("article_label")
                or f"Madde {payload.get('article_number')}",

            "article_number":
                payload.get(
                    "article_number"
                ),

            "article_title":
                payload.get(
                    "article_title"
                ),

            "part":
                payload.get("part"),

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
        "arama_sorgusu": SON_ARAMA_SORGUSU["metin"],
            "tam_soru": tam_soru,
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
        chunking_method=DEFAULT_METHOD
    )


    print_answer(
        result
    )