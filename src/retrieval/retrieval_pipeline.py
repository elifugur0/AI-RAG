import json
import re
import sys
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

from answerability import check_answerability
from turkce import tokenize  # Türkçe + İngilizce kelime ayırma
from sorgu_donustur import arama_sorgusu_yaz, soruyu_tamamla  # arama için İngilizce teknik sorgu + sohbet bağlamı
from reranker import yeniden_sirala  # cross-encoder ile adayları yeniden sırala
import soru_onbellek  # anlamca aynı eski soruya kayıtlı cevabı döndür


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
    # Varsayılan: Docker'da çalışan Qdrant sunucusu (docker compose up -d).
    # Docker'sız yerel mod için terminalde: export QDRANT_MODE=yerel
    #   (veriler proje/qdrant_data klasörüne yazılır)
    if _os.environ.get("QDRANT_MODE", "docker") != "yerel":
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


DEFAULT_METHOD = "ai_kaynaklar_ft_v2"   # 3 Ara 2026: çevirisiz testte en iyi (Hit@8 %97, MRR 0.631)


DATASETS = {

    # Yapay zeka kaynakları: d2l ve Jurafsky bölümleri, CS229 notları, 17 makale
    # Parçalar: python src/kaynak_hazirla.py  ->  data/chunks/kaynak_chunks.json
    # Yükleme:  python src/vector_db/qdrant_uploader.py  (Qdrant: ai_kaynaklar_bge)
    "ai_kaynaklar": {
        "collection":
            "ai_kaynaklar_bge",

        "file":
            "kaynak_chunks.json",

        "model":
            BGE_M3,

        # aramadan önce soruyu GPT ile İngilizce teknik arama metnine çevir
        # (kaynaklar İngilizce, soru Türkçe de gelebilir)
        "sorgu_donustur":
            True,

        # RRF adaylarını cross-encoder ile yeniden sırala
        "rerank":
            True
    },

    # Aynısı, ama arama modeli kendi kaynaklarımızla fine-tune edilmiş bge-m3
    # (models/bge-m3-ai, src/finetune/mac_egitim.py). Qdrant: ai_kaynaklar_bge_ft
    "ai_kaynaklar_ft": {
        "collection": "ai_kaynaklar_bge_ft",
        "file": "kaynak_chunks.json",
        "model": str(PROJECT_ROOT / "models" / "bge-m3-ai"),
        "sorgu_donustur": True,
        "rerank": True
    },

    # Tam fine-tuning: Colab T4, 24/24 katman (kelime tablosu donuk). Qdrant: ai_kaynaklar_bge_ft_tam
    "ai_kaynaklar_ft_tam": {
        "collection": "ai_kaynaklar_bge_ft_tam",
        "file": "kaynak_chunks.json",
        "model": str(PROJECT_ROOT / "models" / "bge-m3-ai-tam"),
        "sorgu_donustur": True,
        "rerank": True
    },

    # v2: zor negatiflerle, 2 tur (src/finetune/colab_egitim_v2.py). Qdrant: ai_kaynaklar_bge_ft_v2
    # GPT çevirisi KAPALI: fine-tune model Türkçe soruyu doğrudan İngilizce kaynakla eşleştiriyor.
    # Çevirisiz v2 (Hit@8 %97, MRR 0.631) ~ çevirili orijinal model (Hit@8 %93-97, MRR 0.606-0.638).
    "ai_kaynaklar_ft_v2": {
        "collection": "ai_kaynaklar_bge_ft_v2",
        "file": "kaynak_chunks.json",
        "model": str(PROJECT_ROOT / "models" / "bge-m3-ai-v2"),
        "sorgu_donustur": False,
        "rerank": True
    },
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



_BM25_CACHE = {}

# son aramada kullanılan İngilizce teknik arama metni (arayüz/test göstersin diye)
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
    chunking_method=DEFAULT_METHOD,
    cevir=None   # None: veri setinin ayarı; True: çeviriyi bu arama için aç (yedek deneme)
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

    # Sorgu yeniden yazma: Türkçe / günlük dil -> İngilizce teknik terimler.
    # İki sorgunun 4 sonuç listesi RRF ile birleştirilir.
    SON_ARAMA_SORGUSU["metin"] = None
    if (dataset.get("sorgu_donustur") if cevir is None else cevir):
        cevrilmis = arama_sorgusu_yaz(question)
        if cevrilmis:
            SON_ARAMA_SORGUSU["metin"] = cevrilmis
            dense2, bm25_2 = ara(cevrilmis)
            hybrid_results = rrf_coklu([dense_results, bm25_results, dense2, bm25_2])
            if dataset.get("rerank"):
                secilenler = yeniden_sirala(question, hybrid_results[:ADAY_SAYISI], FINAL_TOP_K)
            else:
                secilenler = hybrid_results[:FINAL_TOP_K]
            return komsu_parcalari_ekle(secilenler, chunks)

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
    return komsu_parcalari_ekle(secilenler, chunks)


# Bir bölüm birden fazla parçaya bölündüyse, bulunan parçanın hemen önceki ve
# sonraki parçasını da ekle. Örn. bir paragraf "Attention is computed as ..."
# diye bitip devamı sonraki parçadaysa cevap yarım kalmasın.
# Bölümler 30 parçaya kadar uzayabildiği için tüm bölümü değil, sadece komşuları
# ekliyoruz. Toplam parça sayısı AZAMI_PARCA ile sınırlı; en iyi sıradaki
# parçaların komşuları önce eklenir.
AZAMI_PARCA = 12


def komsu_parcalari_ekle(sonuclar, chunks):
    if not chunks or "section_id" not in chunks[0]:
        return sonuclar
    konum = {}
    for i, c in enumerate(chunks, start=1):
        konum[(c.get("section_id"), c.get("part"))] = (i, c)
    secili = {r["id"] for r in sonuclar}
    eklenecek = []
    for r in sonuclar:
        p = r.get("payload", {})
        bolum, parca = p.get("section_id"), p.get("part")
        if not bolum or not parca:
            continue
        for komsu in (parca - 1, parca + 1):
            if len(sonuclar) + len(eklenecek) >= AZAMI_PARCA:
                break
            bulunan = konum.get((bolum, komsu))
            if bulunan and bulunan[0] not in secili:
                secili.add(bulunan[0])
                eklenecek.append((r["id"], {"id": bulunan[0], "payload": bulunan[1], "rrf_score": 0.0,
                                            "dense_rank": None, "dense_score": None, "bm25_rank": None,
                                            "bm25_score": None, "kardes_parca": True}))
    # komşu parçayı, bulunan parçanın hemen yanına koy (okuma sırası korunsun)
    cikti = []
    for r in sonuclar:
        cikti.append(r)
        cikti.extend(k for sahip, k in eklenecek if sahip == r["id"])
    return cikti


def sayfa_etiketi(p):
    bas, son = p.get("page_start"), p.get("page_end")
    if not bas:
        return ""
    return f"s. {bas}" if not son or son == bas else f"s. {bas}-{son}"


def kaynak_etiketi(p):
    """Örn. "BERT | 3 BERT > 3.1 Pre-training BERT | s. 4-5" """
    parcalar = [p.get("source_name") or p.get("doc_id") or "Kaynak",
                p.get("section") or "", sayfa_etiketi(p)]
    return " | ".join(x for x in parcalar if x)


def ask_question(
    question,
    chunking_method=DEFAULT_METHOD,
    gecmis=None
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

    # Soru önbelleği. Anahtar, tek başına anlaşılır tam sorudur: arama, kontrol
    # ve cevap adımları yalnızca bu soruyla çalıştığı için aynı tam soru her zaman
    # aynı cevaba gider. Hız için önce soru olduğu gibi aranır (GPT çağrısı yok);
    # bulunamazsa sohbet bağlamıyla tamamlanıp bir kez daha aranır.
    onbellek_kullan = soru_onbellek.acik_mi() and chunking_method in DATASETS
    if onbellek_kullan:
        _ds = DATASETS[chunking_method]
        _surum = soru_onbellek.surum_etiketi(
            chunking_method, PROJECT_ROOT / "data" / "chunks" / _ds["file"]) + ":uslup2"
        # ":uslupN": cevap üslubu (prompt) değişince numarayı artır; eski cevaplar kullanılmaz
        _model = get_model(_ds.get("model", MODEL_NAME))
        _vektor = _model.encode(question, normalize_embeddings=True)
        _kayitli = soru_onbellek.ara(question, _vektor, _surum)
        if _kayitli:
            _kayitli["tam_soru"] = None
            return _kayitli

    # Sohbet bağlamı: "peki mazeret varsa?" gibi eksik soruyu önceki
    # soru-cevaplara bakarak tek başına anlaşılır hale getir. Sonraki tüm
    # adımlar (arama, cevaplanabilirlik, cevap) bu tam soruyla çalışır.
    tam_soru = None
    if gecmis:
        tam_soru = soruyu_tamamla(question, gecmis)
        if tam_soru and tam_soru.strip() != question:
            question = tam_soru.strip()
            if onbellek_kullan:
                _vektor = _model.encode(question, normalize_embeddings=True)
                _kayitli = soru_onbellek.ara(question, _vektor, _surum)
                if _kayitli:
                    _kayitli["tam_soru"] = tam_soru   # arayüz bu isteğin tam sorusunu görsün
                    return _kayitli
        else:
            tam_soru = None

    sonuc = _cevapla(question, chunking_method, tam_soru)
    if onbellek_kullan:
        soru_onbellek.kaydet(question, _vektor, sonuc, _surum)
    return sonuc


def on_yukle(chunking_method=DEFAULT_METHOD):
    """Sunucu açılırken embedding modelini yükle; ilk soru beklemesin."""
    get_model(DATASETS[chunking_method].get("model", MODEL_NAME))


def _cevapla(question, chunking_method, tam_soru):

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


    # Yedek deneme: çevirisiz arama yeterli kaynak bulamadıysa (ör. "anlatır mısın" ->
    # bulundu, "açıklar mısın" -> bulunamadı gibi ifade farkları), soruyu GPT ile
    # İngilizce teknik sorguya çevirip BİR KEZ daha ara. Çeviri sadece bu durumda
    # çalıştığı için maliyeti düşük; normal sorular çevirisiz cevaplanır.
    if (not answerable
            and not DATASETS[chunking_method].get("sorgu_donustur")
            and _os.environ.get("API_KAPALI", "0") != "1"):
        yeni_sonuclar = hybrid_retrieve(question=question, chunking_method=chunking_method, cevir=True)
        if SON_ARAMA_SORGUSU["metin"]:
            yeni_kontrol = check_answerability(question=question, retrieval_results=yeni_sonuclar)
            if yeni_kontrol.get("answerable", False):
                retrieval_results = yeni_sonuclar
                answerable = True
                reason = yeni_kontrol.get("reason", "")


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
            # teşhis için: reddedilse de hangi kaynaklar gelmişti
            "retrieved_labels": [
                kaynak_etiketi(r.get("payload", {}))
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
            "doc_id": payload.get("doc_id"),
            "source_name": payload.get("source_name"),
            "source_type": payload.get("source_type"),
            "file": payload.get("file"),
            "author": payload.get("author"),
            "year": payload.get("year"),
            "section": payload.get("section"),
            "section_id": payload.get("section_id"),
            "page_start": payload.get("page_start"),
            "page_end": payload.get("page_end"),
            "part": payload.get("part"),
            "part_count": payload.get("part_count"),
            "text": payload.get("raw_text") or payload.get("text", ""),
            "rrf_score": result.get("rrf_score"),
            "dense_score": result.get("dense_score"),
            "bm25_score": result.get("bm25_score"),
            "rerank_score": result.get("rerank_score"),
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

            print(kaynak_etiketi(source))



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