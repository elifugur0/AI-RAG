import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# =========================================================
# AYARLAR
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TOP_K = 5


DATASETS = {
    "Semantic": "ogretmenlikKanunu_semantic_chunks.json",
    "Chonkie": "ogretmenlikKanunu_chonkie_token_256_chunks.json",
    "LangChain": "ogretmenlikKanunu_langchain_chunks.json"
}


# =========================================================
# TEST SORULARI
# Dense Retrieval ile AYNI soruları kullanıyoruz.
# =========================================================

TEST_QUESTIONS = [
    "Disiplin cezasına nasıl itiraz edilir?",

    "Öğretmen adayına savunma yapması için en az kaç gün verilir?",

    "Öğretmen adayları hakkında disiplin soruşturması açmaya kim yetkilidir?",

    "Akademiden çıkarma cezası alan öğretmen adayı sözleşmeli öğretmen olabilir mi?",

    "Disiplin soruşturması en geç kaç gün içinde sonuçlandırılmalıdır?"
]


# =========================================================
# TOKENIZATION
# =========================================================

def tokenize(text):

    # Büyük/küçük harf farkını ortadan kaldırıyoruz.
    text = text.lower()

    # Türkçe karakterleri koruyarak kelimeleri ayırıyoruz.
    tokens = re.findall(
        r"[a-zçğıöşü0-9]+",
        text
    )

    return tokens


# =========================================================
# JSON CHUNK DOSYASINI OKU
# =========================================================

def load_chunks(file_name):

    file_path = (
        PROJECT_ROOT
        / "data"
        / "chunks"
        / file_name
    )

    print("\nChunk dosyası okunuyor:")
    print(file_path)

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    print(
        f"Toplam chunk sayısı: {len(chunks)}"
    )

    return chunks


# =========================================================
# BM25 INDEX OLUŞTUR
# =========================================================

def create_bm25_index(chunks):

    tokenized_corpus = []

    for chunk in chunks:

        text = chunk.get(
            "text",
            ""
        )

        tokens = tokenize(text)

        tokenized_corpus.append(tokens)

    bm25 = BM25Okapi(
        tokenized_corpus
    )

    return bm25


# =========================================================
# BM25 SEARCH
# =========================================================

def bm25_search(
    question,
    chunks,
    bm25
):

    tokenized_question = tokenize(
        question
    )

    scores = bm25.get_scores(
        tokenized_question
    )

    # En yüksek skora sahip chunk indexlerini buluyoruz.
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )[:TOP_K]

    results = []

    for index in ranked_indices:

        results.append(
            {
                "score": scores[index],
                "chunk": chunks[index]
            }
        )

    return results


# =========================================================
# SONUÇLARI YAZDIR
# =========================================================

def print_results(
    method_name,
    results
):

    print("\n" + "=" * 80)

    print(
        f"{method_name.upper()} - BM25 SONUÇLARI"
    )

    print("=" * 80)

    for rank, result in enumerate(
        results,
        start=1
    ):

        chunk = result["chunk"]

        print("\n" + "-" * 80)

        print(
            f"SONUÇ {rank}"
        )

        print(
            f"BM25 Score: {result['score']:.4f}"
        )

        print(
            "Kanun:",
            chunk.get(
                "law_name",
                "Bilinmiyor"
            )
        )

        print(
            "Madde:",
            chunk.get(
                "article_number",
                "Bilinmiyor"
            )
        )

        print(
            "Madde Başlığı:",
            chunk.get(
                "article_title",
                "Bilinmiyor"
            )
        )

        print(
            "Chunking:",
            chunk.get(
                "chunking_method",
                "Bilinmiyor"
            )
        )

        print("\nMetin:")

        print(
            chunk.get(
                "text",
                "Metin bulunamadı."
            )
        )


# =========================================================
# BİR DATASET ÜZERİNDE TEST
# =========================================================

def test_dataset(
    method_name,
    file_name,
    question
):

    chunks = load_chunks(
        file_name
    )

    bm25 = create_bm25_index(
        chunks
    )

    results = bm25_search(
        question=question,
        chunks=chunks,
        bm25=bm25
    )

    print_results(
        method_name=method_name,
        results=results
    )


# =========================================================
# TÜM TESTLER
# =========================================================

def run_bm25_tests():

    print("\n" + "#" * 80)
    print("BM25 RETRIEVAL TESTİ")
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

        print("\n\n" + "*" * 80)

        print(
            f"SORU {question_number}/{len(TEST_QUESTIONS)}"
        )

        print("*" * 80)

        print("\nSoru:")
        print(question)

        for method_name, file_name in DATASETS.items():

            test_dataset(
                method_name=method_name,
                file_name=file_name,
                question=question
            )


# =========================================================
# PROGRAM
# =========================================================

if __name__ == "__main__":

    run_bm25_tests()