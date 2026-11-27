import json
import sys
from pathlib import Path


# --------------------------------------------------
# PROJE YOLLARI
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RETRIEVAL_PATH = (
    PROJECT_ROOT
    / "src"
    / "retrieval"
)

if str(RETRIEVAL_PATH) not in sys.path:
    sys.path.append(
        str(RETRIEVAL_PATH)
    )


# --------------------------------------------------
# RAG PIPELINE IMPORTLARI
# --------------------------------------------------

from retrieval_pipeline import hybrid_retrieve
from answerability import check_answerability


# --------------------------------------------------
# TEST AYARLARI
# --------------------------------------------------

TEST_FILE = (
    PROJECT_ROOT
    / "tests"
    / "rag_test_questions.json"
)

CHUNKING_METHODS = [
    "semantic",
    "chonkie",
    "langchain"
]


# --------------------------------------------------
# TEST SORULARINI OKUMA
# --------------------------------------------------

def load_test_questions():

    with open(
        TEST_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        questions = json.load(file)

    return questions


# --------------------------------------------------
# TEK BİR SORUYU TEST ETME
# --------------------------------------------------

def evaluate_single_question(
    test_case,
    chunking_method
):

    question = test_case[
        "question"
    ]

    expected_answerable = test_case[
        "expected_answerable"
    ]


    print(
        "\n"
        + "=" * 80
    )

    print(
        f"TEST {test_case['id']} "
        f"- {chunking_method.upper()}"
    )

    print(
        "=" * 80
    )


    print(
        "\nSoru:"
    )

    print(
        question
    )


    print(
        "\nBeklenen Answerable:",
        expected_answerable
    )


    # ----------------------------------------------
    # RETRIEVAL
    # ----------------------------------------------

    retrieval_results = hybrid_retrieve(
        question=question,
        chunking_method=chunking_method
    )


    # ----------------------------------------------
    # ANSWERABILITY
    # ----------------------------------------------

    answerability_result = (
        check_answerability(
            question=question,
            retrieval_results=(
                retrieval_results
            )
        )
    )


    actual_answerable = (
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


    # ----------------------------------------------
    # DOĞRU / YANLIŞ KONTROLÜ
    # ----------------------------------------------

    is_correct = (
        actual_answerable
        == expected_answerable
    )


    print(
        "\nGerçek Answerable:",
        actual_answerable
    )


    print(
        "\nReason:"
    )

    print(
        reason
    )


    print(
        "\nSonuç:",
        "DOĞRU"
        if is_correct
        else "YANLIŞ"
    )


    # ----------------------------------------------
    # TOP-1 RETRIEVAL SONUCU
    # ----------------------------------------------

    top_result = (
        retrieval_results[0]
        if retrieval_results
        else {}
    )


    result = {
        "id":
            test_case["id"],

        "question":
            question,

        "category":
            test_case.get(
                "category"
            ),

        "chunking_method":
            chunking_method,

        "expected_answerable":
            expected_answerable,

        "actual_answerable":
            actual_answerable,

        "correct":
            is_correct,

        "reason":
            reason,

        "top_rrf_score":
            top_result.get(
                "rrf_score"
            ),

        "top_dense_score":
            top_result.get(
                "dense_score"
            ),

        "top_bm25_score":
            top_result.get(
                "bm25_score"
            ),

        "top_article_number":
            top_result.get(
                "payload",
                {}
            ).get(
                "article_number"
            ),

        "top_article_title":
            top_result.get(
                "payload",
                {}
            ).get(
                "article_title"
            )
    }


    return result


# --------------------------------------------------
# TEK CHUNKING YÖNTEMİNİ TEST ETME
# --------------------------------------------------

def evaluate_chunking_method(
    test_questions,
    chunking_method
):

    print(
        "\n\n"
        + "#" * 80
    )

    print(
        f"CHUNKING YÖNTEMİ: "
        f"{chunking_method.upper()}"
    )

    print(
        "#" * 80
    )


    results = []


    for test_case in test_questions:

        result = (
            evaluate_single_question(
                test_case=test_case,
                chunking_method=(
                    chunking_method
                )
            )
        )

        results.append(
            result
        )


    # ----------------------------------------------
    # YÖNTEM SONUÇLARI
    # ----------------------------------------------

    total = len(
        results
    )


    correct = sum(
        1
        for result in results
        if result["correct"]
    )


    incorrect = (
        total
        - correct
    )


    accuracy = (
        correct / total
        if total > 0
        else 0
    )


    positive_results = [
        result
        for result in results
        if result["category"]
        == "positive"
    ]


    negative_results = [
        result
        for result in results
        if result["category"]
        == "negative"
    ]


    positive_correct = sum(
        1
        for result in positive_results
        if result["correct"]
    )


    negative_correct = sum(
        1
        for result in negative_results
        if result["correct"]
    )


    summary = {
        "chunking_method":
            chunking_method,

        "total_questions":
            total,

        "correct":
            correct,

        "incorrect":
            incorrect,

        "accuracy":
            accuracy,

        "positive_correct":
            positive_correct,

        "positive_total":
            len(
                positive_results
            ),

        "negative_correct":
            negative_correct,

        "negative_total":
            len(
                negative_results
            ),

        "results":
            results
    }


    print(
        "\n"
        + "-" * 80
    )

    print(
        f"{chunking_method.upper()} "
        f"ÖZETİ"
    )

    print(
        "-" * 80
    )


    print(
        f"\nToplam soru: {total}"
    )

    print(
        f"Doğru: {correct}"
    )

    print(
        f"Yanlış: {incorrect}"
    )

    print(
        f"Accuracy: "
        f"{accuracy:.2%}"
    )

    print(
        "\nPozitif sorular: "
        f"{positive_correct}"
        f"/{len(positive_results)} doğru"
    )

    print(
        "Negatif sorular: "
        f"{negative_correct}"
        f"/{len(negative_results)} doğru"
    )


    return summary


# --------------------------------------------------
# TÜM YÖNTEMLERİ TEST ETME
# --------------------------------------------------

def run_evaluation():

    test_questions = (
        load_test_questions()
    )


    print(
        "\n"
        + "=" * 80
    )

    print(
        "EDUCATION RAG - "
        "CHUNKING COMPARISON"
    )

    print(
        "=" * 80
    )


    print(
        "\nToplam test sorusu:",
        len(test_questions)
    )


    print(
        "Test edilecek yöntemler:",
        ", ".join(
            CHUNKING_METHODS
        )
    )


    all_results = []


    # Semantic, Chonkie ve LangChain
    # aynı sorularla sırayla test edilir.
    for chunking_method in CHUNKING_METHODS:

        method_result = (
            evaluate_chunking_method(
                test_questions=(
                    test_questions
                ),
                chunking_method=(
                    chunking_method
                )
            )
        )

        all_results.append(
            method_result
        )


    # --------------------------------------------------
    # KARŞILAŞTIRMA TABLOSU
    # --------------------------------------------------

    print(
        "\n\n"
        + "=" * 80
    )

    print(
        "CHUNKING KARŞILAŞTIRMA SONUCU"
    )

    print(
        "=" * 80
    )


    print(
        "\n"
        f"{'Yöntem':<15}"
        f"{'Doğru':<12}"
        f"{'Pozitif':<15}"
        f"{'Negatif':<15}"
        f"{'Accuracy':<12}"
    )


    print(
        "-" * 69
    )


    for result in all_results:

        method_name = (
            result[
                "chunking_method"
            ].capitalize()
        )

        correct_text = (
            f"{result['correct']}"
            f"/{result['total_questions']}"
        )

        positive_text = (
            f"{result['positive_correct']}"
            f"/{result['positive_total']}"
        )

        negative_text = (
            f"{result['negative_correct']}"
            f"/{result['negative_total']}"
        )

        accuracy_text = (
            f"{result['accuracy']:.2%}"
        )


        print(
            f"{method_name:<15}"
            f"{correct_text:<12}"
            f"{positive_text:<15}"
            f"{negative_text:<15}"
            f"{accuracy_text:<12}"
        )


    # --------------------------------------------------
    # YANLIŞ SINIFLANDIRILAN SORULAR
    # --------------------------------------------------

    print(
        "\n"
        + "=" * 80
    )

    print(
        "YANLIŞ SINIFLANDIRILAN SORULAR"
    )

    print(
        "=" * 80
    )


    any_error = False


    for method_result in all_results:

        errors = [
            result
            for result
            in method_result["results"]
            if not result["correct"]
        ]


        if errors:

            any_error = True

            print(
                "\n"
                + method_result[
                    "chunking_method"
                ].upper()
            )


            for error in errors:

                print(
                    f"\nTest {error['id']}: "
                    f"{error['question']}"
                )

                print(
                    "Beklenen:",
                    error[
                        "expected_answerable"
                    ]
                )

                print(
                    "Gerçek:",
                    error[
                        "actual_answerable"
                    ]
                )

                print(
                    "Top Dense Score:",
                    error[
                        "top_dense_score"
                    ]
                )

                print(
                    "Top RRF Score:",
                    error[
                        "top_rrf_score"
                    ]
                )

                print(
                    "Top Madde:",
                    error[
                        "top_article_number"
                    ]
                )


    if not any_error:

        print(
            "\nHiçbir yöntemde yanlış "
            "sınıflandırma bulunmadı."
        )


    # --------------------------------------------------
    # JSON SONUÇ DOSYASI
    # --------------------------------------------------

    output_data = {
        "test_question_count":
            len(test_questions),

        "chunking_methods":
            CHUNKING_METHODS,

        "comparison":
            all_results
    }


    output_file = (
        PROJECT_ROOT
        / "tests"
        / "chunking_comparison_results.json"
    )


    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output_data,
            file,
            ensure_ascii=False,
            indent=4
        )


    print(
        "\n"
        + "=" * 80
    )

    print(
        "SONUÇ DOSYASI"
    )

    print(
        "=" * 80
    )


    print(
        "\nSonuçlar kaydedildi:"
    )

    print(
        output_file
    )


# --------------------------------------------------
# PROGRAM
# --------------------------------------------------

if __name__ == "__main__":

    run_evaluation()