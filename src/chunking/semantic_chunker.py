import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


INPUT_PATH = (
    "data/chunks/"
    "ogretmenlikKanunu_chunks.json"
)

OUTPUT_PATH = (
    "data/chunks/"
    "ogretmenlikKanunu_semantic_chunks.json"
)

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-mpnet-base-v2"
)

BOUNDARY_PERCENTILE = 10

MIN_SENTENCES_PER_CHUNK = 2



def load_legal_chunks(json_path):

    json_path = Path(json_path)

    with open(
        json_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)



def save_json(data, json_path):

    json_path = Path(json_path)

    json_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=4
        )


def split_into_sentences(text):

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]



def starts_with_paragraph_number(sentence):

    """
    Örnek:

    (1) Disiplin Kurulu...
    (2) Disiplin soruşturması...
    (8) Savunmanın alınması...

    Bunları hukuki fıkra başlangıcı
    olarak algılar.
    """

    pattern = r"^\(\d+\)\s*"

    return bool(
        re.match(
            pattern,
            sentence
        )
    )


def starts_with_subparagraph_letter(sentence):

    """
    Örnek:

    a) ...
    b) ...
    c) ...
    ç) ...
    d) ...

    Bunlar bir fıkranın altındaki
    bentlerdir.
    """

    pattern = (
        r"^[a-zçğıöşü]\)\s*"
    )

    return bool(
        re.match(
            pattern,
            sentence,
            flags=re.IGNORECASE
        )
    )



def calculate_similarities(embeddings):

    similarities = []

    for index in range(
        len(embeddings) - 1
    ):

        similarity = cosine_similarity(
            [embeddings[index]],
            [embeddings[index + 1]]
        )[0][0]

        similarities.append(
            float(similarity)
        )

    return similarities




def collect_all_similarities(
    legal_chunks,
    model
):

    all_similarities = []

    print(
        "\nSimilarity dağılımı hesaplanıyor..."
    )

    for chunk in legal_chunks:

        sentences = split_into_sentences(
            chunk["text"]
        )

        if len(sentences) < 2:
            continue

        embeddings = model.encode(
            sentences,
            convert_to_numpy=True,
            show_progress_bar=False
        )

        similarities = calculate_similarities(
            embeddings
        )

        all_similarities.extend(
            similarities
        )

    return all_similarities



def create_semantic_chunks_for_article(
    legal_chunk,
    model,
    threshold
):

    sentences = split_into_sentences(
        legal_chunk["text"]
    )



    if len(sentences) < 2:

        return [
            {
                "sentences": sentences,
                "split_reasons": []
            }
        ]




    embeddings = model.encode(
        sentences,
        convert_to_numpy=True,
        show_progress_bar=False
    )


    similarities = calculate_similarities(
        embeddings
    )



    semantic_parts = []

    current_sentences = []

    current_split_reasons = []


    for index, sentence in enumerate(
        sentences
    ):

        current_sentences.append(
            sentence
        )




        if index >= len(similarities):
            continue


        similarity = similarities[index]

        next_sentence = sentences[
            index + 1
        ]

        next_is_new_paragraph = (
            starts_with_paragraph_number(
                next_sentence
            )
        )


    

        next_is_subparagraph = (
            starts_with_subparagraph_letter(
                next_sentence
            )
        )


        low_similarity = (
            similarity <= threshold
        )


        enough_sentences = (
            len(current_sentences)
            >= MIN_SENTENCES_PER_CHUNK
        )


        should_split = False

        split_reason = None


        if (
            next_is_new_paragraph
            and enough_sentences
        ):

            should_split = True

            split_reason = (
                "legal_paragraph_boundary"
            )


        elif (
            low_similarity
            and not next_is_subparagraph
            and enough_sentences
        ):

            should_split = True

            split_reason = (
                "semantic_similarity"
            )



        if should_split:

            current_split_reasons.append(
                {
                    "after_sentence":
                        index + 1,

                    "similarity":
                        float(similarity),

                    "reason":
                        split_reason
                }
            )


            semantic_parts.append(
                {
                    "sentences":
                        current_sentences.copy(),

                    "split_reasons":
                        current_split_reasons.copy()
                }
            )


            current_sentences = []

            current_split_reasons = []



    if current_sentences:

       
        if (
            len(current_sentences)
            < MIN_SENTENCES_PER_CHUNK
            and len(semantic_parts) > 0
        ):

            semantic_parts[-1][
                "sentences"
            ].extend(
                current_sentences
            )

        else:

            semantic_parts.append(
                {
                    "sentences":
                        current_sentences.copy(),

                    "split_reasons":
                        current_split_reasons.copy()
                }
            )


    return semantic_parts



if __name__ == "__main__":

    print(
        "Semantic embedding modeli yükleniyor..."
    )

    model = SentenceTransformer(
        MODEL_NAME
    )

    print(
        "Model başarıyla yüklendi."
    )




    legal_chunks = load_legal_chunks(
        INPUT_PATH
    )

    print(
        f"\nToplam legal chunk: "
        f"{len(legal_chunks)}"
    )



    all_similarities = (
        collect_all_similarities(
            legal_chunks,
            model
        )
    )


    similarity_array = np.array(
        all_similarities
    )


    threshold = np.percentile(
        similarity_array,
        BOUNDARY_PERCENTILE
    )


    print("\n" + "=" * 60)
    print("SEMANTIC V2 AYARLARI")
    print("=" * 60)

    print(
        "\nSimilarity sayısı:",
        len(all_similarities)
    )

    print(
        f"{BOUNDARY_PERCENTILE}. percentile:",
        f"{threshold:.4f}"
    )

    print(
        "Minimum cümle:",
        MIN_SENTENCES_PER_CHUNK
    )



    semantic_chunks = []

    chunk_id = 1


    print("\n" + "=" * 60)
    print("SEMANTIC V2 CHUNKING BAŞLIYOR")
    print("=" * 60)


    for legal_chunk in legal_chunks:

        parts = (
            create_semantic_chunks_for_article(
                legal_chunk,
                model,
                threshold
            )
        )


        print(
            f"{legal_chunk['article_type']} "
            f"{legal_chunk['article_number']} "
            f"→ {len(parts)} semantic chunk"
        )


        for part_index, part in enumerate(
            parts,
            start=1
        ):

            chunk_text = " ".join(
                part["sentences"]
            )


            semantic_chunk = {

                "chunk_id":
                    chunk_id,

                "chunking_method":
                    "semantic_v2",

                "semantic_part":
                    part_index,

                "law_name":
                    legal_chunk["law_name"],

                "section":
                    legal_chunk["section"],

                "section_title":
                    legal_chunk["section_title"],

                "article_type":
                    legal_chunk["article_type"],

                "article_number":
                    legal_chunk["article_number"],

                "article_title":
                    legal_chunk["article_title"],

                "start_page":
                    legal_chunk["start_page"],

                "end_page":
                    legal_chunk["end_page"],

                "sentence_count":
                    len(part["sentences"]),

                "word_count":
                    len(
                        chunk_text.split()
                    ),

                "character_count":
                    len(chunk_text),

                "threshold":
                    float(threshold),

                "text":
                    chunk_text
            }


            semantic_chunks.append(
                semantic_chunk
            )

            chunk_id += 1



    save_json(
        semantic_chunks,
        OUTPUT_PATH
    )


    print("\n" + "=" * 60)
    print("SEMANTIC V2 TAMAMLANDI")
    print("=" * 60)

    print(
        "\nLegal chunk:",
        len(legal_chunks)
    )

    print(
        "Semantic chunk:",
        len(semantic_chunks)
    )

    print(
        "Threshold:",
        f"{threshold:.4f}"
    )

    print(
        "\nKaydedilen dosya:"
    )

    print(
        OUTPUT_PATH
    )



    article_13_chunks = [
        chunk
        for chunk in semantic_chunks
        if (
            chunk["article_type"]
            == "madde"
            and
            chunk["article_number"]
            == 13
        )
    ]


    print("\n" + "=" * 60)
    print("MADDE 13 - SEMANTIC V2")
    print("=" * 60)


    for chunk in article_13_chunks:

        print(
            f"\nPart "
            f"{chunk['semantic_part']}"
        )

        print(
            "Cümle:",
            chunk["sentence_count"]
        )

        print(
            "Kelime:",
            chunk["word_count"]
        )

        print(
            "İlk 150 karakter:"
        )

        print(
            chunk["text"][:150]
        )

        print(
            "-" * 60
        )