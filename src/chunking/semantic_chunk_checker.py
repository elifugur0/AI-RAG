import json
from pathlib import Path


INPUT_PATH = (
    "data/chunks/"
    "ogretmenlikKanunu_semantic_chunks.json"
)


def load_semantic_chunks(json_path):

    json_path = Path(json_path)

    with open(
        json_path,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    return chunks



if __name__ == "__main__":

    semantic_chunks = load_semantic_chunks(
        INPUT_PATH
    )

    print(
        "Toplam semantic chunk:",
        len(semantic_chunks)
    )


    article_13_chunks = [
        chunk
        for chunk in semantic_chunks
        if (
            chunk["article_type"] == "madde"
            and chunk["article_number"] == 13
        )
    ]


    print("\n" + "=" * 70)
    print("MADDE 13 - SEMANTIC CHUNK KONTROLÜ")
    print("=" * 70)

    print(
        "\nMadde 13 semantic chunk sayısı:",
        len(article_13_chunks)
    )


    for chunk in article_13_chunks:

        print("\n" + "=" * 70)

        print(
            "CHUNK ID:",
            chunk["chunk_id"]
        )

        print(
            "SEMANTIC PART:",
            chunk["semantic_part"]
        )

        print(
            "MADDE:",
            chunk["article_number"]
        )

        print(
            "MADDE BAŞLIĞI:",
            chunk["article_title"]
        )

        print(
            "CÜMLE SAYISI:",
            chunk["sentence_count"]
        )

        print(
            "KELİME SAYISI:",
            chunk["word_count"]
        )

        print(
            "KARAKTER SAYISI:",
            chunk["character_count"]
        )

        print(
            "SAYFA:",
            chunk["start_page"],
            "-",
            chunk["end_page"]
        )

        print("\nMETİN:")
        print("-" * 70)

        print(
            chunk["text"]
        )

        print("\n" + "=" * 70)