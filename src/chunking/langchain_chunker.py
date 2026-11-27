import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


INPUT_PATH = Path(
    "data/chunks/ogretmenlikKanunu_chunks.json"
)

OUTPUT_PATH = Path(
    "data/chunks/ogretmenlikKanunu_langchain_chunks.json"
)

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


def load_legal_chunks(json_path):

    with open(
        json_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)



def save_json(data, json_path):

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



def create_text_splitter():

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE,

        chunk_overlap=CHUNK_OVERLAP,

        separators=[
            "\n\n",
            "\n",
            ". ",
            " ",
            ""
        ],

        length_function=len,

        is_separator_regex=False
    )

    return splitter



if __name__ == "__main__":

    print("=" * 60)
    print("LANGCHAIN RECURSIVE CHARACTER CHUNKING")
    print("=" * 60)



    legal_chunks = load_legal_chunks(
        INPUT_PATH
    )

    print(
        "\nToplam legal chunk:",
        len(legal_chunks)
    )



    splitter = create_text_splitter()

    print(
        "LangChain RecursiveCharacterTextSplitter hazır."
    )

    print(
        "Chunk size:",
        CHUNK_SIZE,
        "karakter"
    )

    print(
        "Chunk overlap:",
        CHUNK_OVERLAP,
        "karakter"
    )



    final_chunks = []

    global_chunk_id = 1


    for legal_chunk in legal_chunks:

        text = legal_chunk["text"]



        langchain_parts = splitter.split_text(
            text
        )


        print(
            f"{legal_chunk['article_type']} "
            f"{legal_chunk['article_number']} "
            f"→ {len(langchain_parts)} "
            f"LangChain chunk"
        )


        for part_number, chunk_text in enumerate(
            langchain_parts,
            start=1
        ):

            chunk_text = chunk_text.strip()


            output_chunk = {

                "chunk_id":
                    global_chunk_id,

                "chunking_method":
                    "langchain_recursive_character",

                "langchain_part":
                    part_number,

                "chunk_size":
                    CHUNK_SIZE,

                "chunk_overlap":
                    CHUNK_OVERLAP,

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

                "word_count":
                    len(
                        chunk_text.split()
                    ),

                "character_count":
                    len(chunk_text),

                "text":
                    chunk_text
            }


            final_chunks.append(
                output_chunk
            )

            global_chunk_id += 1



    save_json(
        final_chunks,
        OUTPUT_PATH
    )


    character_counts = [

        chunk["character_count"]

        for chunk in final_chunks
    ]


    if character_counts:

        minimum = min(
            character_counts
        )

        maximum = max(
            character_counts
        )

        average = (
            sum(character_counts)
            / len(character_counts)
        )

    else:

        minimum = 0
        maximum = 0
        average = 0



    print("\n" + "=" * 60)
    print("LANGCHAIN CHUNKING TAMAMLANDI")
    print("=" * 60)

    print(
        "\nBaşlangıç legal chunk:",
        len(legal_chunks)
    )

    print(
        "Oluşan LangChain chunk:",
        len(final_chunks)
    )

    print(
        "Chunk size:",
        CHUNK_SIZE,
        "karakter"
    )

    print(
        "Overlap:",
        CHUNK_OVERLAP,
        "karakter"
    )

    print(
        "\nKARAKTER İSTATİSTİKLERİ"
    )

    print(
        "Minimum karakter:",
        minimum
    )

    print(
        "Ortalama karakter:",
        round(
            average,
            2
        )
    )

    print(
        "Maksimum karakter:",
        maximum
    )

    print(
        "\nDosya:"
    )

    print(
        OUTPUT_PATH
    )



    article_13_chunks = [

        chunk

        for chunk in final_chunks

        if (
            chunk["article_type"] == "madde"

            and

            chunk["article_number"] == 13
        )
    ]


    print("\n" + "=" * 60)
    print("MADDE 13 - LANGCHAIN")
    print("=" * 60)

    print(
        "\nMadde 13 LangChain chunk sayısı:",
        len(article_13_chunks)
    )


    for chunk in article_13_chunks:

        print("\n" + "-" * 60)

        print(
            "Part:",
            chunk["langchain_part"]
        )

        print(
            "Kelime:",
            chunk["word_count"]
        )

        print(
            "Karakter:",
            chunk["character_count"]
        )

        print(
            "İlk 200 karakter:"
        )

        print(
            chunk["text"][:200]
        )