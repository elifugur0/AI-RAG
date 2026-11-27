import json
from pathlib import Path

from chonkie import SentenceChunker
from transformers import AutoTokenizer


INPUT_PATH = Path(
    "data/chunks/ogretmenlikKanunu_chunks.json"
)

OUTPUT_PATH = Path(
    "data/chunks/ogretmenlikKanunu_chonkie_token_256_chunks.json"
)

TOKENIZER_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-mpnet-base-v2"
)

CHUNK_SIZE = 256
CHUNK_OVERLAP = 0
MIN_SENTENCES_PER_CHUNK = 1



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



def load_tokenizer():

    print(
        "\nMPNet tokenizer yükleniyor..."
    )

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_NAME
    )

    print(
        "MPNet tokenizer başarıyla yüklendi."
    )

    return tokenizer


def count_tokens(
    text,
    tokenizer
):

    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    return len(token_ids)



def create_chonkie_chunker(
    tokenizer
):

    chunker = SentenceChunker(
        tokenizer=tokenizer,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        min_sentences_per_chunk=(
            MIN_SENTENCES_PER_CHUNK
        )
    )

    return chunker



if __name__ == "__main__":

    print("=" * 60)
    print("CHONKIE TOKEN-BASED SENTENCE CHUNKING")
    print("=" * 60)




    legal_chunks = load_legal_chunks(
        INPUT_PATH
    )

    print(
        "\nToplam legal chunk:",
        len(legal_chunks)
    )




    tokenizer = load_tokenizer()



    chunker = create_chonkie_chunker(
        tokenizer
    )

    print(
        "\nChonkie SentenceChunker hazır."
    )

    print(
        "Chunk size:",
        CHUNK_SIZE,
        "token"
    )

    print(
        "Chunk overlap:",
        CHUNK_OVERLAP
    )




    final_chunks = []

    global_chunk_id = 1


    for legal_chunk in legal_chunks:

        text = legal_chunk["text"]



        chonkie_parts = chunker(
            text
        )


        print(
            f"{legal_chunk['article_type']} "
            f"{legal_chunk['article_number']} "
            f"→ {len(chonkie_parts)} "
            f"Chonkie chunk"
        )


        for part_number, part in enumerate(
            chonkie_parts,
            start=1
        ):

            chunk_text = (
                part.text.strip()
            )


            token_count = count_tokens(
                chunk_text,
                tokenizer
            )


            output_chunk = {

                "chunk_id":
                    global_chunk_id,

                "chunking_method":
                    "chonkie_sentence_token",

                "chonkie_part":
                    part_number,

                "tokenizer":
                    TOKENIZER_NAME,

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

                "token_count":
                    token_count,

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



    token_counts = [
        chunk["token_count"]
        for chunk in final_chunks
    ]


    if token_counts:

        average_tokens = (
            sum(token_counts)
            / len(token_counts)
        )

        min_tokens = min(
            token_counts
        )

        max_tokens = max(
            token_counts
        )

    else:

        average_tokens = 0
        min_tokens = 0
        max_tokens = 0



    print("\n" + "=" * 60)
    print("CHONKIE TOKEN-BASED CHUNKING TAMAMLANDI")
    print("=" * 60)

    print(
        "\nBaşlangıç legal chunk:",
        len(legal_chunks)
    )

    print(
        "Oluşan Chonkie chunk:",
        len(final_chunks)
    )

    print(
        "Chunk size:",
        CHUNK_SIZE,
        "token"
    )

    print(
        "Overlap:",
        CHUNK_OVERLAP
    )

    print(
        "\nTOKEN İSTATİSTİKLERİ"
    )

    print(
        "Minimum token:",
        min_tokens
    )

    print(
        "Ortalama token:",
        round(
            average_tokens,
            2
        )
    )

    print(
        "Maksimum token:",
        max_tokens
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
            chunk["article_type"]
            == "madde"

            and

            chunk["article_number"]
            == 13
        )
    ]


    print("\n" + "=" * 60)
    print("MADDE 13 - CHONKIE TOKEN-BASED")
    print("=" * 60)

    print(
        "\nMadde 13 Chonkie chunk sayısı:",
        len(article_13_chunks)
    )


    for chunk in article_13_chunks:

        print("\n" + "-" * 60)

        print(
            "Part:",
            chunk["chonkie_part"]
        )

        print(
            "Token:",
            chunk["token_count"]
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