from qdrant_client import QdrantClient


# Docker üzerinde çalışan Qdrant'a bağlanıyoruz.
client = QdrantClient(
    host="localhost",
    port=6333
)


try:
    collections = client.get_collections()

    print("=" * 60)
    print("QDRANT BAĞLANTI TESTİ")
    print("=" * 60)

    print("\nQdrant bağlantısı başarılı!")

    print(
        "Mevcut collection sayısı:",
        len(collections.collections)
    )

    if collections.collections:

        print("\nCollection'lar:")

        for collection in collections.collections:
            print(
                "-",
                collection.name
            )

    else:

        print(
            "\nHenüz collection bulunmuyor."
        )

except Exception as error:

    print("=" * 60)
    print("QDRANT BAĞLANTI HATASI")
    print("=" * 60)

    print(error)