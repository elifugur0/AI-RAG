from sentence_transformers import SentenceTransformer


MODEL_NAME = "mixedbread-ai/mxbai-embed-large-v1"


print("=" * 60)
print("MXBAI EMBEDDING TESTİ")
print("=" * 60)


print("\nModel yükleniyor...")

model = SentenceTransformer(
    MODEL_NAME
)

print("Model başarıyla yüklendi.")


# ---------------------------------------------------------
# Örnek bir hukuk cümlesi
# ---------------------------------------------------------

text = (
    "Akademiden çıkarma cezasına karşı "
    "Akademik Kurula itiraz edilebilir."
)


print("\nÖrnek metin:")
print(text)


# ---------------------------------------------------------
# Metni embedding vectorüne dönüştürüyoruz.
# ---------------------------------------------------------

embedding = model.encode(
    text,
    normalize_embeddings=True
)


print("\nEmbedding oluşturuldu.")


# ---------------------------------------------------------
# Vector boyutunu kontrol ediyoruz.
# ---------------------------------------------------------

print(
    "Vector boyutu:",
    embedding.shape
)

print(
    "Dimension:",
    len(embedding)
)


# ---------------------------------------------------------
# Vectorün tamamını yazdırmak yerine ilk 10 değeri
# gösteriyoruz.
# ---------------------------------------------------------

print("\nVectorün ilk 10 değeri:")

print(
    embedding[:10]
)