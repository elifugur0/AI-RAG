from sentence_transformers import SentenceTransformer

maxSeqLength = 512
models = {}


# model bir kere yüklenir, sonra hep aynısı kullanılır
def getModel(name):
    if name not in models:
        print(f"Loading embedding model: {name}")
        model = SentenceTransformer(name)
        model.max_seq_length = maxSeqLength
        models[name] = model
        print("Embedding model ready.")
    return models[name]


def embed(texts, modelName, batchSize=32):
    model = getModel(modelName)
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=batchSize)
    return vectors

