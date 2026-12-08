"""
Embedding model: turns text into vectors.

The same model must embed the chunks (ingest/indexer.py) and the questions
(retrieval/pipeline.py), otherwise the vectors are not comparable. Models are
loaded once, on first use, and kept in memory.
"""
from sentence_transformers import SentenceTransformer

MAX_SEQ_LENGTH = 512   # our chunks are ~1,200 characters, 512 tokens is enough
_models = {}


def get_model(name):
    if name not in _models:
        print(f"Loading embedding model: {name}")
        model = SentenceTransformer(name)
        model.max_seq_length = MAX_SEQ_LENGTH
        _models[name] = model
        print("Embedding model ready.")
    return _models[name]


def embed(texts, model_name, batch_size=32):
    """Normalized vectors (cosine similarity = dot product). A single string gives one vector."""
    return get_model(model_name).encode(texts, normalize_embeddings=True, batch_size=batch_size)
