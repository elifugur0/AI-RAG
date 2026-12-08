"""
Step 3 of ingest: embed every chunk and upload it to Qdrant.

    python backend/ingest/indexer.py              (the model the site uses: bge_ft_v2)
    python backend/ingest/indexer.py bge bge_ft   (other models, for comparison)

Point id = chunk position + 1 (counted over data/chunks/chunks.json); BM25 uses the same
numbers, so the two searches can be fused. If the collection already holds exactly these
chunks it is skipped; if the chunks changed (a new PDF, a parser fix) the collection is
emptied and filled again, because the numbers have shifted.
"""
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client.models import PointStruct

from config import CHUNKS_FILE, DATASETS, DEFAULT_DATASET
from embedding.model import embed, get_model
from embedding.qdrant import create_collection, get_client, point_count
from retrieval.bm25 import load_chunks

BATCH_SIZE = 32   # 32 chunks per request: much faster than one by one


def is_up_to_date(collection, numbered):
    """Same number of points AND the first, middle and last chunk texts match."""
    if point_count(collection) != len(numbered):
        return False
    sample = [numbered[0], numbered[len(numbered) // 2], numbered[-1]]
    stored = {p.id: p.payload for p in get_client().retrieve(collection, ids=[i for i, _ in sample])}
    return all(stored.get(i, {}).get("text") == c.get("text") for i, c in sample)


def upload(dataset_name):
    dataset = DATASETS[dataset_name]
    collection = dataset["collection"]
    if dataset["model"].startswith("/") and not Path(dataset["model"]).exists():
        print(f"\nSkipping {dataset_name}: model folder not found ({dataset['model']})")
        return

    chunks = load_chunks(CHUNKS_FILE)
    numbered = [(i, c) for i, c in enumerate(chunks, start=1) if c.get("text", "").strip()]
    print(f"\n{CHUNKS_FILE.name}: {len(numbered)} chunks")

    if is_up_to_date(collection, numbered):
        print(f"'{collection}' is up to date ({len(numbered)} points), skipping.")
        return
    if point_count(collection):
        print(f"'{collection}' is outdated ({point_count(collection)} points, now {len(numbered)}, "
              "or the chunks changed); uploading again.")
    vector_size = get_model(dataset["model"]).get_sentence_embedding_dimension()
    create_collection(collection, vector_size, recreate=True)

    client = get_client()
    for start in range(0, len(numbered), BATCH_SIZE):
        batch = numbered[start:start + BATCH_SIZE]
        vectors = embed([c["text"].strip() for _, c in batch], dataset["model"], batch_size=BATCH_SIZE)
        client.upsert(collection_name=collection, points=[
            PointStruct(id=i, vector=v.tolist(), payload={**c, "dataset": dataset_name})
            for (i, c), v in zip(batch, vectors)])
        print(f"{min(start + BATCH_SIZE, len(numbered))}/{len(numbered)} uploaded to Qdrant.", flush=True)
    print(f"Done: '{collection}' has {point_count(collection)} points.")


if __name__ == "__main__":
    for name in sys.argv[1:] or [DEFAULT_DATASET]:
        if name not in DATASETS:
            sys.exit(f"Unknown dataset '{name}'. Choose from: {', '.join(DATASETS)}")
        upload(name)
