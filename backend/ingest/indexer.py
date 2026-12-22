import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdrant_client.models import PointIdsList, PointStruct

from config import chunksFile, datasets, defaultDataset
from embedding.model import embed, getModel
from embedding.qdrant import chunkId, createCollection, getClient, pointCount
from retrieval.bm25 import loadChunks

batchSize = 32
scrollSize = 256


# koleksiyondaki bütün noktaların id'leri
def storedIds(collection):
    client = getClient()
    ids = set()
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=scrollSize, offset=offset,
                                       with_payload=False, with_vectors=False)
        for p in points:
            ids.add(p.id)
        if offset is None:
            return ids


# eski sürüm noktaları sıra numarasıyla kaydediyordu (1, 2, 3...).
# vektörleri yeniden hesaplamadan kalıcı id'ye taşı
def moveOldPoints(collection, wanted):
    client = getClient()
    moved = 0
    offset = None
    while True:
        points, offset = client.scroll(collection, limit=scrollSize, offset=offset,
                                       with_payload=True, with_vectors=True)
        oldIds = []
        copies = []
        for p in points:
            if not isinstance(p.id, int):
                continue
            oldIds.append(p.id)
            newId = chunkId(p.payload)
            if newId in wanted:
                copies.append(PointStruct(id=newId, vector=p.vector, payload=p.payload))

        if copies:
            client.upsert(collection_name=collection, points=copies)
            moved = moved + len(copies)
        if oldIds:
            client.delete(collection_name=collection, points_selector=PointIdsList(points=oldIds))

        if offset is None:
            break

    if moved:
        print(f"Moved {moved} old points to permanent ids (no re-embedding).")


# parçaları vektöre çevirip qdrant'a yükle. sadece yeni ya da değişen parçalar yüklenir
def upload(datasetName):
    dataset = datasets[datasetName]
    collection = dataset["collection"]
    if dataset["model"].startswith("/") and not Path(dataset["model"]).exists():
        print(f"\nSkipping {datasetName}: model folder not found ({dataset['model']})")
        return

    chunks = loadChunks(chunksFile)

    # boş parçaları atla
    wanted = {}
    for c in chunks:
        if c.get("text", "").strip():
            wanted[chunkId(c)] = c
    print(f"\n{chunksFile.name}: {len(wanted)} chunks")

    vectorSize = getModel(dataset["model"]).get_sentence_embedding_dimension()
    createCollection(collection, vectorSize)

    moveOldPoints(collection, wanted)
    stored = storedIds(collection)

    # artık chunks.json'da olmayan parçaları sil
    removed = []
    for i in stored:
        if i not in wanted:
            removed.append(i)
    for start in range(0, len(removed), scrollSize):
        part = removed[start:start + scrollSize]
        getClient().delete(collection_name=collection, points_selector=PointIdsList(points=part))
    if removed:
        print(f"Removed {len(removed)} chunks that are no longer in {chunksFile.name}.")

    # qdrant'ta olmayan parçaları yükle
    missing = []
    for i, c in wanted.items():
        if i not in stored:
            missing.append((i, c))

    if not missing:
        print(f"'{collection}' is up to date ({pointCount(collection)} points).")
        return
    print(f"{len(missing)} new or changed chunks to upload.")

    client = getClient()
    for start in range(0, len(missing), batchSize):
        batch = missing[start:start + batchSize]

        texts = []
        for i, c in batch:
            texts.append(c["text"].strip())
        vectors = embed(texts, dataset["model"], batchSize=batchSize)

        points = []
        for (i, c), v in zip(batch, vectors):
            payload = dict(c)
            payload["dataset"] = datasetName
            points.append(PointStruct(id=i, vector=v.tolist(), payload=payload))
        client.upsert(collection_name=collection, points=points)

        uploaded = min(start + batchSize, len(missing))
        print(f"{uploaded}/{len(missing)} uploaded to Qdrant.", flush=True)

    print(f"Done: '{collection}' has {pointCount(collection)} points.")


if __name__ == "__main__":
    names = sys.argv[1:]
    if not names:
        names = [defaultDataset]

    for name in names:
        if name not in datasets:
            sys.exit(f"Unknown dataset '{name}'. Choose from: {', '.join(datasets)}")
        upload(name)
