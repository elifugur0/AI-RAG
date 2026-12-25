# hibrit arama, birleştirme, sıralama ve komşu parçalar

from config import datasets, defaultDataset
from embedding.model import embed
from embedding.qdrant import chunkId, getClient
from retrieval.bm25 import bm25Search, getIndex
from retrieval.query import writeSearchQuery
from retrieval.reranker import rerank
from retrieval.settings import (
    bm25TopK,
    candidateCount,
    denseTopK,
    finalTopK,
    maxChunks,
    maxPerDoc,
    rerankMode,
    rrfK)
from retrieval.progress import report

lastSearch = {"query": None}


# soruyu vektöre çevirip qdrant'ta en yakın parçaları bul
def denseSearch(question, dataset, topK=denseTopK):
    vector = embed(question, dataset["model"]).tolist()
    response = getClient().query_points(collection_name=dataset["collection"], query=vector,
                                        limit=topK, with_payload=True)

    results = []
    rank = 0
    for p in response.points:
        rank = rank + 1
        results.append({"id": p.id, "rank": rank, "score": p.score, "payload": p.payload})
    return results


def rrfScore(item):
    return item["rrf_score"]


# iki aramanın sıralamasını tek listede birleştir: her parça 1 / (60 + sırası) puan alır
def rrf(*resultLists, k=rrfK):
    fused = {}
    for results, kind in resultLists:
        for r in results:
            if r["id"] not in fused:
                fused[r["id"]] = {"id": r["id"], "payload": r["payload"], "rrf_score": 0.0,
                                  "dense_rank": None, "dense_score": None,
                                  "bm25_rank": None, "bm25_score": None}
            item = fused[r["id"]]
            item["rrf_score"] += 1 / (k + r["rank"])

            if kind:
                item[kind + "_rank"] = r["rank"]
                item[kind + "_score"] = r["score"]

    return sorted(fused.values(), key=rrfScore, reverse=True)


def search(question, datasetName=defaultDataset, translate=None, topK=finalTopK,
           neighbors=True, useReranker=True, skipRerank=False):
    if datasetName not in datasets:
        raise ValueError(f"Unknown dataset: {datasetName}")
    dataset = datasets[datasetName]

    def finish(chosen):
        if neighbors:
            return addNeighbors(chosen)
        return chosen

    if rerankMode == "dense":
        return finish(denseSearch(question, dataset, topK))

    # hem anlam araması hem kelime araması
    lists = []
    lists.append((denseSearch(question, dataset), "dense"))
    lists.append((bm25Search(question, bm25TopK), "bm25"))

    if translate is None:
        useTranslate = dataset["translate"]
    else:
        useTranslate = translate

    lastSearch["query"] = None
    if useTranslate:
        english = writeSearchQuery(question)
        if english:
            lastSearch["query"] = english
            lists.append((denseSearch(english, dataset), None))
            lists.append((bm25Search(english, bm25TopK), None))

    fused = rrf(*lists)

    if not useReranker:
        return fused[:candidateCount]
    if skipRerank:
        return finish(fused[:topK])

    # 30 aday reranker'a gidiyor, en iyi 8 tanesi kalıyor
    if dataset["rerank"] and rerankMode != "none":
        report("rerank", candidates=min(len(fused), candidateCount))
    if dataset["rerank"] and rerankMode == "fuse":
        return finish(fuseWithReranker(question, fused[:candidateCount], topK))
    if dataset["rerank"] and rerankMode != "none":
        candidates = fused[:candidateCount]
        ranked = rerank(question, candidates, len(candidates))
        return finish(pickVaried(ranked, topK))
    return finish(pickVaried(fused, topK))


# aynı bölümü iki kere alma, bir pdf'ten en fazla maxPerDoc parça al
def pickVaried(results, count):
    chosen = []
    skipped = []
    sections = set()
    docCounts = {}

    for r in results:
        payload = r.get("payload", {})
        section = payload.get("section_id") or r["id"]
        doc = payload.get("doc_id")

        if section in sections:
            continue
        if docCounts.get(doc, 0) >= maxPerDoc:
            skipped.append(r)
            continue

        sections.add(section)
        docCounts[doc] = docCounts.get(doc, 0) + 1
        chosen.append(r)
        if len(chosen) == count:
            return chosen

    # yeterince farklı kaynak yoksa kalan yerleri sıradakilerle doldur
    for r in skipped:
        if len(chosen) == count:
            break
        chosen.append(r)

    return chosen


def fusedScore(item):
    return item["fused_score"]


# denenip bırakılan yöntem: reranker sırasını da rrf'ye katmak
def fuseWithReranker(question, candidates, topK):
    ranked = rerank(question, candidates, len(candidates))

    i = 0
    for c in ranked:
        i = i + 1
        c["rerank_rank"] = i
        scores = []
        for r in (c.get("dense_rank"), c.get("bm25_rank"), i):
            if r:
                scores.append(1 / (rrfK + r))
        c["fused_score"] = sum(scores)

    ordered = sorted(ranked, key=fusedScore, reverse=True)
    return ordered[:topK]


# bulunan parçanın aynı bölümdeki önceki ve sonraki parçasını da ekle
def addNeighbors(results):
    chunks, _ = getIndex()
    if not chunks or "section_id" not in chunks[0]:
        return results

    position = {}
    for c in chunks:
        position[(c.get("section_id"), c.get("part"))] = c

    taken = set()
    for r in results:
        taken.add(r["id"])

    extra = []
    for r in results:
        p = r.get("payload", {})
        section = p.get("section_id")
        part = p.get("part")
        if not section or not part:
            continue

        for other in (part - 1, part + 1):
            if len(results) + len(extra) >= maxChunks:
                break
            found = position.get((section, other))
            if not found:
                continue
            foundId = chunkId(found)
            if foundId not in taken:
                taken.add(foundId)
                neighbor = {"id": foundId, "payload": found, "rrf_score": 0.0,
                            "dense_rank": None, "dense_score": None, "bm25_rank": None,
                            "bm25_score": None, "neighbor": True}
                extra.append((r["id"], neighbor))

    # komşu parça, bulunduğu parçanın hemen arkasına gelsin
    output = []
    for r in results:
        output.append(r)
        for owner, neighbor in extra:
            if owner == r["id"]:
                output.append(neighbor)
    return output
