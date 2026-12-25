# çok parçalı soruyu alt sorulara bölerek arama
import time
from concurrent.futures import ThreadPoolExecutor

from config import datasets, defaultDataset
from retrieval.query import splitQuestion
from retrieval.reranker import rerankMulti
from retrieval.search import addNeighbors, lastSearch, pickVaried, search
from retrieval.settings import candidateCount, finalTopK
from retrieval.progress import report



# soru birden çok şey soruyorsa her alt soruyu ayrı ara, sonra sırayla birleştir
def searchSplit(question, datasetName=defaultDataset):
    t0 = time.perf_counter()
    parts = splitQuestion(question)
    tSplit = time.perf_counter() - t0

    if not parts:
        return search(question, datasetName)

    # her alt soruya düşen parça sayısı (yukarı yuvarla, +1)
    share = finalTopK // len(parts)
    if finalTopK % len(parts) != 0:
        share = share + 1
    share = share + 1

    # reranker'a giden toplam aday sayısı tek soruluk aramayla aşağı yukarı aynı kalsın
    perPart = candidateCount // len(parts)
    if perPart < 10:
        perPart = 10

    def searchPart(part):
        found = search(part["search"], datasetName, neighbors=False, useReranker=False)
        return found[:perPart]

    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        candidates = list(pool.map(searchPart, parts))
    tSearch = time.perf_counter() - t1

    candidateTotal = 0
    for c in candidates:
        candidateTotal = candidateTotal + len(c)

    t2 = time.perf_counter()
    if datasets[datasetName]["rerank"]:
        report("rerank", candidates=candidateTotal, parts=len(parts))
        groups = []
        for p, c in zip(parts, candidates):
            groups.append((p["search"], c))
        ranked = rerankMulti(groups, share * 3)
    else:
        ranked = []
        for c in candidates:
            ranked.append(c[:share * 3])
    tRerank = time.perf_counter() - t2
    print(f"[time] split {tSplit:.1f}s | search {tSearch:.1f}s | reranker {tRerank:.1f}s ({candidateTotal} candidates)")

    # her alt sorudan çeşitli kaynaklardan 'share' kadar parça seç
    picks = []
    for results in ranked:
        picks.append(pickVaried(results, share))

    # sırayla birer tane alarak birleştir
    merged = []
    seen = set()
    for i in range(share):
        for chosen in picks:
            if i < len(chosen) and chosen[i]["id"] not in seen:
                seen.add(chosen[i]["id"])
                merged.append(chosen[i])

    searchTexts = []
    questionTexts = []
    for p in parts:
        searchTexts.append(p["search"])
        questionTexts.append(p["question"])
    print(f"[split] {len(parts)} sub-questions, {len(merged)} chunks: " + " | ".join(searchTexts))
    lastSearch["query"] = "Split into: " + " | ".join(questionTexts)
    return addNeighbors(merged)
