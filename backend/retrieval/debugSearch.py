# /api/search için sıralama raporu

from config import datasets, defaultDataset
from retrieval.bm25 import bm25Search
from retrieval.reranker import rerank
from retrieval.settings import bm25TopK, candidateCount, denseTopK
from retrieval.search import denseSearch, rrf



# /api/search için: hedef bölüm hangi aramada kaçıncı sırada çıktı
def searchReport(question, datasetName=defaultDataset, targets=(), depth=300):
    dataset = datasets[datasetName]
    dense = denseSearch(question, dataset, topK=depth)
    bm = bm25Search(question, topK=depth)
    fused = rrf((dense[:denseTopK], "dense"), (bm[:bm25TopK], "bm25"))

    copies = []
    for r in fused[:candidateCount]:
        copies.append(dict(r))
    reranked = rerank(question, copies, candidateCount)

    def label(r):
        p = r.get("payload", {})
        section = str(p.get("section", "")).split(" > ")[-1]
        return f"{p.get('doc_id')} p.{p.get('page_start')} | {section[:60]}"

    def firstRank(results, target):
        i = 0
        for r in results:
            i = i + 1
            section = str(r.get("payload", {}).get("section", ""))
            if target.lower() in section.lower():
                return i
        return None

    targetRanks = {}
    for t in targets:
        targetRanks[t] = {
            "dense": firstRank(dense, t),
            "bm25": firstRank(bm, t),
            "rrf_top30": firstRank(fused[:candidateCount], t),
            "rerank": firstRank(reranked, t),
        }

    rerankTop = []
    for r in reranked[:10]:
        rerankTop.append(f"{r.get('rerank_score', 0):.3f} {label(r)}")
    denseTop = []
    for r in dense[:10]:
        denseTop.append(label(r))
    bm25Top = []
    for r in bm[:10]:
        bm25Top.append(label(r))

    return {
        "question": question,
        "target_ranks": targetRanks,
        "rerank_top10": rerankTop,
        "dense_top10": denseTop,
        "bm25_top10": bm25Top,
    }
