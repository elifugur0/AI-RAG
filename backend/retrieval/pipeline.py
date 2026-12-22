import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import chunksFile, datasets, defaultDataset, apiDisabled
from embedding.model import embed, getModel
from embedding.qdrant import chunkId, getClient
from generation.checker import checkAnswerability
from generation.citations import renumberCitations
from generation.generator import generateAnswer
from generation.phrases import addPhrases, isRetry
from retrieval import cache
from retrieval.bm25 import bm25Search, getIndex
from retrieval.query import completeQuestion, splitQuestion, writeSearchQuery
from retrieval.reranker import rerank, rerankMulti

# arama ayarları
denseTopK = 30
bm25TopK = 30
candidateCount = int(os.environ.get("RAG_CANDIDATES", 30))
finalTopK = 8
maxPerDoc = int(os.environ.get("RAG_MAX_PER_DOC", 3))
maxChunks = 12
rrfK = 60
rerankMode = os.environ.get("RAG_RERANK", "rerank")

answerStyle = "style6"

progress = threading.local()
lastSearch = {"query": None}


class Stopped(Exception):
    pass


def setProgress(callback, stopEvent=None):
    progress.callback = callback
    progress.stopEvent = stopEvent


# bekleme ekranına hangi adımda olduğumuzu gönder
def report(step, **data):
    stopEvent = getattr(progress, "stopEvent", None)
    if stopEvent is not None and stopEvent.is_set():
        raise Stopped()

    callback = getattr(progress, "callback", None)
    if callback:
        event = {"step": step}
        event.update(data)
        try:
            callback(event)
        except Exception:
            pass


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


def pageLabel(p):
    start = p.get("page_start")
    end = p.get("page_end")
    if not start:
        return ""
    if not end or end == start:
        return f"p. {start}"
    return f"p. {start}-{end}"


def sourceLabel(p):
    parts = []
    name = p.get("source_name") or p.get("doc_id") or "Source"
    section = p.get("section") or ""
    page = pageLabel(p)
    for x in (name, section, page):
        if x:
            parts.append(x)
    return " | ".join(parts)


# site açılırken modelleri önceden yükle, ilk soru beklemesin
def preload(datasetName=defaultDataset):
    getModel(datasets[datasetName]["model"])
    if datasets[datasetName]["rerank"] and rerankMode not in ("none", "dense"):
        from retrieval.reranker import getReranker
        getReranker()


def askQuestion(question, datasetName=defaultDataset, history=None):
    question = question.strip()
    if not question:
        return {"success": False, "answerable": False, "question": question,
                "answer": "Lütfen bir soru giriniz.", "sources": []}

    # "anlamadım" gibi bir tekrar anlatma isteği mi
    retry = False
    if history and isRetry(question):
        retry = True

    # önce önbelleğe bak (tekrar anlatmada bakma, aynı cevap gelmesin)
    useCache = cache.isEnabled() and datasetName in datasets
    if retry:
        useCache = False
    if useCache:
        version = f"{cache.versionTag(datasetName, chunksFile)}:{answerStyle}"
        vector = embed(question, datasets[datasetName]["model"])
        hit = cache.lookup(question, vector, version)
        if hit:
            hit["full_question"] = None
            return addPhrases(hit)

    # takip sorusuysa önceki konuşmaya bakarak tamamla
    fullQuestion = None
    if history:
        report("context")
        fullQuestion = completeQuestion(question, history)
        if fullQuestion and fullQuestion.strip() != question:
            question = fullQuestion.strip()
            if useCache:
                vector = embed(question, datasets[datasetName]["model"])
                hit = cache.lookup(question, vector, version)
                if hit:
                    hit["full_question"] = fullQuestion
                    return addPhrases(hit)
        else:
            fullQuestion = None

    # tekrar anlatmada önceki cevabı da yazma adımına ver
    previousAnswer = None
    if retry:
        previousAnswer = history[-1].get("answer") or None

    result = answerQuestion(question, datasetName, fullQuestion, previousAnswer)
    if useCache:
        cache.store(question, vector, result, version)
    return addPhrases(result, retry)


def answerQuestion(question, datasetName, fullQuestion, previousAnswer=None):
    t = time.perf_counter()
    report("search")
    results = searchSplit(question, datasetName)
    print(f"[time] search total {time.perf_counter() - t:.1f}s")

    foundSources = []
    for r in results:
        p = r.get("payload", {})
        foundSources.append({
            "doc": p.get("source_name") or p.get("doc_id") or "Source",
            "doc_id": p.get("doc_id"),
            "section": p.get("section") or "",
            "page": pageLabel(p),
        })
    report("sources", sources=foundSources)
    report("check")

    # kaynaklarda cevap var mı (tekrar anlatmada bakma, bu soru az önce cevaplandı)
    t = time.perf_counter()
    if previousAnswer:
        check = {"answerable": True, "reason": "re-explaining the previous answer"}
    else:
        check = checkAnswerability(question, results)
    answerable = check.get("answerable", False)
    reason = check.get("reason", "")

    outOfScope = bool(check.get("out_of_scope", False))
    if outOfScope:
        print("[check] out of scope, no second search")

    # cevap yoksa bir kere de ingilizce çeviriyle ara (reranker'sız)
    if not answerable and not outOfScope and not datasets[datasetName]["translate"] and not apiDisabled():
        report("retry")
        retry = search(question, datasetName, translate=True, skipRerank=True)
        if lastSearch["query"]:
            second = checkAnswerability(question, retry)
            if second.get("answerable", False):
                results = retry
                answerable = True
                reason = second.get("reason", "")
    print(f"[time] answerability check {time.perf_counter() - t:.1f}s")

    if not answerable:
        labels = []
        for r in results:
            labels.append(sourceLabel(r.get("payload", {})))
        return {
            "success": True,
            "answerable": False,
            "question": question,
            "full_question": fullQuestion,
            "search_query": lastSearch["query"],
            "answer": "Üzgünüm, şu an buna cevap veremiyorum.",
            "reason": reason,
            "sources": [],
            "retrieved_labels": labels,
        }

    t = time.perf_counter()
    report("write")
    answer = generateAnswer(question, results, previousAnswer)
    print(f"[time] answer writing {time.perf_counter() - t:.1f}s")

    payloadFields = ("doc_id", "source_name", "source_type", "file", "author", "year", "section",
                     "section_id", "page_start", "page_end", "part", "part_count")
    scoreFields = ("rrf_score", "dense_score", "bm25_score", "rerank_score")

    sources = []
    for r in results:
        p = r.get("payload", {})
        item = {}
        for field in payloadFields:
            item[field] = p.get(field)
        item["text"] = p.get("raw_text") or p.get("text", "")
        for field in scoreFields:
            item[field] = r.get(field)
        sources.append(item)

    answer, sources, citationCount = renumberCitations(answer, sources)
    return {
        "success": True,
        "answerable": True,
        "question": question,
        "full_question": fullQuestion,
        "search_query": lastSearch["query"],
        "answer": answer,
        "reason": reason,
        "citation_count": citationCount,
        "chunks_checked": len(results),
        "dataset": datasetName,
        "sources": sources,
    }


if __name__ == "__main__":
    result = askQuestion(input("\nQuestion: "))
    print("\n" + "=" * 80)
    print("Answerable:", result.get("answerable"))
    print("\n" + result.get("answer", ""))
    if result.get("reason"):
        print("\nReason:", result["reason"])

    i = 0
    for s in result.get("sources", []):
        i = i + 1
        if s.get("cited"):
            mark = "*"
        else:
            mark = " "
        print(f"[{i}] {mark} {sourceLabel(s)}")
