# soru cevaplama akışı
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import chunksFile, datasets, defaultDataset, apiDisabled
from embedding.model import embed, getModel
from generation.checker import checkAnswerability
from generation.citations import renumberCitations
from generation.generator import generateAnswer
from generation.phrases import addPhrases, isRetry
from retrieval import cache
from retrieval.query import completeQuestion
# app.py ve testler bu isimlerin bazılarını pipeline üzerinden kullanıyor
from retrieval.progress import Stopped, report, setProgress
from retrieval.settings import answerStyle, bm25TopK, candidateCount, denseTopK, rerankMode
from retrieval.search import denseSearch, lastSearch, rrf, search
from retrieval.labels import pageLabel, sourceLabel
from retrieval.debugSearch import searchReport
from retrieval.splitSearch import searchSplit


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
