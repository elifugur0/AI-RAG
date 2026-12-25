import json
import os
import sys
from pathlib import Path


os.environ["RAG_CACHE"] = "0"
os.environ["RAG_NO_API"] = "1"

rootDir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(rootDir / "backend"))
sys.path.insert(0, str(rootDir / "tests"))

from config import datasets, defaultDataset
from retrieval.pipeline import denseSearch, rrf, denseTopK, bm25TopK, candidateCount
from retrieval.bm25 import bm25Search
from retrieval.reranker import rerank
from retrieval.query import completeQuestion
from eval import matches

# --dataset ve --split seçenekleri
argv = sys.argv[1:]
opts = {}
for i in range(len(argv) - 1):
    if argv[i].startswith("--"):
        opts[argv[i]] = argv[i + 1]

datasetName = opts.get("--dataset", defaultDataset)
split = opts.get("--split", "dev")
dataset = datasets[datasetName]

questions = json.load(open(rootDir / "tests" / "questions_100.json"))["questions"]
byId = {}
for q in questions:
    byId[q["id"]] = q

todo = []
for q in questions:
    if q.get("split") == split and q["type"] != "trap":
        todo.append(q)


# doğru parça listede kaçıncı sırada
def first(results, expected):
    i = 0
    for r in results:
        i = i + 1
        if matches(r["payload"], expected):
            return i
    return None


def show(value):
    if value is None:
        return "-"
    return str(value)


# kaçan her soru için: doğru parça hangi aşamada kayboldu
rows = []
print(f"\nDiagnose | model: {datasetName} | split: {split} | {len(todo)} questions\n")
print(f"{'id':>3} {'dense':>6} {'bm25':>6} {'rrf30':>6} {'rerank':>7} {'big':>5}  stage")
for q in todo:
    text = q["question"]
    if q["type"] == "followup":
        prev = byId[q["previous"]]
        text = completeQuestion(text, [{"question": prev["question"], "answer": ""}]) or text
    exp = q["expected"]
    

    dense = denseSearch(text, dataset, topK=300)
    bm = bm25Search(text, topK=300)
    fused = rrf((dense[:denseTopK], "dense"), (bm[:bm25TopK], "bm25"))
    cand = fused[:candidateCount]

    if dataset["rerank"]:
        copies = []
        for r in cand:
            copies.append(dict(r))
        reranked = rerank(text, copies, candidateCount)
    else:
        reranked = cand

    rRank = first(reranked, exp)
    if rRank and rRank <= 8:
        continue

    # 100 aday verseydik bulur muyduk
    fusedBig = rrf((dense[:100], "dense"), (bm[:100], "bm25"))[:100]
    if dataset["rerank"]:
        copies = []
        for r in fusedBig:
            copies.append(dict(r))
        big = rerank(text, copies, 100)
    else:
        big = fusedBig

    top3 = []
    for r in reranked[:3]:
        section = str(r["payload"].get("section", ""))[-50:]
        top3.append(f'{r["payload"].get("doc_id")} | {section}')

    row = {"id": q["id"], "question": q["question"], "searched": text,
           "dense": first(dense, exp), "bm25": first(bm, exp), "rrf30": first(cand, exp),
           "rerank": rRank, "big": first(big, exp),
           "top3": top3}
    if row["rrf30"] is None:
        row["stage"] = "A: never reaches the reranker (dense/BM25 too low)"
    else:
        row["stage"] = "B: reaches the reranker but ranked below 8"
    rows.append(row)

    print(f'{q["id"]:>3} {show(row["dense"]):>6} {show(row["bm25"]):>6} {show(row["rrf30"]):>6} '
          f'{show(row["rerank"]):>7} {show(row["big"]):>5}  {row["stage"][:1]}')

out = rootDir / "tests" / "results" / f"diagnose_{datasetName}_{split}.json"
json.dump(rows, open(out, "w"), ensure_ascii=False, indent=2)

a = 0
saved = 0
for r in rows:
    if r["stage"].startswith("A"):
        a = a + 1
    if r["big"] and r["big"] <= 8:
        saved = saved + 1
b = len(rows) - a

print(f"\nMissed: {len(rows)} | A (lost before reranker): {a} | B (lost in reranker): {b}"
      f" | would be found with 100 candidates: {saved}")
print(f"Details: {out}")
