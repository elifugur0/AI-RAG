import json
import re
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# testte önbellek kullanılmasın, --no-api verilirse gpt'ye hiç gidilmesin
os.environ["RAG_CACHE"] = "0"
if "--no-api" in sys.argv:
    os.environ["RAG_NO_API"] = "1"

for arg in sys.argv:
    if arg.startswith("--rerank="):
        os.environ["RAG_RERANK"] = arg.split("=", 1)[1]
    if arg.startswith("--reranker="):
        os.environ["RAG_RERANKER"] = arg.split("=", 1)[1]
    if arg.startswith("--dtype="):
        os.environ["RAG_RERANK_DTYPE"] = arg.split("=", 1)[1]
    if arg.startswith("--candidates="):
        os.environ["RAG_CANDIDATES"] = arg.split("=", 1)[1]

rootDir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(rootDir / "backend"))

from config import defaultDataset
import retrieval.pipeline as pipeline
from retrieval.pipeline import askQuestion, search, searchSplit
from retrieval.query import completeQuestion

defaultTestFile = rootDir / "tests" / "questions_100.json"
resultsDir = rootDir / "tests" / "results"

# --site --full: cevap verilirken sitenin bulduğu parçaları da kaydet (aynı aramayı iki kez yapmamak için)
captured = {}
originalSearchSplit = pipeline.searchSplit


def recordingSearchSplit(question, datasetName=defaultDataset):
    results = originalSearchSplit(question, datasetName)
    captured["results"] = results
    return results


pipeline.searchSplit = recordingSearchSplit


# bulunan parça beklenen bölümden mi geliyor
def matches(payload, expected):
    path = payload.get("section") or ""
    pieces = []
    for p in path.split(" > "):
        pieces.append(p.strip())

    for e in expected:
        if payload.get("doc_id") != e["doc"]:
            continue
        if e["section"] in path:
            return True

        # "3.2 Attention" yazıldıysa 3.2 ile başlayan bölümler de sayılır
        number = re.match(r"^(\d+(?:\.\d+)*)\b", e["section"].strip())
        if number:
            n = number.group(1)
            for p in pieces:
                if p == n or p.startswith(n + " ") or p.startswith(n + "."):
                    return True
    return False


# internet koparsa biraz bekleyip tekrar dene
def retry(func, tries=3):
    for i in range(tries):
        try:
            return func()
        except Exception as error:
            if i == tries - 1:
                raise
            wait = 15 * (i + 1)
            print(f"   ! {type(error).__name__}: retrying in {wait} s...")
            time.sleep(wait)


def runEval(label, full, dataset=defaultDataset, testFile=defaultTestFile, split=None, ids=None, site=False):
    allQuestions = json.loads(Path(testFile).read_text(encoding="utf-8"))["questions"]
    questions = allQuestions
    if split:
        selected = []
        for q in questions:
            if q.get("split") == split:
                selected.append(q)
        questions = selected

    # --ids 113,137: sadece bu soruları çalıştır
    if ids:
        selected = []
        for q in questions:
            if q["id"] in ids:
                selected.append(q)
        questions = selected

    if not questions:
        print(f"No questions found (split: {split!r}). Use --split dev or --split final.")
        return

    rows = []
    answers = {}

    if split:
        splitText = " | split: " + split
    else:
        splitText = ""
    if full:
        modeText = "search + answer"
    else:
        modeText = "search only"
    if site:
        modeText += " | site path (split + neighbors)"
        if os.environ.get("RAG_NO_API") == "1":
            print("! --site with --no-api: questions are split only if the split is already in the cache.")
    rerankText = f"{os.environ.get('RAG_RERANK', 'rerank')} {os.environ.get('RAG_RERANKER', 'default (jina v3.5)')} {os.environ.get('RAG_RERANK_DTYPE', '')}"
    print(f"\nTest: {label} | file: {Path(testFile).name}{splitText} | "
          f"model: {dataset} | reranker: {rerankText} candidates={os.environ.get('RAG_CANDIDATES', 30)} | {modeText} | {len(questions)} questions\n")

    for q in questions:
        t0 = time.time()
        question = q["question"]

        # takip sorusuysa önceki soruyu da gönder
        history = None
        if q["type"] == "followup":
            previous = None
            for x in allQuestions:
                if x["id"] == q["previous"]:
                    previous = x
                    break
            history = [{"question": previous["question"], "answer": answers.get(previous["id"], "")}]

        row = {"id": q["id"], "type": q["type"], "lang": q["lang"], "question": question}
        try:
            if full:
                def askFull():
                    captured.clear()
                    return askQuestion(question, dataset, history)
                r = retry(askFull)
                if site:
                    # beklenen bölüm cevapta kaynak olarak gösterildi mi
                    cited = False
                    for s in r.get("sources", []):
                        if s.get("cited") and matches(s, q.get("expected", [])):
                            cited = True
                            break
                    row["expected_cited"] = cited
                if r.get("answerable"):
                    answers[q["id"]] = r.get("answer", "")
                else:
                    answers[q["id"]] = ""
                row["answered"] = bool(r.get("answerable"))
                row["answer"] = r.get("answer", "")
                row["reason"] = r.get("reason", "")
                searched = r.get("full_question") or question
            else:
                searched = question
                if history:
                    def complete():
                        return completeQuestion(question, history)
                    searched = retry(complete) or question
            row["searched_question"] = searched

            if q["type"] != "trap":
                if site and full:
                    # cevap verilirken sitenin bulduğu parçalar
                    results = captured.get("results") or []
                elif site:
                    def searchIt():
                        return searchSplit(searched, dataset)
                    results = retry(searchIt)
                else:
                    def searchIt():
                        return search(searched, dataset)
                    results = retry(searchIt)

                # komşu parçaları sayma. normalde ilk 8 parçaya bak,
                # site modunda modele giden parçaların hepsine bak
                checked = []
                for x in results:
                    if not x.get("neighbor"):
                        checked.append(x)
                if not site:
                    checked = checked[:8]

                rank = None
                i = 0
                for x in checked:
                    i = i + 1
                    if matches(x["payload"], q["expected"]):
                        rank = i
                        break
                row["rank"] = rank

                # beklenen bölüm gelmese de doğru makale geldi mi
                docs = set()
                for e in q["expected"]:
                    docs.add(e["doc"])
                docFound = False
                for x in checked:
                    if x["payload"].get("doc_id") in docs:
                        docFound = True
                        break
                row["doc_found"] = docFound

                found = []
                for x in checked:
                    found.append(f'{x["payload"].get("doc_id")} | {x["payload"].get("section")}')
                row["found"] = found
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            print(f'{q["id"]:>2} [{q["type"]:<8} {q["lang"]}] {"ERROR (skipped)":<26} {question[:70]}')
            continue

        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)

        if q["type"] == "trap":
            if not full:
                status = "(skipped)"
            elif not row["answered"]:
                status = "REFUSED ✓"
            else:
                status = "ANSWERED ✗"
        else:
            if row["rank"]:
                status = f"rank {row['rank']} ✓"
            else:
                status = "EXPECTED SECTION MISSING ✗"
                if row.get("doc_found"):
                    status = "SECTION MISSING, DOC ✓"
            if full and not row["answered"]:
                status += " | refused"
        print(f'{q["id"]:>2} [{q["type"]:<8} {q["lang"]}] {status:<26} {question[:70]}')

    # sonuçları hesapla: Hit@8, Hit@3, MRR
    failed = []
    ok = []
    for r in rows:
        if "error" in r:
            failed.append(r["id"])
        else:
            ok.append(r)

    measured = []
    for r in ok:
        if r["type"] != "trap":
            measured.append(r)
    n = len(measured)

    hit8 = 0
    hit3 = 0
    foundAll = 0
    reciprocals = []
    for r in measured:
        if r["rank"]:
            foundAll = foundAll + 1
            reciprocals.append(1 / r["rank"])
            if r["rank"] <= 8:
                hit8 = hit8 + 1
            if r["rank"] <= 3:
                hit3 = hit3 + 1
    mrr = sum(reciprocals) / n

    summary = {"label": label, "dataset": dataset, "test_file": Path(testFile).name, "split": split,
               "mode": "site" if site else "search", "ids": ids,
               "date": datetime.now().isoformat(timespec="seconds"),
               "questions": n, "hit_at_8": round(hit8 / n, 3), "hit_at_3": round(hit3 / n, 3), "mrr": round(mrr, 3)}

    if site:
        summary["found_site"] = round(foundAll / n, 3)

    if full:
        traps = []
        for r in ok:
            if r["type"] == "trap":
                traps.append(r)
        if not traps:
            traps = [{"answered": True}]

        answeredCount = 0
        for r in measured:
            if r["answered"]:
                answeredCount = answeredCount + 1
        refusedCount = 0
        for r in traps:
            if not r["answered"]:
                refusedCount = refusedCount + 1
        summary["answered_normal"] = round(answeredCount / n, 3)
        summary["trap_refused"] = round(refusedCount / len(traps), 3)

    print("\n" + "=" * 60)
    docCount = 0
    for r in measured:
        if r.get("doc_found"):
            docCount = docCount + 1
    summary["doc_found"] = round(docCount / n, 3)

    print(f"Hit@8: {hit8}/{n} ({100 * hit8 / n:.0f}%)   Hit@3: {hit3}/{n} ({100 * hit3 / n:.0f}%)   MRR: {mrr:.3f}")
    print(f"Right document found (any section): {docCount}/{n} ({100 * docCount / n:.0f}%)")
    if site:
        print(f"Sent to the model (site path, all chunks): {foundAll}/{n} ({100 * foundAll / n:.0f}%)")
        if full:
            citedCount = 0
            for r in measured:
                if r.get("expected_cited"):
                    citedCount = citedCount + 1
            summary["expected_cited"] = round(citedCount / n, 3)
            print(f"Expected section cited in the answer: {citedCount}/{n} ({100 * citedCount / n:.0f}%)")
    if full:
        print(f"Normal questions answered: {100 * summary['answered_normal']:.0f}%   "
              f"Traps refused: {100 * summary['trap_refused']:.0f}%")

    missed = []
    for r in measured:
        if not r["rank"]:
            missed.append(r["id"])
    if missed:
        print("Expected section missing for:", missed)
    if failed:
        summary["failed"] = failed
        print("Skipped because of errors (internet?):", failed, "-> better run the test again")

    resultsDir.mkdir(exist_ok=True)
    out = resultsDir / f"eval_{label}_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps({"summary": summary, "questions": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {out.relative_to(rootDir)}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    options = {}
    for flag in ("--dataset", "--file", "--split", "--ids"):
        if flag in argv:
            i = argv.index(flag)
            options[flag] = argv[i + 1]
            del argv[i:i + 2]

    args = []
    for a in argv:
        if not a.startswith("--"):
            args.append(a)

    if args:
        label = args[0]
    else:
        label = "run"

    if "--file" in options:
        testFile = rootDir / options["--file"]
    else:
        testFile = defaultTestFile

    ids = None
    if "--ids" in options:
        ids = []
        for x in options["--ids"].split(","):
            if x.strip():
                ids.append(int(x))

    runEval(label=label, full="--full" in argv,
            dataset=options.get("--dataset", defaultDataset),
            testFile=testFile,
            split=options.get("--split"),
            ids=ids,
            site="--site" in argv)
