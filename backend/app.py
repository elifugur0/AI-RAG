import json
import queue
import sys
import threading
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import os

from flask import Flask, Response, jsonify, redirect, render_template, request, send_from_directory

from config import coverDir, datasets, defaultDataset, frontendDir, pdfDir, rootDir
from embedding.model import getModel
from generation import highlight
from ingest.regions import regionOf
from retrieval import cache
from retrieval.bm25 import loadChunks
from retrieval.pipeline import Stopped, askQuestion, preload, searchReport, setProgress

app = Flask(__name__, template_folder=str(frontendDir / "templates"),
            static_folder=str(frontendDir / "static"))

# sayfaya gönderilecek kaynak alanları
sourceFields = ("doc_id", "source_name", "source_type", "file", "section", "section_id",
                "page_start", "page_end", "part", "part_count", "text", "cited",
                "dense_score", "rerank_score")
libraryFile = frontendDir / "static" / "sources.json"

passages = {}


@app.get("/")
def home():
    return send_from_directory(frontendDir / "templates", "index.html")


# istekten soruyu ve son 2 soru-cevabı al
def readQuestion():
    body = request.get_json(silent=True) or {}
    question = str(body.get("question") or "").strip()

    if not question:
        return None, None, "The question is empty. Write a question and send it again."
    if len(question) > 1000:
        return None, None, "The question is too long. Use at most 1000 characters."

    history = body.get("history") or []
    lastTwo = []
    if isinstance(history, list):
        for h in history[-2:]:
            if isinstance(h, dict):
                lastTwo.append(h)
    return question, lastTwo, None


@app.post("/api/ask")
def ask():
    question, history, error = readQuestion()
    if error:
        return jsonify({"error": error}), 400

    try:
        result = askQuestion(question, defaultDataset, history)
    except Exception as error:
        app.logger.exception("Error while answering")
        return jsonify({"error": f"Could not produce an answer ({type(error).__name__})"}), 500
    return jsonify(pageResult(result))


# bekleme ekranı için: her adım bitince bir satır gönder
@app.post("/api/askStream")
def askStream():
    question, history, error = readQuestion()
    if error:
        return jsonify({"error": error}), 400

    events = queue.Queue()
    stopEvent = threading.Event()

    def work():
        setProgress(events.put, stopEvent)
        try:
            result = askQuestion(question, defaultDataset, history)
            events.put({"step": "done", "result": pageResult(result)})
        except Stopped:
            app.logger.info("Question stopped by the user")
        except Exception as error:
            app.logger.exception("Error while answering")
            events.put({"step": "error", "error": f"Could not produce an answer ({type(error).__name__})"})
        finally:
            setProgress(None)

    thread = threading.Thread(target=work, daemon=True)
    thread.start()

    # kullanıcı durdur'a basınca bağlantı kopar, boş satır yazarken bunu fark edip işi durduruyoruz
    def lines():
        try:
            while True:
                try:
                    event = events.get(timeout=0.5)
                except queue.Empty:
                    yield "\n"
                    continue

                yield json.dumps(event, ensure_ascii=False) + "\n"
                if event["step"] == "done" or event["step"] == "error":
                    break
        finally:
            stopEvent.set()

    headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    return Response(lines(), mimetype="application/x-ndjson", headers=headers)


def pageResult(result):
    sources = []
    for s in result.get("sources", []):
        item = {}
        for field in sourceFields:
            item[field] = s.get(field)
        sources.append(item)

    return {
        "answerable": result.get("answerable", False),
        "answer": result.get("answer", ""),
        "reason": result.get("reason", ""),
        "sources": sources,
        "citation_count": result.get("citation_count", 0),
        "chunks_checked": result.get("chunks_checked", len(sources)),
        "retrieved_labels": result.get("retrieved_labels", []),
        "search_query": result.get("search_query"),
        "full_question": result.get("full_question"),
        "cache": result.get("cache"),
    }


# kütüphane sayfası için pdf listesi
def sourceList():
    if not libraryFile.exists():
        from ingest.chunker import writeLibrary
        writeLibrary(loadChunks())

    items = json.loads(libraryFile.read_text(encoding="utf-8"))

    # her pdf'in kaç parçası var
    if not passages:
        for c in loadChunks():
            docId = c.get("doc_id")
            if docId in passages:
                passages[docId] = passages[docId] + 1
            else:
                passages[docId] = 1

    for d in items:
        d["region"] = regionOf(d["doc_id"])
        d["passages"] = passages.get(d["doc_id"], d.get("passages", 0))
    return items


@app.get("/api/sources")
def sourcesApi():
    return jsonify(sourceList())


# pdf'in ilk sayfasından kapak resmi
@app.get("/cover/<docId>.png")
def cover(docId):
    doc = None
    for d in sourceList():
        if d["doc_id"] == docId:
            doc = d
            break

    if not doc or not doc["file"]:
        return "", 404

    target = coverDir / f"{docId}.png"
    if not target.exists():
        import fitz
        coverDir.mkdir(parents=True, exist_ok=True)
        with fitz.open(pdfDir / doc["file"]) as pdf:
            image = pdf[0].get_pixmap(matrix=fitz.Matrix(0.6, 0.6))
            image.save(target)
    return send_from_directory(coverDir, target.name, max_age=86400)


# cevaptaki numaraya tıklanınca pdf'te cümleyi boya
@app.post("/api/highlight")
def highlightApi():
    body = request.get_json(silent=True) or {}
    sentence = str(body.get("sentence") or "").strip()[:800]
    filename = Path(str(body.get("file") or "")).name
    pdfPath = pdfDir / filename

    try:
        pageFrom = int(body.get("page_start") or 1)
        pageTo = int(body.get("page_end") or pageFrom)
    except (TypeError, ValueError):
        pageFrom = 1
        pageTo = 1

    if not sentence or not filename or not pdfPath.is_file():
        return jsonify({"highlight": None, "page": pageFrom})

    try:
        model = getModel(datasets[defaultDataset]["model"])
        sourceSentences = highlight.splitSentences(body.get("text"))

        # numaranın önündeki cümle + varsa ondan önceki cümle
        answerSentences = [sentence]
        previous = str(body.get("previous") or "").strip()[:800]
        if previous:
            answerSentences.append(previous)

        threshold = body.get("threshold")
        if isinstance(threshold, (int, float)):
            threshold = float(threshold)
        else:
            threshold = None

        chosen, ranked, method = highlight.selectSentences(answerSentences, sourceSentences, model, threshold)

        # terminalde ilk 3 adayın puanı görünsün
        candidates = ranked[:3]
        print(f"[highlight] ({method}) answer: {sentence[:70]}")
        for text, score in candidates:
            print(f"[highlight]   {score:.2f}  {text[:80]}")

        if not chosen:
            print("[highlight]   -> below the threshold, only opening the page")
            return jsonify({"highlight": None, "page": pageFrom, "candidates": candidates, "method": method})

        chosenTexts = []
        for text, score in chosen:
            chosenTexts.append(text)
        highlightId, page, realPage, top = highlight.highlightPdf(pdfPath, chosenTexts, pageFrom, pageTo)
    except Exception:
        app.logger.exception("Highlight error")
        return jsonify({"highlight": None, "page": pageFrom})

    return jsonify({
        "highlight": highlightId,
        "page": page or pageFrom,
        "real_page": realPage or pageFrom,
        "top": top,
        "sentences": chosenTexts,
        "candidates": candidates,
        "method": method,
    })


@app.get("/highlighted/<highlightId>.pdf")
def highlighted(highlightId):
    body = highlight.highlightedPdf(highlightId)
    if body is None:
        return "", 404
    return Response(body, mimetype="application/pdf")


@app.get("/api/search")
def searchApi():
    question = (request.args.get("q") or "").strip()[:500]
    if not question:
        return jsonify({"error": "the q parameter is required"}), 400
    return jsonify(searchReport(question, targets=request.args.getlist("target")))


# cevap önbelleği sayfası
@app.get("/db")
def dbPage():
    return render_template("db.html", entries=cache.listEntries(),
                           dbPath=cache.cacheDb.relative_to(rootDir),
                           threshold=cache.candidateThreshold, enabled=cache.isEnabled())


@app.post("/db/delete/<int:rowId>")
def dbDelete(rowId):
    cache.deleteEntry(rowId)
    return redirect("/db")


@app.post("/db/clear")
def dbClear():
    cache.deleteEntry()
    return redirect("/db")


if __name__ == "__main__":
    from retrieval.reranker import rerankerModel
    print(f"Search model: {defaultDataset} | reranker: {rerankerModel}")
    preload()
    print("Open in the browser: http://127.0.0.1:5001")
    print("Answer cache:        http://127.0.0.1:5001/db")
    host = os.getenv("APP_HOST", "127.0.0.1")
    app.run(host=host, debug=host == "127.0.0.1", use_reloader=False, port=5001)
