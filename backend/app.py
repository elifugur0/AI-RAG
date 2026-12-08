"""
Web server (Flask).

Run from the project folder (venv active):
    python backend/app.py        or simply:  bash start.sh
Open in the browser:  http://127.0.0.1:5001

Pages and API:
    /                        chat page (frontend/templates/index.html, plain HTML + JavaScript)
    /db                      answer cache table (view and delete entries)
    POST /api/ask            question -> answer, sources and search steps (JSON)
    POST /api/highlight      finds the source sentence behind an answer sentence, marks it in the PDF
    GET  /api/sources        list of source documents (library)
    GET  /api/search         search diagnostics without GPT (development only)
    /static/pdfs/<file>      the source PDFs themselves
    /cover/<doc_id>.png      small first-page thumbnail of a PDF
    /highlighted/<id>.pdf    a PDF with the highlighted sentence
"""
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from flask import Flask, Response, jsonify, redirect, render_template, request, send_from_directory

from config import COVER_DIR, DATASETS, DEFAULT_DATASET, FRONTEND_DIR, PDF_DIR, ROOT
from embedding.model import get_model
from generation import highlight
from retrieval import cache
from retrieval.bm25 import load_chunks
from retrieval.pipeline import ask_question, preload, search_report

app = Flask(__name__, template_folder=str(FRONTEND_DIR / "templates"),
            static_folder=str(FRONTEND_DIR / "static"))

# Source fields the page needs (scores etc. are left out)
SOURCE_FIELDS = ("doc_id", "source_name", "source_type", "file", "section", "section_id",
                 "page_start", "page_end", "part", "part_count", "text", "cited")
LIBRARY_FILE = FRONTEND_DIR / "static" / "sources.json"


@app.get("/")
def home():
    # sent as is, not through Jinja (so the JavaScript on the page is never touched)
    return send_from_directory(FRONTEND_DIR / "templates", "index.html")


@app.post("/api/ask")
def ask():
    body = request.get_json(silent=True) or {}
    question = str(body.get("question") or "").strip()
    if not question:
        return jsonify({"error": "The question is empty. Write a question and send it again."}), 400
    if len(question) > 1000:
        return jsonify({"error": "The question is too long. Use at most 1000 characters."}), 400

    # chat context: the last 2 question-answer turns (sent by the page)
    history = body.get("history") or []
    history = [h for h in history[-2:] if isinstance(h, dict)] if isinstance(history, list) else []

    try:
        result = ask_question(question, DEFAULT_DATASET, history)
    except Exception as error:   # a GPT/Qdrant error must not crash the page
        app.logger.exception("Error while answering")
        return jsonify({"error": f"Could not produce an answer ({type(error).__name__})"}), 500

    sources = [{k: s.get(k) for k in SOURCE_FIELDS} for s in result.get("sources", [])]
    return jsonify({
        "answerable": result.get("answerable", False),
        "answer": result.get("answer", ""),
        "reason": result.get("reason", ""),
        "sources": sources,
        "citation_count": result.get("citation_count", 0),
        "chunks_checked": result.get("chunks_checked", len(sources)),
        "retrieved_labels": result.get("retrieved_labels", []),
        "search_query": result.get("search_query"),
        "full_question": result.get("full_question"),
        "cache": result.get("cache"),   # filled when the answer came from the cache
    })


def source_list():
    """The library list. Written by the chunker; rebuilt here only if the file is missing."""
    if not LIBRARY_FILE.exists():
        from ingest.chunker import write_library
        write_library(load_chunks())
    return json.loads(LIBRARY_FILE.read_text(encoding="utf-8"))


@app.get("/api/sources")
def sources_api():
    return jsonify(source_list())


@app.get("/cover/<doc_id>.png")
def cover(doc_id):
    """Turns the first page of the PDF into a small PNG once and keeps it in data/covers."""
    doc = next((d for d in source_list() if d["doc_id"] == doc_id), None)
    if not doc or not doc["file"]:
        return "", 404
    target = COVER_DIR / f"{doc_id}.png"
    if not target.exists():
        import fitz   # pymupdf
        COVER_DIR.mkdir(parents=True, exist_ok=True)
        with fitz.open(PDF_DIR / doc["file"]) as pdf:
            pdf[0].get_pixmap(matrix=fitz.Matrix(0.6, 0.6)).save(target)
    return send_from_directory(COVER_DIR, target.name, max_age=86400)


@app.post("/api/highlight")
def highlight_api():
    """Finds where an answer sentence comes from in the source and marks it in the PDF."""
    body = request.get_json(silent=True) or {}
    sentence = str(body.get("sentence") or "").strip()[:800]
    filename = Path(str(body.get("file") or "")).name   # file name only (no leaving the folder)
    pdf_path = PDF_DIR / filename
    try:
        page_from = int(body.get("page_start") or 1)
        page_to = int(body.get("page_end") or page_from)
    except (TypeError, ValueError):
        page_from = page_to = 1
    if not sentence or not filename or not pdf_path.is_file():
        return jsonify({"highlight": None, "page": page_from})
    try:
        model = get_model(DATASETS[DEFAULT_DATASET]["model"])
        source_sentences = highlight.split_sentences(body.get("text"))
        previous = str(body.get("previous") or "").strip()[:800]
        answer_sentences = [sentence] + ([previous] if previous else [])
        threshold = body.get("threshold")   # for experiments: a threshold sent with the request
        threshold = float(threshold) if isinstance(threshold, (int, float)) else None
        chosen, ranked, method = highlight.select_sentences(answer_sentences, source_sentences, model, threshold)
        candidates = ranked[:3]   # shown in the terminal and the reply, to tune the threshold
        print(f"[highlight] ({method}) answer: {sentence[:70]}")
        for text, score in candidates:
            print(f"[highlight]   {score:.2f}  {text[:80]}")
        if not chosen:
            print("[highlight]   -> below the threshold, only opening the page")
            return jsonify({"highlight": None, "page": page_from, "candidates": candidates, "method": method})
        highlight_id, page, real_page = highlight.highlight_pdf(pdf_path, [t for t, _ in chosen], page_from, page_to)
    except Exception:
        app.logger.exception("Highlight error")
        return jsonify({"highlight": None, "page": page_from})
    return jsonify({"highlight": highlight_id, "page": page or page_from, "real_page": real_page or page_from,
                    "sentences": [t for t, _ in chosen], "candidates": candidates, "method": method})


@app.get("/highlighted/<highlight_id>.pdf")
def highlighted(highlight_id):
    body = highlight.highlighted_pdf(highlight_id)
    if body is None:
        return "", 404
    return Response(body, mimetype="application/pdf")


@app.get("/api/search")
def search_api():
    """Search diagnostics without GPT: /api/search?q=...&target=Weight Decay&target=Dropout"""
    question = (request.args.get("q") or "").strip()[:500]
    if not question:
        return jsonify({"error": "the q parameter is required"}), 400
    return jsonify(search_report(question, targets=request.args.getlist("target")))


@app.get("/db")
def db_page():
    return render_template("db.html", entries=cache.list_entries(),
                           db_path=cache.CACHE_DB.relative_to(ROOT),
                           threshold=cache.CANDIDATE_THRESHOLD, enabled=cache.is_enabled())


@app.post("/db/delete/<int:row_id>")
def db_delete(row_id):
    cache.delete_entry(row_id)
    return redirect("/db")


@app.post("/db/clear")
def db_clear():
    cache.delete_entry()
    return redirect("/db")


if __name__ == "__main__":
    print(f"Search model: {DEFAULT_DATASET}")
    preload()   # load the embedding model now, so the first question is fast
    print("Open in the browser: http://127.0.0.1:5001")
    print("Answer cache:        http://127.0.0.1:5001/db")
    # port 5000 is used by AirPlay on Macs, hence 5001
    app.run(debug=True, use_reloader=False, port=5001)
