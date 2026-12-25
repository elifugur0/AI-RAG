# pdf'leri parçalayan ana dosya
import json
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest.sections import makeChunks, splitSections
from ingest.pdfReader import readPdf, removeNoise
from ingest.sources import sourceInfo

rootDir = Path(__file__).resolve().parents[2]

pdfDir = rootDir / "data" / "pdfs"

outDir = rootDir / "data" / "chunks"

libraryFile = rootDir / "frontend" / "static" / "sources.json"


# bu dosyalar değişirse pdfler yeniden işlenir
codeFiles = ["chunker", "sources", "pdfReader", "headings", "sections"]


def processDocument(filename):
    doc = sourceInfo(filename.stem)
    lines = readPdf(filename)
    cleanLines, bodySize = removeNoise(lines)
    sections, skipped, toc = splitSections(cleanLines, bodySize, doc["source_type"])

    # çok az bölüm çıktıysa gevşek modla tekrar dene
    pages = set()
    for s in cleanLines:
        pages.add(s["page"])
    pageCount = len(pages)
    if pageCount >= 5 and len(sections) <= max(3, pageCount // 8):
        retry = splitSections(cleanLines, bodySize, doc["source_type"], relaxed=True)
        if len(retry[0]) > len(sections):
            sections, skipped, toc = retry

    pieces = makeChunks(doc, sections)

    lengths = []
    for p in pieces:
        lengths.append(len(p["raw_text"]))
    if not lengths:
        lengths = [0]

    skippedText = dict(skipped)
    if not skippedText:
        skippedText = "-"
    summary = (f"{filename.name}: {len(pieces)} parça, {len(sections)} bölüm, "
               f"ort {int(statistics.mean(lengths))} / en uzun {max(lengths)} kr, gövde yazı {bodySize}, "
               f"atılan satır {len(lines) - len(cleanLines)}/{len(lines)}, "
               f"atlanan bölümler {skippedText}")

    report = [summary]
    for b in sections:
        report.append("    " + b["path"])
    return {"chunks": pieces, "report": report}


def main(selected=None):
    parsedDir = outDir / "parsed"
    parsedDir.mkdir(parents=True, exist_ok=True)
    codeMtime = max(Path(__file__).with_name(n + ".py").stat().st_mtime for n in codeFiles)

    paths = sorted(pdfDir.glob("*.pdf"))
    if selected:
        chosen = []
        for d in paths:
            for s in selected:
                if s in d.stem:
                    chosen.append(d)
                    break
        paths = chosen

    allChunks = []
    report = []
    for filename in paths:
        # daha önce işlendiyse ve pdf ya da kod değişmediyse kayıttan oku
        record = parsedDir / (filename.stem + ".json")
        if record.exists() and record.stat().st_mtime > max(filename.stat().st_mtime, codeMtime):
            parsed = json.loads(record.read_text(encoding="utf-8"))
        else:
            parsed = processDocument(filename)
            record.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        print(parsed["report"][0], flush=True)
        allChunks.extend(parsed["chunks"])
        report.extend(parsed["report"])

    i = 0
    for p in allChunks:
        p["chunk_id"] = i
        i = i + 1

    if selected:
        name = "chunks_test.json"
    else:
        name = "chunks.json"
    target = outDir / name

    # sadece değiştiyse yaz
    content = json.dumps(allChunks, ensure_ascii=False, indent=1)
    if not target.exists() or target.read_text(encoding="utf-8") != content:
        target.write_text(content, encoding="utf-8")

    reportName = name.replace("chunks", "report").replace(".json", ".txt")
    (outDir / reportName).write_text("\n".join(report), encoding="utf-8")
    print(f"\nToplam {len(paths)} belge, {len(allChunks)} parça: {target}")
    if not selected:
        writeLibrary(allChunks)


def libraryOrder(d):
    order = {"kitap": 0, "ders notu": 1, "makale": 2}
    return (order.get(d["type"], 3), d["year"] or 0, d["doc_id"])


# sitedeki kütüphane listesi (sources.json)
def writeLibrary(chunks):
    documents = {}
    for c in chunks:
        if c["doc_id"] not in documents:
            documents[c["doc_id"]] = {
                "doc_id": c["doc_id"], "title": c.get("source_name"), "type": c.get("source_type"),
                "author": c.get("author"), "year": c.get("year"), "file": c.get("file"),
                "pages": 0, "chapter": None}
        d = documents[c["doc_id"]]

        lastPage = c.get("page_end") or c.get("page_start") or 0
        d["pages"] = max(d["pages"], lastPage)

        topHeading = str(c.get("section") or "").split(" > ")[0].strip()
        if topHeading and d["chapter"] is None and d["type"] != "makale":
            d["chapter"] = topHeading

    items = sorted(documents.values(), key=libraryOrder)
    libraryFile.parent.mkdir(parents=True, exist_ok=True)
    libraryFile.write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Site kitaplığı güncellendi: {libraryFile} ({len(items)} kaynak)")


if __name__ == "__main__":
    selected = sys.argv[1:]
    if not selected:
        selected = None
    main(selected)
