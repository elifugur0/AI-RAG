#!/bin/bash
# Updates the sources: downloads the papers in data/papers.json, splits all PDFs again and
# uploads them to Qdrant with the site's model (bge-m3-ai-v2).
# Run in the project folder with Docker Desktop open:  bash update.sh
# If it stops halfway, run it again: downloaded PDFs and processed documents are skipped.
set -e
cd "$(dirname "$0")"
PY=venv_mac/bin/python

echo "1/4 Downloading missing papers from arXiv (~10 min)..."
$PY backend/ingest/download.py

echo "2/4 Splitting the PDFs (new documents are processed, old ones come from the cache)..."
$PY backend/ingest/chunker.py

echo "3/4 Checking Qdrant..."
if ! curl -s http://localhost:6333/healthz > /dev/null; then
    docker compose up -d || { echo "ERROR: open Docker Desktop and try again."; exit 1; }
    until curl -s http://localhost:6333/healthz > /dev/null; do sleep 1; done
fi

echo "4/4 Embedding the chunks and uploading them to Qdrant (skipped if nothing changed)..."
$PY backend/ingest/indexer.py

echo ""
echo "Done. Start the site with: bash start.sh"
echo "So teammates get the new PDFs when they clone: cd data && zip -r ../release/kaynak_pdfler.zip pdfs"
echo "  and replace kaynak_pdfler.zip in the GitHub Release models-v1 with it."
