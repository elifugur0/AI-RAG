#!/bin/bash
# One-time setup on a Mac:  bash setup.sh
# Docker Desktop must be installed and running first: https://www.docker.com/products/docker-desktop/
set -e
cd "$(dirname "$0")"

echo "1/6 Checking Docker..."
if ! docker info > /dev/null 2>&1; then
    echo "ERROR: Docker is not running. Open Docker Desktop and try again."
    exit 1
fi

echo "2/6 Starting Qdrant (the image is downloaded the first time)..."
docker compose up -d
until curl -s http://localhost:6333/healthz > /dev/null; do sleep 1; done

echo "3/6 Preparing the virtual environment (venv_mac)..."
[ -d venv_mac ] || python3 -m venv venv_mac
source venv_mac/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q

if ! ls data/pdfs/*.pdf > /dev/null 2>&1; then
    echo "    Downloading the source PDFs from the GitHub Release..."
    mkdir -p data
    curl -fL --progress-bar -o data/kaynak_pdfler.zip \
        "https://github.com/elifugur0/AI-RAG/releases/download/models-v1/kaynak_pdfler.zip"
    unzip -q -o data/kaynak_pdfler.zip -d data && rm data/kaynak_pdfler.zip
fi
echo "    Downloading listed papers that are not in the Release zip from arXiv..."
python backend/ingest/download.py || echo "    WARNING: some papers could not be downloaded; finish later with: bash update.sh"

echo "4/6 Splitting the PDFs into chunks (data/pdfs -> data/chunks/chunks.json)..."
python backend/ingest/chunker.py

echo "5/6 Downloading the fine-tuned model the site uses (bge-m3-ai-v2, ~1.1 GB)..."
bash models.sh bge-m3-ai-v2

echo "6/6 Embedding the chunks and uploading them to Qdrant (30-60 min)..."
python backend/ingest/indexer.py

echo ""
echo "Setup done."
echo "Qdrant panel:  http://localhost:6333/dashboard"
echo "Other models (for comparison): bash models.sh  +  python backend/ingest/indexer.py bge bge_ft bge_ft_full"
echo "Start the site: bash start.sh  ->  http://127.0.0.1:5001"
