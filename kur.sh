#!/bin/bash
# Mac kurulumu: tek seferlik. Çalıştırma: bash kur.sh
# Önce Docker Desktop kurulu ve açık olmalı: https://www.docker.com/products/docker-desktop/
set -e
cd "$(dirname "$0")"

echo "1/6 Docker kontrol ediliyor..."
if ! docker info > /dev/null 2>&1; then
    echo "HATA: Docker çalışmıyor. Docker Desktop'ı açıp tekrar dene."
    exit 1
fi

echo "2/6 Qdrant başlatılıyor (ilk seferde imaj iner)..."
docker compose up -d
until curl -s http://localhost:6333/healthz > /dev/null; do sleep 1; done

echo "3/6 Sanal ortam (venv_mac) hazırlanıyor..."
[ -d venv_mac ] || python3 -m venv venv_mac
source venv_mac/bin/activate
pip install --upgrade pip -q
pip install -r requirements.txt -q

if ! ls data/pdfs/*.pdf > /dev/null 2>&1; then
    echo "    Kaynak PDF'ler GitHub Release'ten indiriliyor (~70 MB)..."
    mkdir -p data
    curl -fL --progress-bar -o data/kaynak_pdfler.zip \
        "https://github.com/elifugur0/AI-RAG/releases/download/models-v1/kaynak_pdfler.zip"
    unzip -q -o data/kaynak_pdfler.zip -d data && rm data/kaynak_pdfler.zip
fi
echo "4/6 PDF'ler parçalanıyor (data/pdfs -> data/chunks/kaynak_chunks.json)..."
python src/kaynak_hazirla.py

echo "5/6 Parçalar vektöre çevrilip Qdrant'a yükleniyor (ilk seferde bge-m3 modeli iner, ~2.3 GB)..."
python src/vector_db/qdrant_uploader.py kaynak_bge

echo "6/6 Fine-tune edilmiş modeller GitHub Release'ten indiriliyor (her biri ~1.1 GB)..."
bash modelleri_indir.sh

echo ""
echo "Kurulum bitti."
echo "Qdrant paneli:  http://localhost:6333/dashboard"
echo "Fine-tune modelin koleksiyonu: python src/vector_db/qdrant_uploader.py kaynak_bge_ft_tam  (~12 dk)"
echo "Site için:      source venv_mac/bin/activate && python app.py  ->  http://127.0.0.1:5001"
