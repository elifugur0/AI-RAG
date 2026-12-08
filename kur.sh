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
echo "    Listede olup Release zip'inde olmayan makaleler arXiv'den indiriliyor..."
python src/kaynak_indir.py || echo "    UYARI: bazı makaleler indirilemedi; sonra bash kaynaklari_guncelle.sh ile tamamlanabilir."
echo "4/6 PDF'ler parçalanıyor (data/pdfs -> data/chunks/kaynak_chunks.json)..."
python src/kaynak_hazirla.py

echo "5/6 Sitenin kullandığı fine-tune model (bge-m3-ai-v2) GitHub Release'ten indiriliyor (~1.1 GB)..."
bash modelleri_indir.sh bge-m3-ai-v2

echo "6/6 Parçalar v2 modeliyle vektöre çevrilip Qdrant'a yükleniyor (kaynak sayısına göre 30-60 dk)..."
python src/vector_db/qdrant_uploader.py kaynak_bge_ft_v2


echo ""
echo "Kurulum bitti."
echo "Qdrant paneli:  http://localhost:6333/dashboard"
echo "Diğer modeller (karşılaştırma için): bash modelleri_indir.sh  +  python src/vector_db/qdrant_uploader.py kaynak_bge / kaynak_bge_ft / kaynak_bge_ft_tam"
echo "Site için:      venv_mac/bin/python app.py  ->  http://127.0.0.1:5001"
