#!/bin/bash
# Mac kurulumu: tek seferlik. Çalıştırma: bash kur.sh
set -e
cd "$(dirname "$0")"

echo "1/4 Sanal ortam (venv_mac) hazırlanıyor..."
[ -d venv_mac ] || python3 -m venv venv_mac
source venv_mac/bin/activate

echo "2/4 Paketler kuruluyor (birkaç dakika sürebilir)..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

echo "3/4 Qdrant koleksiyonları oluşturuluyor..."
python src/vector_db/qdrant_manager.py

echo "4/4 Mevzuat parçaları vektöre çevrilip yükleniyor (ilk seferde bge-m3 modeli iner, ~2.3 GB)..."
python src/vector_db/qdrant_uploader.py mevzuat_bge

echo ""
echo "Kurulum bitti."
echo "Site için:      source venv_mac/bin/activate && python app.py  ->  http://127.0.0.1:5001"
