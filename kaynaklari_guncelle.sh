#!/bin/bash
# Kaynakları günceller: data/makale_listesi.json'daki makaleleri indirir, tüm PDF'leri
# yeniden parçalar, sitenin modeliyle (bge-m3-ai-v2) Qdrant'a yükler.
# Çalıştırma (proje klasöründe, Docker Desktop açıkken):  bash kaynaklari_guncelle.sh
# Yarıda kalırsa tekrar çalıştırmak yeterli: inen PDF'ler ve işlenen belgeler atlanır.
set -e
cd "$(dirname "$0")"
PY=venv_mac/bin/python

echo "1/4 Eksik makaleler arXiv'den indiriliyor (~10 dk)..."
$PY src/kaynak_indir.py

echo "2/4 PDF'ler parçalanıyor (yeni belgeler işlenir, eskiler önbellekten gelir)..."
$PY src/kaynak_hazirla.py

echo "3/4 Qdrant kontrol ediliyor..."
if ! curl -s http://localhost:6333/healthz > /dev/null; then
    docker compose up -d || { echo "HATA: Docker Desktop'ı açıp tekrar dene."; exit 1; }
    until curl -s http://localhost:6333/healthz > /dev/null; do sleep 1; done
fi

echo "4/4 Parçalar vektöre çevrilip Qdrant'a yükleniyor (parça sayısına göre 30-60 dk)..."
$PY src/vector_db/qdrant_uploader.py kaynak_bge_ft_v2

echo ""
echo "Bitti. Siteyi başlatmak için: bash baslat.sh"
echo "Arkadaşların klonlayınca yeni PDF'leri alsın diye: zip -r release/kaynak_pdfler.zip data/pdfs"
echo "  (data klasörünün içinden: cd data && zip -r ../release/kaynak_pdfler.zip pdfs)"
echo "  ve GitHub Release models-v1'deki kaynak_pdfler.zip'i bununla değiştir."
