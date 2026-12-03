#!/bin/bash
# Fine-tune edilmiş bge-m3 modellerini GitHub Release'ten indirip models/ altına açar.
# Modeller GitHub'ın 100 MB dosya sınırını aştığı için repoda değil, Release'te duruyor.
# Çalıştırma: bash modelleri_indir.sh            (hepsi)
#             bash modelleri_indir.sh bge-m3-ai-tam  (tek model)
set -e
cd "$(dirname "$0")"
REPO="elifugur0/AI-RAG"
ETIKET="models-v1"
MODELLER=("$@")
[ ${#MODELLER[@]} -eq 0 ] && MODELLER=(bge-m3-ai bge-m3-ai-tam bge-m3-ai-v2)
mkdir -p models
for ad in "${MODELLER[@]}"; do
    if [ -f "models/$ad/config.json" ]; then
        echo "  $ad zaten var, atlanıyor."
        continue
    fi
    url="https://github.com/$REPO/releases/download/$ETIKET/$ad.zip"
    echo "  $ad indiriliyor..."
    if curl -fL --progress-bar -o "models/$ad.zip" "$url"; then
        unzip -q -o "models/$ad.zip" -d models && rm "models/$ad.zip"
        echo "  $ad hazır."
    else
        rm -f "models/$ad.zip"
        echo "  UYARI: $ad Release'te bulunamadı ($url), atlanıyor."
    fi
done
