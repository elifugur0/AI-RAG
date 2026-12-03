# Kurulum (Mac)

Önce Docker Desktop'ı kur ve aç: https://www.docker.com/products/docker-desktop/
(Apple Silicon Mac için "Mac with Apple chip" sürümü.)

Sonra terminalde:

    cd ~/Desktop/education-RAG
    bash kur.sh

Sonra siteyi aç:

    source venv_mac/bin/activate
    python app.py

Tarayıcıda: http://127.0.0.1:5001

Notlar
- Eski `venv` klasörü Windows'ta kurulmuş, Mac'te çalışmaz. Yeni ortam `venv_mac`.
- Qdrant Docker'da çalışır (`docker-compose.yml`), veriler `qdrant_storage/` klasöründe durur.
  Bilgisayar yeniden açılınca Docker Desktop açıksa Qdrant kendiliğinden başlar.
  Elle: `docker compose up -d` (başlat), `docker compose down` (durdur).
- Qdrant paneli: http://localhost:6333/dashboard (koleksiyonları ve parçaları buradan görebilirsin)
- Docker'sız çalıştırmak istersen: `export QDRANT_MODE=yerel` (veriler `qdrant_data/` klasörüne yazılır)
- `.env` içinde geçerli bir OPENAI_API_KEY olmalı.
- İlk soruda reranker modeli (bge-reranker-v2-m3, ~2.3 GB) bir kez iner; ilk cevap birkaç dakika sürebilir.

## Fine-tune edilmiş modeller

Modeller ~1.1 GB olduğu için repoda değil, GitHub Release'te duruyor
(https://github.com/elifugur0/AI-RAG/releases/tag/models-v1).
`bash kur.sh` bunları kendiliğinden indirip `models/` klasörüne açar.
Sadece modelleri indirmek için: `bash modelleri_indir.sh`

| Model | Açıklama | Arama seçeneği |
|---|---|---|
| `bge-m3-ai` | Kısmi fine-tuning (Mac, son 4 katman) | `ai_kaynaklar_ft` |
| `bge-m3-ai-tam` | Tam fine-tuning (Colab T4, 24 katman) | `ai_kaynaklar_ft_tam` |
| `bge-m3-ai-v2` | Zor negatiflerle, 2 tur (Colab T4) | `ai_kaynaklar_ft_v2` |

Bir modeli kullanmak için önce onun Qdrant koleksiyonunu oluştur (~12 dk), örneğin:
`python src/vector_db/qdrant_uploader.py kaynak_bge_ft_tam`

## Kaynak PDF'ler

30 kaynak PDF de aynı Release'te `kaynak_pdfler.zip` olarak duruyor.
`data/pdfs/` boşsa `bash kur.sh` onları kendiliğinden indirip açar.
