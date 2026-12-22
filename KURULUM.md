# Kurulum (Mac)

Önce Docker Desktop'ı kur ve aç: https://www.docker.com/products/docker-desktop/
(Apple Silicon Mac için "Mac with Apple chip" sürümü.)

Sonra terminalde:

    cd ~/Desktop/AI-RAG
    cp .env.example .env      # .env içine OPENAI_API_KEY yaz
    bash setup.sh

Sonra siteyi aç:

    bash start.sh

Tarayıcıda: http://127.0.0.1:5001

Notlar
- Eski `venv` klasörü Windows'ta kurulmuş, Mac'te çalışmaz. Yeni ortam `venv_mac`.
- Qdrant Docker'da çalışır (`docker-compose.yml`), veriler `qdrant_storage/` klasöründe durur.
  Bilgisayar yeniden açılınca Docker Desktop açıksa Qdrant kendiliğinden başlar.
  Elle: `docker compose up -d` (başlat), `docker compose down` (durdur).
- Qdrant paneli: http://localhost:6333/dashboard (koleksiyonları ve parçaları buradan görebilirsin)
- Bağlantıyı kontrol etmek için: `venv_mac/bin/python backend/embedding/qdrant.py`
- Docker'sız çalıştırmak istersen: `export QDRANT_MODE=local` (veriler `qdrant_data/` klasörüne yazılır)
- `.env` içinde geçerli bir OPENAI_API_KEY olmalı.
- İlk soruda reranker modeli (jinaai/jina-reranker-v3.5) bir kez iner; ilk cevap birkaç dakika sürebilir.

## Fine-tune edilmiş modeller

Modeller ~1.1 GB olduğu için repoda değil, GitHub Release'te duruyor
(https://github.com/elifugur0/AI-RAG/releases/tag/models-v1).
`bash setup.sh` sitenin kullandığı modeli kendiliğinden indirip `models/` klasörüne açar.
Hepsini indirmek için: `bash models.sh`

| Model | Açıklama | Arama seçeneği (`backend/config.py`) |
|---|---|---|
| `bge-m3-ai` | Kısmi fine-tuning (Mac, son 4 katman) | `bge_ft` |
| `bge-m3-ai-tam` | Tam fine-tuning (Colab T4, 24 katman) | `bge_ft_full` |
| `bge-m3-ai-v2` | Zor negatiflerle, 2 tur (Colab T4) — 11 Aralık 2026'ya kadar sitenin kullandığı model | `bge_ft_v2` |
| `bge-m3-ai-v3` | Zor negatiflerle, 204 kaynağın tamamıyla (Kaggle) — **sitenin şu an kullandığı model** | `bge_ft_v3` (varsayılan) |
| `bge-reranker-ai-v1` | Kendi verimizle fine-tune edilen reranker — denendi, site bunun yerine jina-reranker-v3.5 kullanıyor | — |

Bir modeli kullanmak için önce onun Qdrant koleksiyonunu oluştur (30-60 dk), örneğin:
`venv_mac/bin/python backend/ingest/indexer.py bge_ft_full`

## Kaynak PDF'ler

Kaynak PDF'ler aynı Release'te `kaynak_pdfler.zip` olarak duruyor.
`data/pdfs/` boşsa `bash setup.sh` onları kendiliğinden indirip açar; zip'te olmayan makaleler arXiv'den iner.

## Uygulamayı Docker ile çalıştırma (isteğe bağlı)

Önce `bash setup.sh` çalışmış olmalı (PDF, model ve veriler hazır).

- İlk kurulum: `bash dockerStart.sh`
- Açma: `docker compose --profile app up -d`
- Kapatma: `docker compose --profile app stop`
- Adres: http://127.0.0.1:5001 (`start.sh` ile aynı anda çalışmaz)

macOS'ta Docker ekran kartını kullanamadığı için cevaplar yavaş gelir. Mac'te `bash start.sh` kullan.
