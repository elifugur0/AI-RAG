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
