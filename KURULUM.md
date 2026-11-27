# Kurulum (Mac)

Terminalde:

    cd ~/Desktop/education-RAG
    bash kur.sh

Sonra siteyi aç:

    source venv_mac/bin/activate
    python app.py

Tarayıcıda: http://127.0.0.1:5001

Notlar
- Eski `venv` klasörü Windows'ta kurulmuş, Mac'te çalışmaz. Yeni ortam `venv_mac`.
- Qdrant artık varsayılan olarak Docker'sız çalışır, veriler `qdrant_data/` klasörüne yazılır.
  Docker'daki Qdrant'ı kullanmak istersen: `export QDRANT_MODE=docker`
- `.env` içinde geçerli bir OPENAI_API_KEY olmalı.
- Değiştirilen dosyaların orijinalleri `_yedek/` klasöründe.
