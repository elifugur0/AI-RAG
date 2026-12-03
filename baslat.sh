#!/bin/bash
# Siteyi başlatır: bash baslat.sh  ->  http://127.0.0.1:5001
# (Terminaldeki "python" kısayolu sanal ortamı atlayabildiği için venv'in Python'u doğrudan çağrılır.)
cd "$(dirname "$0")"
if ! curl -s http://localhost:6333/healthz > /dev/null; then
    echo "Qdrant çalışmıyor, başlatılıyor (Docker Desktop açık olmalı)..."
    docker compose up -d || { echo "HATA: Docker Desktop'ı açıp tekrar dene."; exit 1; }
    until curl -s http://localhost:6333/healthz > /dev/null; do sleep 1; done
fi
venv_mac/bin/python app.py
