#!/bin/bash
# rapor için son sistem testleri (276 kaynak)
# 1) 100 soru tam sistem: gpt dahil, süre + ret + atıf ölçülür (önbellek kapalı)
# 2) 77 ve 32 soru: site yolu, gpt'siz
cd "$(dirname "$0")/.."

if ! curl -s http://localhost:6333/healthz > /dev/null; then
    echo "Qdrant is not running, starting it (Docker Desktop must be open)..."
    docker compose up -d || { echo "ERROR: open Docker Desktop and try again."; exit 1; }
    until curl -s http://localhost:6333/healthz > /dev/null; do sleep 1; done
fi

venv_mac/bin/python tests/eval.py final_100_tam --file tests/questions_100.json --site --full
venv_mac/bin/python tests/eval.py final_77_site --file tests/questions_77.json --site --no-api
venv_mac/bin/python tests/eval.py final_temel_site --file tests/questions_temel.json --site --no-api

echo ""
echo "All done."
