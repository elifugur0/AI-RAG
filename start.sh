#!/bin/bash
# Starts the site:  bash start.sh  ->  http://127.0.0.1:5001
# (The venv's own Python is called directly, because the "python" shortcut can skip the venv.)
cd "$(dirname "$0")"
if ! curl -s http://localhost:6333/healthz > /dev/null; then
    echo "Qdrant is not running, starting it (Docker Desktop must be open)..."
    docker compose up -d || { echo "ERROR: open Docker Desktop and try again."; exit 1; }
    until curl -s http://localhost:6333/healthz > /dev/null; do sleep 1; done
fi
venv_mac/bin/python backend/app.py
