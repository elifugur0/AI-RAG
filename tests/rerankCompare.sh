#!/bin/bash
# reranker karşılaştırması: sadece dense, hibrit (dense + bm25), hibrit + reranker
# sadece arama yapılır, gpt'ye gidilmez, kredi harcanmaz
cd "$(dirname "$0")/.."

if ! curl -s http://localhost:6333/healthz > /dev/null; then
    echo "Qdrant is not running, starting it (Docker Desktop must be open)..."
    docker compose up -d || { echo "ERROR: open Docker Desktop and try again."; exit 1; }
    until curl -s http://localhost:6333/healthz > /dev/null; do sleep 1; done
fi

for file in questions_100; do
    venv_mac/bin/python tests/eval.py "karsilastirma_dense_${file#questions_}" --file "tests/$file.json" --no-api --rerank=dense
    venv_mac/bin/python tests/eval.py "karsilastirma_hibrit_${file#questions_}" --file "tests/$file.json" --no-api --rerank=none
    venv_mac/bin/python tests/eval.py "karsilastirma_reranker_${file#questions_}" --file "tests/$file.json" --no-api --rerank=rerank
done

echo ""
echo "All done."
