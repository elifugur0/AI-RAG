#!/bin/bash
# Downloads the fine-tuned bge-m3 models from the GitHub Release into models/.
# The models are bigger than GitHub's 100 MB file limit, so they live in the Release, not in the repo.
# Usage: bash models.sh                 (all)
#        bash models.sh bge-m3-ai-tam   (one model)
set -e
cd "$(dirname "$0")"
REPO="elifugur0/AI-RAG"
TAG="models-v1"
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=(bge-m3-ai bge-m3-ai-tam bge-m3-ai-v2)
mkdir -p models
for name in "${MODELS[@]}"; do
    if [ -f "models/$name/config.json" ]; then
        echo "  $name already there, skipping."
        continue
    fi
    url="https://github.com/$REPO/releases/download/$TAG/$name.zip"
    echo "  downloading $name..."
    if curl -fL --progress-bar -o "models/$name.zip" "$url"; then
        unzip -q -o "models/$name.zip" -d models && rm "models/$name.zip"
        echo "  $name ready."
    else
        rm -f "models/$name.zip"
        echo "  WARNING: $name not found in the Release ($url), skipping."
    fi
done
