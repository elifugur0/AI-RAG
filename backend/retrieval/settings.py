# arama ayarları
import os

denseTopK = 30
bm25TopK = 30
candidateCount = int(os.environ.get("RAG_CANDIDATES", 30))
finalTopK = 8
maxPerDoc = int(os.environ.get("RAG_MAX_PER_DOC", 3))
maxChunks = 12
rrfK = 60
rerankMode = os.environ.get("RAG_RERANK", "rerank")
answerStyle = "style14"
