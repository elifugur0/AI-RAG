import os
from pathlib import Path

from dotenv import load_dotenv

# proje klasörü ve dosya yolları
rootDir = Path(__file__).resolve().parents[1]
load_dotenv(rootDir / ".env", override=True)

dataDir = rootDir / "data"
pdfDir = dataDir / "pdfs"
paperList = dataDir / "papers.json"
chunksDir = dataDir / "chunks"
chunksFile = chunksDir / "chunks.json"
coverDir = dataDir / "covers"
cacheDb = dataDir / "cache.sqlite3"
queryCache = dataDir / "query_cache.json"
modelsDir = rootDir / "models"
frontendDir = rootDir / "frontend"

# openai ayarları (.env dosyasından)
openaiApiKey = os.getenv("OPENAI_API_KEY")
answerModel = os.getenv("ANSWER_MODEL", "gpt-5.6-luna")
checkModel = os.getenv("CHECK_MODEL", "gpt-5.6-luna")
queryModel = os.getenv("QUERY_MODEL", "gpt-5.6")
splitModel = os.getenv("SPLIT_MODEL", "gpt-5.6-luna")


# testlerde --no-api verilince 1 oluyor
def apiDisabled():
    return os.getenv("RAG_NO_API", "0") == "1"


def cacheEnabled():
    return os.getenv("RAG_CACHE", "1") != "0"


# qdrant docker'da çalışıyor
qdrantHost = os.getenv("QDRANT_HOST", "localhost")
qdrantPort = 6333
qdrantLocalDir = rootDir / "qdrant_data"


def qdrantSettings():
    if os.getenv("QDRANT_MODE", "docker") == "local":
        return {"path": str(qdrantLocalDir)}
    return {"host": qdrantHost, "port": qdrantPort}


# arama modelleri ve qdrant koleksiyonları
bgeM3 = "BAAI/bge-m3"
datasets = {
    "bge": {
        "collection": "ai_kaynaklar_bge",
        "model": bgeM3,
        "translate": True,
        "rerank": True,
    },
    "bge_ft": {
        "collection": "ai_kaynaklar_bge_ft",
        "model": str(modelsDir / "bge-m3-ai"),
        "translate": True,
        "rerank": True,
    },
    "bge_ft_full": {
        "collection": "ai_kaynaklar_bge_ft_tam",
        "model": str(modelsDir / "bge-m3-ai-tam"),
        "translate": True,
        "rerank": True,
    },
    "bge_ft_v2": {
        "collection": "ai_kaynaklar_bge_ft_v2",
        "model": str(modelsDir / "bge-m3-ai-v2"),
        "translate": False,
        "rerank": True,
    },
    "bge_ft_v3": {
        "collection": "ai_kaynaklar_bge_ft_v3",
        "model": str(modelsDir / "bge-m3-ai-v3"),
        "translate": False,
        "rerank": True,
    },
}
defaultDataset = os.environ.get("RAG_DATASET", "bge_ft_v3")
