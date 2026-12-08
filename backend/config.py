"""
Shared paths and settings for the whole backend.

Every module imports its paths from here, so moving a folder means changing
one line instead of twenty.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

# ---- Folders and files ----
DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
PAPER_LIST = DATA_DIR / "papers.json"          # arXiv papers added on top of the books
CHUNKS_DIR = DATA_DIR / "chunks"
CHUNKS_FILE = CHUNKS_DIR / "chunks.json"        # every chunk that goes to Qdrant and BM25
COVER_DIR = DATA_DIR / "covers"                 # first-page thumbnails for the library
CACHE_DB = DATA_DIR / "cache.sqlite3"           # answer cache (/db page)
QUERY_CACHE = DATA_DIR / "query_cache.json"     # GPT query rewrites, saved so tests are free
MODELS_DIR = ROOT / "models"
FRONTEND_DIR = ROOT / "frontend"

# ---- OpenAI ----
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ANSWER_MODEL = os.getenv("ANSWER_MODEL", "gpt-5.6-luna")   # writes the answer
CHECK_MODEL = os.getenv("CHECK_MODEL", "gpt-5.6-luna")     # "can the sources answer this?"
QUERY_MODEL = os.getenv("QUERY_MODEL", "gpt-5.6")          # follow-up completion, translation
SPLIT_MODEL = os.getenv("SPLIT_MODEL", "gpt-5.6-luna")     # multi-part question splitting


def api_disabled():
    """RAG_NO_API=1: never call OpenAI (free tests; only cached rewrites are used)."""
    return os.getenv("RAG_NO_API", "0") == "1"


def cache_enabled():
    """RAG_CACHE=0 turns the answer cache off."""
    return os.getenv("RAG_CACHE", "1") != "0"


# ---- Qdrant ----
QDRANT_HOST = "localhost"
QDRANT_PORT = 6333
QDRANT_LOCAL_DIR = ROOT / "qdrant_data"   # used only with QDRANT_MODE=local (no Docker)


def qdrant_settings():
    if os.getenv("QDRANT_MODE", "docker") == "local":
        return {"path": str(QDRANT_LOCAL_DIR)}
    return {"host": QDRANT_HOST, "port": QDRANT_PORT}


# ---- Search models ----
# All models search the same chunks; each one has its own Qdrant collection because the
# vectors differ. Collection names are kept from the first version so nothing has to be
# re-uploaded. "translate": rewrite the question into English search terms with GPT first.
BGE_M3 = "BAAI/bge-m3"
DATASETS = {
    "bge": {            # off-the-shelf bge-m3
        "collection": "ai_kaynaklar_bge",
        "model": BGE_M3,
        "translate": True,
        "rerank": True,
    },
    "bge_ft": {         # partial fine-tuning on a Mac (last 4 of 24 layers)
        "collection": "ai_kaynaklar_bge_ft",
        "model": str(MODELS_DIR / "bge-m3-ai"),
        "translate": True,
        "rerank": True,
    },
    "bge_ft_full": {    # full fine-tuning on Colab (24 of 24 layers)
        "collection": "ai_kaynaklar_bge_ft_tam",
        "model": str(MODELS_DIR / "bge-m3-ai-tam"),
        "translate": True,
        "rerank": True,
    },
    "bge_ft_v2": {      # full fine-tuning with hard negatives, 2 epochs: the model the site uses
        "collection": "ai_kaynaklar_bge_ft_v2",
        "model": str(MODELS_DIR / "bge-m3-ai-v2"),
        "translate": False,   # matches Turkish questions to English text directly
        "rerank": True,
    },
}
DEFAULT_DATASET = "bge_ft_v2"   # 3 Dec 2026: best without translation (Hit@8 97%, MRR 0.631)
