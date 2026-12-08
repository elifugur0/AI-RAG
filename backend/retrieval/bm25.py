"""
Keyword search (BM25) with Turkish + English tokenization.

The sources are English, questions can be Turkish or English, so both languages
go through the same tokenizer:

1) Lowercasing: Turkish letters are lowercased correctly (İ->i, I->ı), then ı -> i,
   so the English word "Input" becomes "input", not "ınput". The same rule runs on
   questions and chunks, so Turkish words still match each other.
2) Stopwords: very common words of both languages (ve, ile, the, of, is ...) are dropped.
3) Stemming:
   - words with Turkish letters (ç, ğ, ö, ş, ü): first 5 letters
     ("öğrenme" and "öğrenmesi" -> "ogren")
   - other (mostly English) words: common suffixes are removed
     ("models" -> "model", "training" -> "train", "embeddings" -> "embedd")
"""
import json
import re

from rank_bm25 import BM25Okapi

from config import CHUNKS_FILE

STEM_LENGTH = 5

STOPWORDS = {
    # Turkish
    "ve", "veya", "ile", "ya", "da", "de", "ki", "mi", "mu", "bu", "su", "o",
    "bir", "her", "ne", "kac", "hangi", "nasil", "kim", "icin", "gibi", "olarak",
    "olan", "ise", "ancak", "daha", "en", "sonra", "once", "kadar", "gore",
    "nedir", "neden", "nelerdir",
    # English
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "by",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "as", "at", "from", "we", "our", "can", "how", "what", "why", "which",
    "do", "does", "not", "than", "such", "into", "also", "has", "have", "they",
}

TURKISH_CHARS = set("çğöşü")

# longest first: the longest matching suffix is removed
SUFFIXES = ("izations", "ization", "ational", "ations", "ation", "ments", "ment",
            "ities", "ity", "ings", "ing", "ers", "er", "ies", "ed", "es", "ly", "s")


def lowercase(text):
    text = text.replace("İ", "i").replace("I", "ı").lower().replace("i̇", "i")
    for a, b in (("ı", "i"), ("â", "a"), ("î", "i"), ("û", "u")):
        text = text.replace(a, b)
    return text


def english_stem(word):
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            if suffix == "ies":
                word += "y"
            break
    return word


def tokenize(text):
    tokens = []
    for word in re.findall(r"[a-zçğöşü0-9]+", lowercase(text)):
        if word in STOPWORDS or len(word) < 2 and not word.isdigit():
            continue
        if word.isdigit():
            tokens.append(word)
        elif TURKISH_CHARS & set(word):
            tokens.append(word[:STEM_LENGTH])
        else:
            tokens.append(english_stem(word))
    return tokens


# ---- Index ----
_index = None   # (chunks, BM25Okapi), built once per process


def load_chunks(path=CHUNKS_FILE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def get_index():
    """Chunks and their BM25 index. Point ids in Qdrant are chunk positions + 1."""
    global _index
    if _index is None:
        chunks = load_chunks()
        _index = (chunks, BM25Okapi([tokenize(c.get("text", "")) for c in chunks]))
    return _index


def bm25_search(question, top_k=30):
    chunks, index = get_index()
    scores = index.get_scores(tokenize(question))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [{"id": i + 1, "rank": rank, "score": float(scores[i]), "payload": chunks[i]}
            for rank, i in enumerate(best, start=1)]
