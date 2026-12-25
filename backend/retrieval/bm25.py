import json
import re

from rank_bm25 import BM25Okapi

from config import chunksFile
from embedding.qdrant import chunkId

stemLength = 5

stopwords = {
    "ve", "veya", "ile", "ya", "da", "de", "ki", "mi", "mu", "bu", "su", "o",
    "bir", "her", "ne", "kac", "hangi", "nasil", "kim", "icin", "gibi", "olarak",
    "olan", "ise", "ancak", "daha", "en", "sonra", "once", "kadar", "gore",
    "nedir", "neden", "nelerdir",
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "by",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "as", "at", "from", "we", "our", "can", "how", "what", "why", "which",
    "do", "does", "not", "than", "such", "into", "also", "has", "have", "they",
}

turkishChars = set("çğöşü")

suffixes = ("izations", "ization", "ational", "ations", "ation", "ments", "ment",
            "ities", "ity", "ings", "ing", "ers", "er", "ies", "ed", "es", "ly", "s")

bm25Index = None


# türkçe İ ve I harflerine dikkat ederek küçült
def lowercase(text):
    text = text.replace("İ", "i")
    text = text.replace("I", "ı")
    text = text.lower()
    text = text.replace("i̇", "i")

    text = text.replace("ı", "i")
    text = text.replace("â", "a")
    text = text.replace("î", "i")
    text = text.replace("û", "u")
    return text


# ingilizce kelimenin sonundaki eki at (training -> train)
def englishStem(word):
    for suffix in suffixes:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[:-len(suffix)]
            if suffix == "ies":
                word = word + "y"
            break
    return word


def tokenize(text):
    tokens = []
    for word in re.findall(r"[a-zçğöşü0-9]+", lowercase(text)):
        if word in stopwords:
            continue
        if len(word) < 2 and not word.isdigit():
            continue

        if word.isdigit():
            tokens.append(word)
        elif turkishChars & set(word):
            # türkçe kelimenin ilk 5 harfi kök gibi kullanılıyor
            tokens.append(word[:stemLength])
        else:
            tokens.append(englishStem(word))
    return tokens


def loadChunks(path=chunksFile):
    with open(path, encoding="utf-8") as f:
        chunks = json.load(f)
    # şekil açıklamalarını da parçalara ekle
    figuresFile = path.with_name("figures.json")
    if path == chunksFile and figuresFile.exists():
        chunks = chunks + json.loads(figuresFile.read_text(encoding="utf-8"))
    return chunks


def getIndex():
    global bm25Index
    if bm25Index is None:
        chunks = loadChunks()
        tokenLists = []
        for c in chunks:
            tokenLists.append(tokenize(c.get("text", "")))
        bm25Index = (chunks, BM25Okapi(tokenLists))
    return bm25Index


def bm25Search(question, topK=30):
    chunks, index = getIndex()
    scores = index.get_scores(tokenize(question))

    def scoreOf(i):
        return scores[i]

    best = sorted(range(len(scores)), key=scoreOf, reverse=True)
    best = best[:topK]

    results = []
    rank = 0
    for i in best:
        rank = rank + 1
        results.append({"id": chunkId(chunks[i]), "rank": rank, "score": float(scores[i]), "payload": chunks[i]})
    return results
