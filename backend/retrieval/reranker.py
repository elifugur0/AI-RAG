import os
from pathlib import Path

from sentence_transformers import CrossEncoder

rerankerModel = os.environ.get("RAG_RERANKER", "jinaai/jina-reranker-v3.5")

# models klasöründe varsa oradan yükle
local = Path(__file__).resolve().parents[2] / "models" / rerankerModel
if local.is_dir():
    rerankerModel = str(local)

state = {"model": None, "failed": False}


# jina: soruyu ve tüm adayları tek seferde birlikte okuyup sıralar
class ListwiseReranker:
    def __init__(self, name):
        import torch
        from transformers import AutoModel

        dtype = getattr(torch, os.environ.get("RAG_RERANK_DTYPE", "float16"))
        self.model = AutoModel.from_pretrained(name, dtype=dtype, trust_remote_code=True)

        if torch.backends.mps.is_available():
            self.model = self.model.to("mps")
        elif torch.cuda.is_available():
            self.model = self.model.to("cuda")
        self.model.eval()

    def predict(self, pairs, **options):
        # aynı soruya ait adayları bir araya topla
        groups = {}
        for i in range(len(pairs)):
            question = pairs[i][0]
            text = pairs[i][1]
            if question not in groups:
                groups[question] = []
            groups[question].append((i, text))

        scores = [0.0] * len(pairs)
        for question, items in groups.items():
            texts = []
            for item in items:
                texts.append(item[1])

            results = self.model.rerank(question, texts)
            for r in results:
                originalIndex = items[r["index"]][0]
                scores[originalIndex] = float(r["relevance_score"])
        return scores


def getReranker():
    if state["model"] is None and not state["failed"]:
        try:
            print(f"Loading {rerankerModel} ...")
            if "jina-reranker" in rerankerModel:
                state["model"] = ListwiseReranker(rerankerModel)
                print(f"Reranker ready (listwise, device: {state['model'].model.device}, dtype: {state['model'].model.dtype}).")
            else:
                state["model"] = CrossEncoder(rerankerModel, max_length=512)
                print(f"Reranker ready (device: {state['model'].model.device}).")
        except Exception as error:
            # yüklenemezse rrf sırası aynen kalır
            print(f"[reranker] could not load, keeping the RRF order: {type(error).__name__}: {error}")
            state["failed"] = True
    return state["model"]


def rerankScore(candidate):
    return candidate["rerank_score"]


def rerank(question, candidates, topK):
    model = getReranker()
    if model is None or not candidates:
        return candidates[:topK]

    pairs = []
    for c in candidates:
        pairs.append((question, c.get("payload", {}).get("text", "")))
    scores = model.predict(pairs, batch_size=8)

    for c, score in zip(candidates, scores):
        c["rerank_score"] = float(score)

    ordered = sorted(candidates, key=rerankScore, reverse=True)
    return ordered[:topK]


# alt sorular varsa hepsinin adaylarını tek seferde puanla
def rerankMulti(groups, topK):
    model = getReranker()
    if model is None:
        result = []
        for question, candidates in groups:
            result.append(candidates[:topK])
        return result

    pairs = []
    owners = []
    for question, candidates in groups:
        for c in candidates:
            pairs.append((question, c.get("payload", {}).get("text", "")))
            owners.append(c)

    if not pairs:
        result = []
        for g in groups:
            result.append([])
        return result

    scores = model.predict(pairs, batch_size=16)
    for c, score in zip(owners, scores):
        c["rerank_score"] = float(score)

    result = []
    for question, candidates in groups:
        ordered = sorted(candidates, key=rerankScore, reverse=True)
        result.append(ordered[:topK])
    return result
