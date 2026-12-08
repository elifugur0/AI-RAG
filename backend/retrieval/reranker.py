"""
Reranking.

Hybrid search (bge-m3 + BM25) returns a wide list of candidates. A cross-encoder
reads the question and each candidate TOGETHER and scores "does this text answer
this question?". Because it does not rely on shared words, it can also lift
passages that say the same thing differently ("the model memorizes its training
data" ~ "overfitting") without a hand-made synonym list.
"""
from sentence_transformers import CrossEncoder

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"   # multilingual, same family as bge-m3, ~2.3 GB
_state = {"model": None, "failed": False}


def get_reranker():
    if _state["model"] is None and not _state["failed"]:
        try:
            print(f"Loading {RERANKER_MODEL} ...")
            _state["model"] = CrossEncoder(RERANKER_MODEL, max_length=512)
            print(f"Reranker ready (device: {_state['model'].model.device}).")
        except Exception as error:
            print(f"[reranker] could not load, keeping the RRF order: {type(error).__name__}: {error}")
            _state["failed"] = True
    return _state["model"]


def rerank(question, candidates, top_k):
    """candidates: RRF results (payload['text'] inside). Returns the best top_k."""
    model = get_reranker()
    if model is None or not candidates:
        return candidates[:top_k]
    scores = model.predict([(question, c.get("payload", {}).get("text", "")) for c in candidates], batch_size=8)
    for c, score in zip(candidates, scores):
        c["rerank_score"] = float(score)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:top_k]


def rerank_multi(groups, top_k):
    """
    groups: [(question, candidates), ...]. Each group is scored against ITS OWN question,
    but everything goes to the model in one batch (one call instead of one per sub-question).
    Returns the best top_k candidates of every group.
    """
    model = get_reranker()
    if model is None:
        return [c[:top_k] for _, c in groups]
    pairs, owners = [], []
    for g, (question, candidates) in enumerate(groups):
        for c in candidates:
            pairs.append((question, c.get("payload", {}).get("text", "")))
            owners.append(c)
    if not pairs:
        return [[] for _ in groups]
    for c, score in zip(owners, model.predict(pairs, batch_size=16)):
        c["rerank_score"] = float(score)
    return [sorted(c, key=lambda x: x["rerank_score"], reverse=True)[:top_k] for _, c in groups]
