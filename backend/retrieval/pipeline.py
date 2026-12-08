"""
The RAG pipeline: question -> search -> check -> answer.

    ask_question()
      1. cache: was the same question answered before?            (retrieval/cache.py)
      2. follow-up: "peki neden?" -> stand-alone question           (retrieval/query.py)
      3. search_split(): multi-part question -> sub-questions       (retrieval/query.py)
           search(): dense (bge-m3, Qdrant) + BM25 -> RRF -> reranker -> neighbor chunks
      4. answerability: can these chunks answer the question?       (generation/checker.py)
         no -> one more search with an English rewrite, then give up politely
      5. answer with [n] citations                                  (generation/generator.py)
      6. citations renumbered in reading order                      (generation/citations.py)

Run directly to ask one question in the terminal:
    python backend/retrieval/pipeline.py
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CHUNKS_FILE, DATASETS, DEFAULT_DATASET, api_disabled
from embedding.model import embed, get_model
from embedding.qdrant import get_client
from generation.checker import check_answerability
from generation.citations import renumber_citations
from generation.generator import generate_answer
from retrieval import cache
from retrieval.bm25 import bm25_search, get_index
from retrieval.query import complete_question, split_question, write_search_query
from retrieval.reranker import rerank, rerank_multi

DENSE_TOP_K = 30       # candidates from vector search
BM25_TOP_K = 30        # candidates from keyword search
CANDIDATE_COUNT = 30   # RRF candidates sent to the reranker
FINAL_TOP_K = 8        # chunks kept after reranking (sent to GPT)
MAX_CHUNKS = 12        # with neighbor chunks added
RRF_K = 60

ANSWER_STYLE = "style6"   # bump when the answer prompt changes, so old cached answers are not reused

# English search text of the last search (shown in the UI and the tests)
last_search = {"query": None}


# ---- Search ----
def dense_search(question, dataset, top_k=DENSE_TOP_K):
    vector = embed(question, dataset["model"]).tolist()
    response = get_client().query_points(collection_name=dataset["collection"], query=vector,
                                         limit=top_k, with_payload=True)
    return [{"id": p.id, "rank": rank, "score": p.score, "payload": p.payload}
            for rank, p in enumerate(response.points, start=1)]


def rrf(*result_lists, k=RRF_K):
    """Reciprocal Rank Fusion: every list gives 1 / (k + rank) to each result it contains."""
    fused = {}
    for results, kind in result_lists:
        for r in results:
            item = fused.setdefault(r["id"], {"id": r["id"], "payload": r["payload"], "rrf_score": 0.0,
                                              "dense_rank": None, "dense_score": None,
                                              "bm25_rank": None, "bm25_score": None})
            item["rrf_score"] += 1 / (k + r["rank"])
            if kind:
                item[f"{kind}_rank"], item[f"{kind}_score"] = r["rank"], r["score"]
    return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)


def search(question, dataset_name=DEFAULT_DATASET, translate=None, top_k=FINAL_TOP_K,
           neighbors=True, use_reranker=True):
    """
    Hybrid search for one question.
    translate: None = dataset setting; True = also search with the English rewrite (fallback).
    neighbors: False when sub-question results are merged later.
    use_reranker: False returns the first CANDIDATE_COUNT RRF results (scored later in one batch).
    """
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    dataset = DATASETS[dataset_name]
    finish = add_neighbors if neighbors else (lambda chosen: chosen)

    lists = [(dense_search(question, dataset), "dense"), (bm25_search(question, BM25_TOP_K), "bm25")]

    # Query rewriting: Turkish / everyday wording -> English technical terms.
    # The four result lists of the two queries are fused with RRF.
    last_search["query"] = None
    if dataset["translate"] if translate is None else translate:
        english = write_search_query(question)
        if english:
            last_search["query"] = english
            lists += [(dense_search(english, dataset), None), (bm25_search(english, BM25_TOP_K), None)]

    fused = rrf(*lists)
    if not use_reranker:
        return fused[:CANDIDATE_COUNT]
    if dataset["rerank"]:
        return finish(rerank(question, fused[:CANDIDATE_COUNT], top_k))
    return finish(fused[:top_k])


def search_split(question, dataset_name=DEFAULT_DATASET):
    """
    If the question asks several things ("nedir, nasıl anlaşılır ve nasıl önlenir?"), split it,
    search every sub-question separately (the reranker scores each chunk against ITS OWN
    sub-question) and merge with an equal share per sub-question. One-part questions go
    through the normal search.
    """
    t0 = time.perf_counter()
    parts = split_question(question)
    t_split = time.perf_counter() - t0
    if not parts:
        return search(question, dataset_name)
    share = -(-FINAL_TOP_K // len(parts)) + 1          # 2 sub-questions: 5 each, 3: 4 each

    # 1) sub-question searches in parallel (dense + BM25 + RRF, no reranker yet)
    t1 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(parts)) as pool:
        candidates = list(pool.map(
            lambda p: search(p["search"], dataset_name, neighbors=False, use_reranker=False), parts))
    t_search = time.perf_counter() - t1

    # 2) reranker: each candidate against its own sub-question, all in one batch
    t2 = time.perf_counter()
    if DATASETS[dataset_name]["rerank"]:
        ranked = rerank_multi([(p["search"], c) for p, c in zip(parts, candidates)], share * 3)
    else:
        ranked = [c[:share * 3] for c in candidates]
    print(f"[time] split {t_split:.1f}s | search {t_search:.1f}s | reranker {time.perf_counter() - t2:.1f}s "
          f"({sum(len(c) for c in candidates)} candidates)")

    # 3) per sub-question: at most one chunk per section (variety; neighbors are added later)
    picks = []
    for results in ranked:
        chosen, sections = [], set()
        for r in results:
            section = r.get("payload", {}).get("section_id") or r["id"]
            if section not in sections:
                sections.add(section)
                chosen.append(r)
            if len(chosen) == share:
                break
        picks.append(chosen)

    # 4) round robin: first of each, then second of each ... (balanced)
    merged, seen = [], set()
    for i in range(share):
        for chosen in picks:
            if i < len(chosen) and chosen[i]["id"] not in seen:
                seen.add(chosen[i]["id"])
                merged.append(chosen[i])
    print(f"[split] {len(parts)} sub-questions, {len(merged)} chunks: " + " | ".join(p["search"] for p in parts))
    last_search["query"] = "Split into: " + " | ".join(p["question"] for p in parts)
    return add_neighbors(merged)


def add_neighbors(results):
    """
    A section can be split into several chunks. For every chunk found, the chunks right before
    and after it are added too, so an explanation that continues in the next chunk is not cut
    in half. Sections can be 30 chunks long, so only neighbors are added (not the whole section),
    best-ranked chunks first, up to MAX_CHUNKS in total.
    """
    chunks, _ = get_index()
    if not chunks or "section_id" not in chunks[0]:
        return results
    position = {(c.get("section_id"), c.get("part")): (i, c) for i, c in enumerate(chunks, start=1)}
    taken = {r["id"] for r in results}
    extra = []
    for r in results:
        p = r.get("payload", {})
        section, part = p.get("section_id"), p.get("part")
        if not section or not part:
            continue
        for other in (part - 1, part + 1):
            if len(results) + len(extra) >= MAX_CHUNKS:
                break
            found = position.get((section, other))
            if found and found[0] not in taken:
                taken.add(found[0])
                extra.append((r["id"], {"id": found[0], "payload": found[1], "rrf_score": 0.0,
                                        "dense_rank": None, "dense_score": None, "bm25_rank": None,
                                        "bm25_score": None, "neighbor": True}))
    # each neighbor goes right next to the chunk it belongs to (reading order is kept)
    output = []
    for r in results:
        output.append(r)
        output.extend(n for owner, n in extra if owner == r["id"])
    return output


def search_report(question, dataset_name=DEFAULT_DATASET, targets=(), depth=300):
    """
    Free search diagnostics (no GPT): dense, BM25, RRF and reranker rankings for one query, and
    where the given section names ("Weight Decay", "Dropout") appear in each list.
    Development and report use only; the site does not depend on it.
    """
    dataset = DATASETS[dataset_name]
    dense = dense_search(question, dataset, top_k=depth)
    bm = bm25_search(question, top_k=depth)
    fused = rrf((dense[:DENSE_TOP_K], "dense"), (bm[:BM25_TOP_K], "bm25"))
    reranked = rerank(question, [dict(r) for r in fused[:CANDIDATE_COUNT]], CANDIDATE_COUNT)

    def label(r):
        p = r.get("payload", {})
        return f"{p.get('doc_id')} p.{p.get('page_start')} | {str(p.get('section', '')).split(' > ')[-1][:60]}"

    def first_rank(results, target):
        for i, r in enumerate(results, start=1):
            if target.lower() in str(r.get("payload", {}).get("section", "")).lower():
                return i
        return None

    return {
        "question": question,
        "target_ranks": {t: {"dense": first_rank(dense, t), "bm25": first_rank(bm, t),
                             "rrf_top30": first_rank(fused[:CANDIDATE_COUNT], t),
                             "rerank": first_rank(reranked, t)} for t in targets},
        "rerank_top10": [f"{r.get('rerank_score', 0):.3f} {label(r)}" for r in reranked[:10]],
        "dense_top10": [label(r) for r in dense[:10]],
        "bm25_top10": [label(r) for r in bm[:10]],
    }


# ---- Labels ----
def page_label(p):
    start, end = p.get("page_start"), p.get("page_end")
    if not start:
        return ""
    return f"p. {start}" if not end or end == start else f"p. {start}-{end}"


def source_label(p):
    """e.g. "BERT | 3 BERT > 3.1 Pre-training BERT | p. 4-5" """
    parts = [p.get("source_name") or p.get("doc_id") or "Source", p.get("section") or "", page_label(p)]
    return " | ".join(x for x in parts if x)


# ---- Question -> answer ----
def preload(dataset_name=DEFAULT_DATASET):
    """Load the embedding model when the server starts, so the first question does not wait."""
    get_model(DATASETS[dataset_name]["model"])


def ask_question(question, dataset_name=DEFAULT_DATASET, history=None):
    question = question.strip()
    if not question:
        return {"success": False, "answerable": False, "question": question,
                "answer": "Lütfen bir soru giriniz.", "sources": []}

    # Answer cache. The key is the stand-alone question: search, check and answer only ever
    # see that question, so the same full question always leads to the same answer. For speed
    # the question is first looked up as typed (no GPT call); if it is not found, it is
    # completed with the chat context and looked up once more.
    use_cache = cache.is_enabled() and dataset_name in DATASETS
    if use_cache:
        version = f"{cache.version_tag(dataset_name, CHUNKS_FILE)}:{ANSWER_STYLE}"
        vector = embed(question, DATASETS[dataset_name]["model"])
        hit = cache.lookup(question, vector, version)
        if hit:
            hit["full_question"] = None
            return hit

    # Chat context: a follow-up such as "peki neden?" becomes a stand-alone question using the
    # previous turns. Every later step (search, check, answer) uses this full question.
    full_question = None
    if history:
        full_question = complete_question(question, history)
        if full_question and full_question.strip() != question:
            question = full_question.strip()
            if use_cache:
                vector = embed(question, DATASETS[dataset_name]["model"])
                hit = cache.lookup(question, vector, version)
                if hit:
                    hit["full_question"] = full_question   # the UI shows this request's full question
                    return hit
        else:
            full_question = None

    result = answer_question(question, dataset_name, full_question)
    if use_cache:
        cache.store(question, vector, result, version)
    return result


def answer_question(question, dataset_name, full_question):
    t = time.perf_counter()
    results = search_split(question, dataset_name)
    print(f"[time] search total {time.perf_counter() - t:.1f}s")

    t = time.perf_counter()
    check = check_answerability(question, results)
    answerable, reason = check.get("answerable", False), check.get("reason", "")

    # Fallback: if the search without translation did not find enough (wording differences like
    # "anlatır mısın" found / "açıklar mısın" not found), rewrite the question into English
    # search terms and search ONCE more. Normal questions never pay for the translation.
    if not answerable and not DATASETS[dataset_name]["translate"] and not api_disabled():
        retry = search(question, dataset_name, translate=True)
        if last_search["query"]:
            second = check_answerability(question, retry)
            if second.get("answerable", False):
                results, answerable, reason = retry, True, second.get("reason", "")
    print(f"[time] answerability check {time.perf_counter() - t:.1f}s")

    if not answerable:
        return {
            "success": True,
            "answerable": False,
            "question": question,
            "full_question": full_question,
            "search_query": last_search["query"],
            "answer": "Üzgünüm, şu an buna cevap veremiyorum.",
            "reason": reason,
            "sources": [],
            # for diagnosis: which chunks came back even though the answer was refused
            "retrieved_labels": [source_label(r.get("payload", {})) for r in results],
        }

    t = time.perf_counter()
    answer = generate_answer(question, results)
    print(f"[time] answer writing {time.perf_counter() - t:.1f}s")

    payload_fields = ("doc_id", "source_name", "source_type", "file", "author", "year", "section",
                      "section_id", "page_start", "page_end", "part", "part_count")
    sources = []
    for r in results:
        p = r.get("payload", {})
        sources.append({**{f: p.get(f) for f in payload_fields},
                        "text": p.get("raw_text") or p.get("text", ""),
                        **{f: r.get(f) for f in ("rrf_score", "dense_score", "bm25_score", "rerank_score")}})

    # [n] numbers become 1, 2, 3 in reading order; chunks of the same section become one source
    answer, sources, citation_count = renumber_citations(answer, sources)
    return {
        "success": True,
        "answerable": True,
        "question": question,
        "full_question": full_question,
        "search_query": last_search["query"],
        "answer": answer,
        "reason": reason,
        "citation_count": citation_count,
        "chunks_checked": len(results),
        "dataset": dataset_name,
        "sources": sources,
    }


if __name__ == "__main__":
    result = ask_question(input("\nQuestion: "))
    print("\n" + "=" * 80)
    print("Answerable:", result.get("answerable"))
    print("\n" + result.get("answer", ""))
    if result.get("reason"):
        print("\nReason:", result["reason"])
    for i, s in enumerate(result.get("sources", []), start=1):
        print(f"[{i}] {'*' if s.get('cited') else ' '} {source_label(s)}")
