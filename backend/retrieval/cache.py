"""
Answer cache (semantic cache).

Every answered question is saved to SQLite (question, embedding, answer, sources, date).
When a new question comes in, the saved questions are checked first; if the same question
(in meaning) was asked before, the saved answer is returned without searching again.

Safety rules:
- Only answerable questions are saved.
- The key is the stand-alone question (completed with the chat context).
- Two-step decision: embedding similarity (CANDIDATE_THRESHOLD) only finds candidates; a short
  GPT check decides whether a candidate is really the same question. Embeddings rate opposite
  questions like "fine-tuning gerekir mi" / "fine-tuning gerekmez mi" 0.99 similar
  (see tests/cache.py).
- If the text is exactly the same, the GPT check is skipped.
- If the numbers in the two questions differ ("GPT-2" / "GPT-3", "%15" / "%20") it is not a match.
- When the chunk file changes, old entries are not used (version column).

Turn off with:  export RAG_CACHE=0
"""
import json
import re
import sqlite3
from datetime import datetime

import numpy as np

from config import CACHE_DB, QUERY_MODEL, cache_enabled

CANDIDATE_THRESHOLD = 0.88   # cosine similarity; below this a question is not even a candidate
MAX_CANDIDATES = 3           # at most this many candidates are checked with GPT

SAME_QUESTION_PROMPT = """İki kullanıcı sorusu veriliyor. Bu iki soru AYNI şeyi mi soruyor,
yani birine verilecek doğru cevap diğerine de birebir doğru cevap olur mu?

Dikkat et:
- Olumlu / olumsuz farkı (yapabilir mi / yapamaz mı) farklı sorudur.
- Kimin kime ne yaptığı (özne / nesne) değişirse farklı sorudur.
- Farklı model, yöntem, kavram, sayı veya durum soruluyorsa farklı sorudur
  (ör. "BERT nasıl eğitilir?" ile "GPT nasıl eğitilir?" farklıdır).
- Aynı soru farklı dilde (Türkçe / İngilizce) sorulmuşsa aynı sorudur.
- Sadece kelime seçimi, yazım, soru kalıbı farklıysa aynı sorudur.

Soru 1: {q1}
Soru 2: {q2}

Sadece EVET ya da HAYIR yaz."""

is_enabled = cache_enabled


def _connect():
    CACHE_DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(CACHE_DB)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""
        CREATE TABLE IF NOT EXISTS questions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            question    TEXT NOT NULL,
            embedding   BLOB NOT NULL,
            answer      TEXT NOT NULL,
            result_json TEXT NOT NULL,
            version     TEXT NOT NULL,
            created     TEXT NOT NULL,
            uses        INTEGER NOT NULL DEFAULT 0
        )
    """)
    return con


def _numbers(text):
    return set(re.findall(r"\d+", text or ""))


def _normalize(text):
    return " ".join((text or "").casefold().replace("?", " ").split())


def version_tag(dataset_name, chunk_file):
    """A new chunk file (new sources) makes old answers invalid."""
    try:
        mtime = int(chunk_file.stat().st_mtime)
    except OSError:
        mtime = 0
    return f"{dataset_name}:{mtime}"


def is_same_question(q1, q2):
    """Asks GPT whether two questions need the same answer. On error: not the same (safe side)."""
    from retrieval.query import client
    try:
        reply = client.responses.create(model=QUERY_MODEL, input=SAME_QUESTION_PROMPT.format(q1=q1, q2=q2))
        return (reply.output_text or "").strip().upper().startswith("EVET")
    except Exception as error:
        print(f"[cache] comparison failed, cache skipped: {type(error).__name__}")
        return False


def lookup(question, vector, version, threshold=CANDIDATE_THRESHOLD):
    """Returns the saved result of a really-the-same question, or None."""
    con = _connect()
    try:
        rows = con.execute("SELECT id, question, embedding, result_json FROM questions WHERE version = ?",
                           (version,)).fetchall()
        if not rows:
            return None
        matrix = np.stack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
        scores = matrix @ np.asarray(vector, dtype=np.float32)
        numbers = _numbers(question)
        tried = 0
        for i in np.argsort(-scores):
            score = float(scores[i])
            if score < threshold or tried >= MAX_CANDIDATES:
                break
            row_id, old_question, _, result_json = rows[i]
            if _numbers(old_question) != numbers:
                continue   # different numbers = different question
            if _normalize(old_question) == _normalize(question):
                check = "same text"
            else:
                tried += 1
                if not is_same_question(question, old_question):
                    continue
                check = "GPT check"
            con.execute("UPDATE questions SET uses = uses + 1 WHERE id = ?", (row_id,))
            con.commit()
            result = json.loads(result_json)
            result["cache"] = {"old_question": old_question, "similarity": round(score, 4), "check": check}
            return result
        return None
    finally:
        con.close()


def store(question, vector, result, version):
    if not result.get("answerable"):
        return
    con = _connect()
    try:
        con.execute(
            "INSERT INTO questions (question, embedding, answer, result_json, version, created) VALUES (?,?,?,?,?,?)",
            (question, np.asarray(vector, dtype=np.float32).tobytes(), result.get("answer", ""),
             json.dumps(result, ensure_ascii=False), version, datetime.now().isoformat(timespec="seconds")))
        con.commit()
    finally:
        con.close()


def list_entries():
    """All entries for the /db page (newest first)."""
    con = _connect()
    try:
        rows = con.execute("SELECT id, question, answer, result_json, version, created, uses "
                           "FROM questions ORDER BY id DESC").fetchall()
    finally:
        con.close()
    entries = []
    for row_id, question, answer, result_json, version, created, uses in rows:
        try:
            sources = json.loads(result_json).get("sources", [])
        except ValueError:
            sources = []
        labels = [" | ".join(x for x in (s.get("source_name") or s.get("doc_id") or "", s.get("section") or "") if x)
                  for s in sources]
        entries.append({"id": row_id, "question": question, "answer": answer, "sources": labels,
                        "version": version, "created": created, "uses": uses})
    return entries


def delete_entry(row_id=None):
    """Deletes one entry, or all of them (None)."""
    con = _connect()
    try:
        if row_id is None:
            con.execute("DELETE FROM questions")
        else:
            con.execute("DELETE FROM questions WHERE id = ?", (row_id,))
        con.commit()
    finally:
        con.close()
