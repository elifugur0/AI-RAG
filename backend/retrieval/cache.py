import hashlib
import json
import re
import sqlite3
from datetime import datetime

import numpy as np

from config import cacheDb, queryModel, cacheEnabled
from generation.generator import questionLanguage

# benzerlik bunun üstündeyse aday sayılır, sonra gpt'ye aynı soru mu diye sorulur
candidateThreshold = 0.88
maxCandidates = 3

sameQuestionPrompt = """İki kullanıcı sorusu veriliyor. Bu iki soru AYNI şeyi mi soruyor,
yani birine verilecek doğru cevap diğerine de birebir doğru cevap olur mu?

Dikkat et:
- Olumlu / olumsuz farkı (yapabilir mi / yapamaz mı) farklı sorudur.
- Kimin kime ne yaptığı (özne / nesne) değişirse farklı sorudur.
- Farklı model, yöntem, kavram, sayı veya durum soruluyorsa farklı sorudur
  (ör. "BERT nasıl eğitilir?" ile "GPT nasıl eğitilir?" farklıdır).
- Sadece kelime seçimi, yazım, soru kalıbı farklıysa aynı sorudur.

Soru 1: {q1}
Soru 2: {q2}

Sadece EVET ya da HAYIR yaz."""

isEnabled = cacheEnabled


def connect():
    cacheDb.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(cacheDb)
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


def findNumbers(text):
    return set(re.findall(r"\d+", text or ""))


def normalize(text):
    text = text or ""
    text = text.casefold()
    text = text.replace("?", " ")
    words = text.split()
    return " ".join(words)


# parçalar dosyasının içeriğinden kısa bir özet (hash)
# dosya her soruda yeniden okunmasın diye, tarih ve boyut değişmedikçe aynı özet kullanılıyor
hashMemo = {}


def contentHash(chunkFile):
    try:
        info = chunkFile.stat()
    except OSError:
        return "0"

    key = (str(chunkFile), info.st_mtime_ns, info.st_size)
    if key not in hashMemo:
        digest = hashlib.sha256()
        with open(chunkFile, "rb") as f:
            while True:
                block = f.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
        hashMemo.clear()
        hashMemo[key] = digest.hexdigest()[:12]
    return hashMemo[key]


# parçalar değişince eski cevaplar kullanılmasın
# etiket dosyanın tarihine değil içeriğine bağlı: dosya kopyalanınca ya da tarihi değişince cevaplar kaybolmuyor
def versionTag(datasetName, chunkFile):
    return f"{datasetName}:{contentHash(chunkFile)}"


def isSameQuestion(q1, q2):
    from retrieval.query import client
    try:
        prompt = sameQuestionPrompt.format(q1=q1, q2=q2)
        reply = client.responses.create(model=queryModel, input=prompt)
        text = reply.output_text or ""
        text = text.strip().upper()
        return text.startswith("EVET")
    except Exception as error:
        print(f"[cache] comparison failed, cache skipped: {type(error).__name__}")
        return False


# daha önce aynı anlamda bir soru sorulduysa kayıtlı cevabı döndür
def lookup(question, vector, version, threshold=candidateThreshold):
    con = connect()
    try:
        sql = "SELECT id, question, embedding, result_json FROM questions WHERE version = ?"
        rows = con.execute(sql, (version,)).fetchall()
        if not rows:
            return None

        vectors = []
        for r in rows:
            vectors.append(np.frombuffer(r[2], dtype=np.float32))
        matrix = np.stack(vectors)
        scores = matrix @ np.asarray(vector, dtype=np.float32)
        numbers = findNumbers(question)
        tried = 0
        for i in np.argsort(-scores):
            score = float(scores[i])
            if score < threshold or tried >= maxCandidates:
                break
            rowId, oldQuestion, _, resultJson = rows[i]

            # sorudaki sayılar birebir aynı olmalı
            if findNumbers(oldQuestion) != numbers:
                continue
            # cevap sorunun dilinde olmalı
            if questionLanguage(oldQuestion) != questionLanguage(question):
                continue
            if normalize(oldQuestion) == normalize(question):
                check = "same text"
            else:
                tried += 1
                if not isSameQuestion(question, oldQuestion):
                    continue
                check = "GPT check"
            con.execute("UPDATE questions SET uses = uses + 1 WHERE id = ?", (rowId,))
            con.commit()
            result = json.loads(resultJson)
            result["cache"] = {"old_question": oldQuestion, "similarity": round(score, 4), "check": check}
            return result
        return None
    finally:
        con.close()


# reddedilen cevaplar kaydedilmiyor
def store(question, vector, result, version):
    if not result.get("answerable"):
        return

    con = connect()
    try:
        embedding = np.asarray(vector, dtype=np.float32).tobytes()
        answer = result.get("answer", "")
        resultJson = json.dumps(result, ensure_ascii=False)
        created = datetime.now().isoformat(timespec="seconds")

        sql = "INSERT INTO questions (question, embedding, answer, result_json, version, created) VALUES (?,?,?,?,?,?)"
        con.execute(sql, (question, embedding, answer, resultJson, version, created))
        con.commit()
    finally:
        con.close()


def listEntries():
    con = connect()
    try:
        rows = con.execute("SELECT id, question, answer, result_json, version, created, uses "
                           "FROM questions ORDER BY id DESC").fetchall()
    finally:
        con.close()
    entries = []
    for rowId, question, answer, resultJson, version, created, uses in rows:
        try:
            sources = json.loads(resultJson).get("sources", [])
        except ValueError:
            sources = []
        labels = []
        for s in sources:
            name = s.get("source_name") or s.get("doc_id") or ""
            section = s.get("section") or ""
            parts = []
            if name:
                parts.append(name)
            if section:
                parts.append(section)
            labels.append(" | ".join(parts))

        entries.append({"id": rowId, "question": question, "answer": answer, "sources": labels,
                        "version": version, "created": created, "uses": uses})
    return entries


def deleteEntry(rowId=None):
    con = connect()
    try:
        if rowId is None:
            con.execute("DELETE FROM questions")
        else:
            con.execute("DELETE FROM questions WHERE id = ?", (rowId,))
        con.commit()
    finally:
        con.close()
