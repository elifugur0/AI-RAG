"""
Question processing before the search (GPT).

1) complete_question: a follow-up like "peki neden daha az bellek kullanıyor?" is turned
   into a stand-alone question using the last two questions of the chat.
2) split_question: a question that asks several things ("nedir, nasıl anlaşılır ve nasıl
   önlenir?") is split into sub-questions that are searched separately. Asked in one piece,
   all retrieved chunks went to one part and the other part was left unanswered
   (docs/sunum_materyali/28_soru_bolme_ayri_vs_birlikte.md).
3) write_search_query: rewrites the question as English technical search text. Used only
   by models with "translate": True, and as a fallback when the first search finds nothing.

Every GPT result is saved to data/query_cache.json: re-running the tests costs nothing and
different search models are compared with exactly the same rewritten queries.
If anything fails (internet, timeout) the original question is used.
"""
import json
import re

from openai import OpenAI

from config import OPENAI_API_KEY, QUERY_CACHE, QUERY_MODEL, SPLIT_MODEL, api_disabled

client = OpenAI(api_key=OPENAI_API_KEY, timeout=30, max_retries=1)


# ---- Disk cache ----
def _read_cache():
    try:
        return json.loads(QUERY_CACHE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_cache(key, value):
    if not value:
        return
    data = _read_cache()
    data[key] = value
    QUERY_CACHE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def _ask_gpt(model, prompt):
    response = client.responses.create(model=model, input=prompt)
    return (response.output_text or "").strip()


# ---- 1) Follow-up completion ----
COMPLETE_PROMPT = """Bir yapay zeka (makine öğrenmesi, derin öğrenme, LLM) sohbet asistanına gelen
son soruyu, önceki konuşmaya bakarak TEK BAŞINA anlaşılır bir soruya dönüştür.

Kurallar:
- Son soru zaten tek başına anlaşılırsa (yeni bir konuysa) AYNEN geri yaz.
- Son soru önceki konuşmaya dayanıyorsa ("peki", "bu durumda", "o zaman", "bu",
  "onlar", "it", "what about", eksik özne vb.) eksik modeli, yöntemi ve konuyu
  önceki SORULARDAN tamamla. (Örn. "peki BERT'te nasıl?" -> "BERT'te ön eğitim nasıl yapılır?")
- Önceki cevaplardaki bilgileri (sayı, sonuç, açıklama) soruya EKLEME; cevabı
  tahmin etme. Sadece neyin sorulduğunu netleştir.
- Son soru hangi dildeyse (Türkçe / İngilizce) aynı dilde yaz.
- Kullanıcının ifadesini koru, tek cümle yaz. Başka hiçbir şey yazma.

Önceki konuşma:
{history}

Son soru: {question}
Tek başına anlaşılır soru:"""


def complete_question(question, history):
    """history: [{"question": ..., "answer": ...}, ...] (oldest first). None on error."""
    lines = []
    for turn in history[-2:]:
        lines.append(f"Kullanıcı: {str(turn.get('question', ''))[:500]}")
        if turn.get("answer"):
            lines.append(f"Asistan: {str(turn.get('answer'))[:600]}")
    if not lines:
        return None
    key = f"complete|{QUERY_MODEL}|{' / '.join(lines)}|{question}"
    cached = _read_cache().get(key)
    if cached or api_disabled():
        return cached
    try:
        text = _ask_gpt(QUERY_MODEL, COMPLETE_PROMPT.format(history="\n".join(lines), question=question))
        text = text.strip('"').strip()
        _write_cache(key, text)
        return text or None
    except Exception as error:
        print(f"[query] could not complete the question, using it as is: {type(error).__name__}")
        return None


# ---- 2) Multi-part questions ----
QUESTION_WORDS = (r"\b(nedir|ne demek|ne işe|nasıl|neden|niçin|niye|hangi|hangisi|ne zaman|"
                  r"ne kadar|kaç|what|how|why|which|when|where)\b")


def is_multi_part(question):
    """Cheap check before calling GPT: at least two question words or two question marks."""
    q = str(question).lower()
    return len(re.findall(QUESTION_WORDS, q)) >= 2 or q.count("?") >= 2


SPLIT_PROMPT = """A user asked a question to an assistant about machine learning, deep learning
and large language models. The sources are English textbooks and papers (Dive into Deep
Learning, Jurafsky & Martin, Stanford CS229, Transformer, BERT, GPT, LoRA, RLHF ...).

If the question asks SEVERAL different things, split it into separate, self-contained
sub-questions. Each sub-question must name its subject explicitly
(e.g. "how can we prevent it?" -> "How can overfitting be prevented?").
For each sub-question also write an ENGLISH search text: the sub-question in English plus
4-8 technical terms these sources would use for it (method names, concepts), comma separated.
Example: "How can overfitting be prevented? regularization, weight decay, dropout, early
stopping, cross-validation, more training data"

Rules:
- "question" is in the same language as the user's question; "search" is always English.
- At most 3 sub-questions. Do not add anything the user did not ask. Do not answer.
- If the question really asks only one thing, return a single item.
- Output ONLY JSON: [{{"question": "...", "search": "..."}}, ...]

Question: {question}
JSON:"""


def split_question(question):
    """
    Returns [{"question": ..., "search": ...}, ...] (at least 2 items) or None.
    "search" is the sub-question enriched with English technical terms: for "Overfitting
    nasıl önlenebilir?" the weight decay and dropout sections were outside the top 30
    (33rd and 92nd); with the terms added they came 4th and 6th. Splitting and adding
    terms is a single GPT call.
    """
    if not is_multi_part(question):
        return None
    key = f"split|{SPLIT_MODEL}|{question}"
    cached = _read_cache().get(key)
    if cached is None and not api_disabled():
        try:
            text = _ask_gpt(SPLIT_MODEL, SPLIT_PROMPT.format(question=question))
            items = []
            for x in json.loads(text[text.find("["): text.rfind("]") + 1])[:3]:
                if isinstance(x, dict) and str(x.get("question", "")).strip():
                    items.append({"question": str(x["question"]).strip(),
                                  "search": str(x.get("search") or x["question"]).strip()})
            cached = items or [{"question": question, "search": question}]
            _write_cache(key, cached)
        except Exception as error:
            print(f"[query] could not split the question, searching it in one piece: {type(error).__name__}")
            return None
    return cached if isinstance(cached, list) and len(cached) >= 2 else None


# ---- 3) English search text ----
TRANSLATE_PROMPT = """You prepare search queries for a retrieval system over English
textbooks and research papers about machine learning, deep learning and large
language models (e.g. Dive into Deep Learning, Jurafsky & Martin, Stanford CS229,
the Transformer, BERT, GPT, InstructGPT, LoRA, RAG, Constitutional AI papers).

The user's question may be in Turkish or English and may use everyday language.
Rewrite it as an ENGLISH search text that uses the technical terms these sources
would use. The text is only used for searching.

Rules:
- Do NOT answer the question and do NOT add facts, numbers or results.
- Translate Turkish to English. Map everyday wording to the technical term
  (ezber yapmak -> overfitting, memorization; ince ayar -> fine-tuning;
  dikkat mekanizması -> attention mechanism; öğrenme oranı -> learning rate).
- Keep every entity, model name, method and number that the question mentions.
- Add 3-6 closely related technical keywords or phrases the sources might use.
- One paragraph, at most 60 words. Write nothing else.

Question: {question}
English search text:"""


def write_search_query(question):
    """English technical search text for the question, or None."""
    key = f"translate|{QUERY_MODEL}|{question}"
    cached = _read_cache().get(key)
    if cached or api_disabled():
        return cached
    try:
        text = _ask_gpt(QUERY_MODEL, TRANSLATE_PROMPT.format(question=question)).strip('"').strip()
        _write_cache(key, text)
        return text or None
    except Exception as error:
        print(f"[query] could not translate, using the original question: {type(error).__name__}")
        return None
