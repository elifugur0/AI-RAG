import json
import re

from openai import OpenAI

from config import openaiApiKey, queryCache, queryModel, splitModel, apiDisabled

client = OpenAI(api_key=openaiApiKey, timeout=30, max_retries=1)


# gpt cevaplarını dosyada sakla, aynı soru için tekrar para harcanmasın
def readCache():
    try:
        return json.loads(queryCache.read_text(encoding="utf-8"))
    except Exception:
        return {}


def writeCache(key, value):
    if not value:
        return
    data = readCache()
    data[key] = value
    queryCache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def askGpt(model, prompt):
    response = client.responses.create(model=model, input=prompt)
    return (response.output_text or "").strip()


completePrompt = """Bir yapay zeka (makine öğrenmesi, derin öğrenme, LLM) sohbet asistanına gelen
son soruyu, önceki konuşmaya bakarak TEK BAŞINA anlaşılır bir soruya dönüştür.

Kurallar:
- Son soru zaten tek başına anlaşılırsa (yeni bir konuysa) AYNEN geri yaz.
- Son soru önceki konuşmaya dayanıyorsa ("peki", "bu durumda", "o zaman", "bu",
  "onlar", "it", "what about", eksik özne vb.) eksik modeli, yöntemi ve konuyu
  önceki SORULARDAN tamamla. (Örn. "peki BERT'te nasıl?" -> "BERT'te ön eğitim nasıl yapılır?")
- Son mesaj sadece anlamadığını ya da konunun tekrar / daha basit / başka
  türlü anlatılmasını istiyorsa ("anlamadım", "tekrar anlatır mısın",
  "I don't get it"), önceki sorunun konusunu soru olarak yaz; "anlamadım"
  gibi ifadeleri soruya ekleme.
- Önceki cevaplardaki bilgileri (sayı, sonuç, açıklama) soruya EKLEME; cevabı
  tahmin etme. Sadece neyin sorulduğunu netleştir.
- Son soru hangi dildeyse (Türkçe / İngilizce) aynı dilde yaz.
- Kullanıcının ifadesini koru, tek cümle yaz. Başka hiçbir şey yazma.

Önceki konuşma:
{history}

Son soru: {question}
Tek başına anlaşılır soru:"""


# "peki bu ne işe yarar" gibi takip sorularını tam soruya çevir
def completeQuestion(question, history):
    lines = []
    for turn in history[-2:]:
        lines.append(f"Kullanıcı: {str(turn.get('question', ''))[:500]}")
        if turn.get("answer"):
            lines.append(f"Asistan: {str(turn.get('answer'))[:600]}")
    if not lines:
        return None
    key = f"complete|{queryModel}|{' / '.join(lines)}|{question}"
    cached = readCache().get(key)
    if cached or apiDisabled():
        return cached
    try:
        prompt = completePrompt.format(history="\n".join(lines), question=question)
        text = askGpt(queryModel, prompt)
        text = text.strip('"').strip()
        writeCache(key, text)
        return text or None
    except Exception as error:
        print(f"[query] could not complete the question, using it as is: {type(error).__name__}")
        return None


questionWords = (r"\b(nedir|ne demek|ne işe|nasıl|neden|niçin|niye|hangi|hangisi|ne zaman|"
                  r"ne kadar|kaç|what|how|why|which|when|where)\b")


listWords = (r"(,|\bve\b|\bile\b|\bveya\b|\band\b|\bor\b|\bvs\.?|\bversus\b|"
             r"\bfark|\bkarşılaştır|\bdifference|\bcompare)")


# soruda iki soru kelimesi, iki soru işareti ya da "A, B ve C" gibi bir liste varsa
# birden çok şey soruluyor olabilir
def isMultiPart(question):
    q = str(question).lower()
    wordCount = len(re.findall(questionWords, q))
    if wordCount >= 2:
        return True
    if q.count("?") >= 2:
        return True
    if wordCount >= 1 and re.search(listWords, q):
        return True
    return False


splitPrompt = """A user asked a question to an assistant about machine learning, deep learning
and large language models. The sources are English textbooks and papers (Dive into Deep
Learning, Jurafsky & Martin, Stanford CS229, Transformer, BERT, GPT, LoRA, RLHF ...).

If the question asks SEVERAL different things, split it into separate, self-contained
sub-questions. Each sub-question must name its subject explicitly
(e.g. "how can we prevent it?" -> "How can overfitting be prevented?").
For each sub-question also write an ENGLISH search text: the sub-question in English plus
4-8 technical terms these sources would use for it (method names, concepts), comma separated.
Example: "How can overfitting be prevented? regularization, weight decay, dropout, early
stopping, cross-validation, more training data"

Lists and comparisons:
- If the question asks the same thing about several items ("How do A, B and C work?",
  "What are A and B?"), write one sub-question per item ("How does A work?", "How does B
  work?", "How does C work?").
- If it compares items ("What is the difference between A and B?", "A vs B"), write one
  sub-question per item, each asking what that item is and how it works.
- Do not split a single concept whose name contains "and" or a comma (e.g. "encoder-decoder",
  "precision and recall" asked as one metric pair, "train and test split").

Rules:
- "question" is in the same language as the user's question; "search" is always English.
- At most 4 sub-questions. Do not add anything the user did not ask. Do not answer.
- If the question really asks only one thing, return a single item.
- Output ONLY JSON: [{{"question": "...", "search": "..."}}, ...]

Question: {question}
JSON:"""


# çok parçalı soruyu alt sorulara böl (en fazla 4)
def splitQuestion(question):
    if not isMultiPart(question):
        return None

    key = f"split2|{splitModel}|{question}"
    cached = readCache().get(key)

    if cached is None and not apiDisabled():
        try:
            text = askGpt(splitModel, splitPrompt.format(question=question))

            # cevabın içindeki json listesini al
            start = text.find("[")
            end = text.rfind("]") + 1
            parsed = json.loads(text[start:end])

            items = []
            for x in parsed[:4]:
                if not isinstance(x, dict):
                    continue
                subQuestion = str(x.get("question", "")).strip()
                if not subQuestion:
                    continue
                search = x.get("search") or x["question"]
                items.append({"question": str(x["question"]).strip(), "search": str(search).strip()})

            if items:
                cached = items
            else:
                cached = [{"question": question, "search": question}]
            writeCache(key, cached)
        except Exception as error:
            print(f"[query] could not split the question, searching it in one piece: {type(error).__name__}")
            return None

    if isinstance(cached, list) and len(cached) >= 2:
        return cached
    return None


translatePrompt = """You prepare search queries for a retrieval system over English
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


def writeSearchQuery(question):
    key = f"translate|{queryModel}|{question}"
    cached = readCache().get(key)
    if cached or apiDisabled():
        return cached
    try:
        text = askGpt(queryModel, translatePrompt.format(question=question))
        text = text.strip('"').strip()
        writeCache(key, text)
        return text or None
    except Exception as error:
        print(f"[query] could not translate, using the original question: {type(error).__name__}")
        return None
