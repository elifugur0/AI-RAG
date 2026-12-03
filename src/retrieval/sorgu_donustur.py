"""
Sorgu yeniden yazma (query rewriting)
=====================================

Kaynaklarımız (d2l, Jurafsky, CS229, makaleler) İngilizce. Kullanıcı ise
soruyu Türkçe ve günlük dille sorabilir ("model ezber yapıyorsa ne olur?").
Kaynakta bu konu "overfitting", "generalization", "regularization" gibi
terimlerle geçer. bge-m3 çok dilli olduğu için Türkçe soruyla da bir şeyler
bulur, ama BM25 kelime eşleşmesine baktığı için Türkçe soruyla İngilizce
metinde neredeyse hiçbir şey bulamaz.

Bu modül, aramadan ÖNCE soruyu GPT ile İngilizce teknik bir arama metnine çevirir.
Arama hem orijinal soruyla hem bu metinle yapılır, sonuçlar RRF ile birleştirilir.
Cevaplanabilirlik kontrolü ve cevap yazma yine ORİJİNAL soruyla yapılır;
çevrilmiş metin sadece aramada kullanılır.

Bir hata olursa (internet, zaman aşımı) sistem durmaz: orijinal soruyla devam eder.
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=30, max_retries=1)
MODEL_NAME = "gpt-5.6"

# ---- Disk önbelleği ----
# Aynı soru için GPT'ye ikinci kez gitmemek için çeviriler bu dosyada saklanır.
# Faydası: (1) testler tekrar çalıştırıldığında bu adım bedava, (2) farklı arama
# modelleri karşılaştırılırken hepsi AYNI İngilizce sorguyu kullanır (adil karşılaştırma).
# API_KAPALI=1 ise GPT hiç çağrılmaz: önbellekte yoksa orijinal soruyla devam edilir.
import json as _json
ONBELLEK_DOSYASI = PROJECT_ROOT / "data" / "sorgu_ceviri_onbellek.json"


def _onbellek_oku():
    try:
        return _json.loads(ONBELLEK_DOSYASI.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _onbellek_yaz(anahtar, deger):
    if not deger:
        return
    veri = _onbellek_oku()
    veri[anahtar] = deger
    ONBELLEK_DOSYASI.write_text(_json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf-8")


def _api_kapali():
    return os.getenv("API_KAPALI", "0") == "1"

PROMPT = """You prepare search queries for a retrieval system over English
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

Question: {soru}
English search text:"""


def arama_sorgusu_yaz(soru):
    """Soruyu İngilizce teknik arama metnine çevirir. Hata olursa None döner."""
    anahtar = f"cevir|{MODEL_NAME}|{soru}"
    kayitli = _onbellek_oku().get(anahtar)
    if kayitli or _api_kapali():
        return kayitli
    try:
        cevap = client.responses.create(model=MODEL_NAME, input=PROMPT.format(soru=soru))
        metin = (cevap.output_text or "").strip().strip('"').strip()
        _onbellek_yaz(anahtar, metin)
        return metin or None
    except Exception as hata:  # internet / zaman aşımı vb.: orijinal soruyla devam
        print(f"[sorgu_donustur] çevrilemedi, orijinal soru kullanılacak: {type(hata).__name__}")
        return None


TAMAMLA_PROMPT = """Bir yapay zeka (makine öğrenmesi, derin öğrenme, LLM) sohbet asistanına gelen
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
{gecmis}

Son soru: {soru}
Tek başına anlaşılır soru:"""


def soruyu_tamamla(soru, gecmis):
    """gecmis: [{"soru": ..., "cevap": ...}, ...] (eskiden yeniye). Hata olursa None."""
    satirlar = []
    for t in gecmis[-2:]:
        satirlar.append(f"Kullanıcı: {str(t.get('soru', ''))[:500]}")
        if t.get("cevap"):
            satirlar.append(f"Asistan: {str(t.get('cevap'))[:600]}")
    if not satirlar:
        return None
    anahtar = f"tamamla|{MODEL_NAME}|{' / '.join(satirlar)}|{soru}"
    kayitli = _onbellek_oku().get(anahtar)
    if kayitli or _api_kapali():
        return kayitli
    try:
        cevap = client.responses.create(model=MODEL_NAME,
                                        input=TAMAMLA_PROMPT.format(gecmis="\n".join(satirlar), soru=soru))
        metin = (cevap.output_text or "").strip().strip('"').strip()
        _onbellek_yaz(anahtar, metin)
        return metin or None
    except Exception as hata:
        print(f"[sorgu_donustur] soru tamamlanamadı, olduğu gibi kullanılacak: {type(hata).__name__}")
        return None


if __name__ == "__main__":
    for s in ["Model eğitim verisini ezberlerse ne olur?",
              "LoRA ile ince ayar neden daha ucuz?",
              "How does BERT use masked language modeling?"]:
        print(s, "\n  ->", arama_sorgusu_yaz(s), "\n")
