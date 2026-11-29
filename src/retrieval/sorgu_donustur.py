"""
Sorgu yeniden yazma (query rewriting)
=====================================

Kullanıcı soruyu günlük dille sorar ("hemen tayin isteyebilir mi?"),
kanun ise kendi diliyle yazar ("1 yıl süreyle yer değiştiremezler").
Arama bu yüzden doğru maddeyi bulamayabilir.

Bu modül, aramadan ÖNCE soruyu GPT ile mevzuat diline çevirir.
Arama hem orijinal soruyla hem çevrilmiş soruyla yapılır, sonuçlar birleştirilir.
GPT'nin cevap yazma ve "cevaplanabilir mi" kararı yine ORİJİNAL soruyla yapılır;
çevrilmiş soru sadece aramada kullanılır.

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

PROMPT = """Sen Türk eğitim mevzuatında (Öğretmenlik Mesleği Kanunu, Devlet Memurları Kanunu,
Millî Eğitim Bakanlığı yönetmelikleri, toplu sözleşme) arama yapan bir sistemin
sorgu hazırlayıcısısın.

Görevin: Kullanıcının günlük dille yazdığı soruyu, kanun ve yönetmelik metinlerinde
geçen resmî ifadelerle yeniden yazmak. Bu metin sadece arama için kullanılacak.

Kurallar:
- Cevabı YAZMA, tahmin etme. Sayı, süre, madde numarası UYDURMA.
- Günlük kelimelerin mevzuattaki karşılığını kullan
  (tayin -> yer değiştirme / atama, maaş -> aylık, işe başlamak -> göreve başlamak,
  kadroya geçmek -> kadrolarına atanma, müdür -> yönetici, gelmemek -> katılmamak).
- Sorudaki kişi, durum ve sayıları koru.
- Soruda zaman ifadesi varsa (hemen, atandıktan sonra, ne zaman, kaç yıl sonra)
  bunun mevzuattaki karşılığı olan süre yasağını ara: "... süreyle yer değiştiremez",
  "... yıl geçmeden", "en az ... yıl görev yapmış olmak" gibi ifadeler ekle.
- Kişinin nasıl o duruma geldiğini de yaz (ör. kadrolu öğretmenliğe geçen sözleşmeli
  öğretmen -> "sözleşmeli öğretmenlerin öğretmen kadrolarına atanması").
- Mevzuatta bu konunun geçebileceği 3-6 anahtar ifadeyi de ekle.
- Tek paragraf, en fazla 60 kelime. Başka hiçbir şey yazma.

Soru: {soru}
Mevzuat diliyle arama metni:"""


def mevzuat_diline_cevir(soru):
    """Soruyu mevzuat diline çevirir. Hata olursa None döner."""
    try:
        cevap = client.responses.create(model=MODEL_NAME, input=PROMPT.format(soru=soru))
        metin = (cevap.output_text or "").strip().strip('"').strip()
        return metin or None
    except Exception as hata:  # internet / zaman aşımı vb.: orijinal soruyla devam
        print(f"[sorgu_donustur] çevrilemedi, orijinal soru kullanılacak: {type(hata).__name__}")
        return None


TAMAMLA_PROMPT = """Bir mevzuat sohbet asistanına gelen son soruyu, önceki konuşmaya bakarak
TEK BAŞINA anlaşılır bir soruya dönüştür.

Kurallar:
- Son soru zaten tek başına anlaşılırsa (yeni bir konuysa) AYNEN geri yaz.
- Son soru önceki konuşmaya dayanıyorsa ("peki", "bu durumda", "o zaman", "bu",
  "onlar", eksik özne vb.) eksik kişiyi, durumu ve konuyu önceki SORULARDAN tamamla.
- Önceki cevaplardaki bilgileri (süre, madde no, sonuç) soruya EKLEME; cevabı
  tahmin etme. Sadece neyin sorulduğunu netleştir.
- Kullanıcının günlük dilini koru, tek cümle yaz. Başka hiçbir şey yazma.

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
    try:
        cevap = client.responses.create(model=MODEL_NAME,
                                        input=TAMAMLA_PROMPT.format(gecmis="\n".join(satirlar), soru=soru))
        metin = (cevap.output_text or "").strip().strip('"').strip()
        return metin or None
    except Exception as hata:
        print(f"[sorgu_donustur] soru tamamlanamadı, olduğu gibi kullanılacak: {type(hata).__name__}")
        return None


if __name__ == "__main__":
    for s in ["Kadrolu öğretmenliğe atanan biri hemen başka bir yere tayin isteyebilir mi?",
              "Öğretmen maaşından kesinti yapılır mı?"]:
        print(s, "\n  ->", mevzuat_diline_cevir(s), "\n")
