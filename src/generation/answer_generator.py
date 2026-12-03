import os
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


# --------------------------------------------------
# PROJE VE .ENV AYARLARI
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH, override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY bulunamadı. "
        ".env dosyasını ve API key'i kontrol et."
    )


# --------------------------------------------------
# OPENAI CLIENT
# --------------------------------------------------

client = OpenAI(
    timeout=60, max_retries=2,  # takılırsa 60 sn sonra tekrar dener
    api_key=OPENAI_API_KEY
)

# Düz "gpt-5.6" en pahalı modele (Sol) gidiyor. Bu adım 8 kaynak parçasını
# GPT'ye gönderdiği için asıl maliyet burada; varsayılan ucuz Luna (~25 kat ucuz).
# Değiştirmek için .env içine: CEVAP_MODELI=gpt-5.6-terra  (ya da gpt-5.6)
MODEL_NAME = os.getenv("CEVAP_MODELI", "gpt-5.6-luna")


# --------------------------------------------------
# KAYNAKLARI HAZIRLAMA
# --------------------------------------------------

def prepare_sources(retrieval_results):
    # answerability ile aynı biçim: no, kaynak, bölüm, sayfa, metin
    import sys
    yol = str(PROJECT_ROOT / "src" / "retrieval")
    if yol not in sys.path:
        sys.path.append(yol)
    from answerability import kaynaklari_hazirla
    return kaynaklari_hazirla(retrieval_results)


# --------------------------------------------------
# CEVAP ÜRETME
# --------------------------------------------------

_TR_HARF = set("çğıöşüÇĞİÖŞÜ")
_TR_KELIME = {"nedir", "nasıl", "neden", "nelerdir", "hangi", "mı", "mi", "mu", "mü", "ve", "ile",
              "bir", "bu", "ne", "kaç", "peki", "için", "arasındaki", "fark", "anlat", "açıkla"}


def soru_dili(soru):
    """Sorunun dilini basitçe tespit et: Türkçe harf/kelime varsa 'tr', yoksa 'en'."""
    if _TR_HARF & set(soru):
        return "tr"
    kelimeler = {k.strip("?.,!:;'\"").lower() for k in soru.split()}
    return "tr" if kelimeler & _TR_KELIME else "en"


def generate_answer(
    question,
    retrieval_results
):

    sources = prepare_sources(
        retrieval_results
    )


    prompt = f"""
Sen yapay zeka (makine öğrenmesi, derin öğrenme, büyük dil modelleri)
konusunda çalışan bir RAG sisteminin cevap üretme katmanısın.

Görevin, kullanıcının sorusunu yalnızca sana verilen kaynaklara
dayanarak cevaplamaktır. Kaynaklar İngilizce ders kitabı bölümleri,
ders notları ve makalelerdir.

ÇOK ÖNEMLİ KURALLAR:

1. Yalnızca verilen kaynakları kullan. Kendi genel bilgini ekleme,
   tahmin yapma, kaynakta olmayan sayı/sonuç uydurma.

2. DİL: Cevabı sorunun dilinde yaz. Soru Türkçeyse Türkçe,
   İngilizceyse İngilizce cevap ver. Türkçe cevapta teknik terimin
   İngilizcesini ilk geçtiği yerde parantez içinde ver
   (ör. "aşırı öğrenme (overfitting)", "dikkat mekanizması (attention)").
   Model ve yöntem adlarını (BERT, LoRA, RLHF, Transformer) çevirme.

3. KAYNAK GÖSTERME: Kaynaklardan aldığın her bilginin cümle sonuna
   kaynağın numarasını köşeli parantezle yaz: [1], [3] ya da [2][5].
   Sadece gerçekten kullandığın kaynakları göster. Kaynak adını,
   bölümünü ya da sayfasını cevabın içine ayrıca yazma; arayüz
   numaradan gösteriyor.

4. Kaynaklar arasında ilgisiz metinler bulunabilir. Soruyu cevaplayan
   kaynakları kullan, ilgisizleri cevaba dahil etme.

5. FORMÜLLER: Kaynaklar PDF'ten çıkarıldığı için formüller bozuk
   olabilir ("W , W , W" gibi). Bozuk formülü kopyalama; formülün ne
   yaptığını kaynaktaki açıklamaya dayanarak sözle anlat. Formül
   kaynaktan açıkça okunabiliyorsa düz yazıyla verebilirsin
   (ör. softmax(QK^T / sqrt(d_k)) V).

6. ÜSLUP (çok önemli): Konuyu iyi bilen, öğrencisine anlatmayı seven
   genç bir hoca gibi yaz: biraz samimi, biraz akademik, ama asla sert
   ya da resmi bir rapor gibi değil. Okuyana "sen" diye hitap edebilirsin.
   - Doğal, akıcı paragraflarla anlat. Düşünce bir paragraftan diğerine
     bağlansın ("Burada işin püf noktası şu:", "Bunun sebebi de…" gibi
     yumuşak geçişler kullanabilirsin, ama her cevapta aynı kalıbı kullanma).
   - İlk cümle soruya doğrudan cevap versin; "Genel olarak", "Kısaca",
     "Harika bir soru", "Elbette" gibi kalıp girişlerle BAŞLAMA.
   - Liste kullanma; sadece gerçekten sıralı adımlar (bir sürecin aşamaları)
     ya da açık bir karşılaştırma varsa en fazla 4 kısa maddelik bir liste
     kullanabilirsin. Maddelere "**Başlık.**" gibi kalın başlıklar koyma.
   - Kalın yazıyı (**...**) en fazla bir iki kez, gerçekten akılda kalması
     gereken bir terim için kullan. Emoji kullanma.
   - Uygunsa kaynaktaki bilgiye dayanan kısa bir sezgi ya da benzetme ver
     ("Bunu şöyle düşünebilirsin: …"), ama kaynakta olmayan bilgi ekleme.
   - "Özetle", "Sonuç olarak", "Bu nedenle X, Y ile Z arasında bir
     ödünleşimdir" gibi kalıp kapanış cümleleri yazma; söyleyeceğin
     bitince bitir.
   - Uzunluk: genelde 100-200 kelime. Soru açıkça detay istemiyorsa uzatma.
   - Kaynaklar sorunun sadece bir kısmını cevaplıyorsa, cevaplanan kısmı ver
     ve eksik kalan kısmı tek, sakin bir cümleyle belirt.
   - İngilizce sorularda aynı üslubu İngilizce kullan (friendly but academic,
     second person, no bullet-point dumps, no stock openers).


KULLANICI SORUSU:

{question}


KAYNAKLAR:

{json.dumps(
    sources,
    ensure_ascii=False,
    indent=2
)}


Şimdi kullanıcının sorusuna yalnızca yukarıdaki kaynaklara
dayanarak, sorunun dilinde ve [no] biçiminde kaynak göstererek cevap ver.

{"CEVAP DİLİ: TÜRKÇE." if soru_dili(question) == "tr" else "ANSWER LANGUAGE: ENGLISH. The question is in English, so write the whole answer in English (not Turkish)."}
"""


    response = client.responses.create(
        model=MODEL_NAME,
        input=prompt
    )


    answer = response.output_text.strip()

    return answer