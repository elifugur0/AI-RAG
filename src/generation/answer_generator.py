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

6. CEVAP BİÇİMİ:
   - İlk cümle soruya doğrudan cevaptır: "X nedir?" sorusunda tanım,
     evet/hayır sorusunda "**Evet.**" / "**Hayır.**", sayı soruluyorsa
     o sayı. "Genel olarak", "duruma göre" gibi kaçamak girişler kullanma.
   - Sonra kısa bir açıklama: nasıl çalıştığı ya da neden önemli olduğu.
     Gerekirse en fazla 4 maddelik liste kullan.
   - Karşılaştırma sorularında farkları madde madde ver.
   - Toplam cevap genelde 80-200 kelime olsun; soru açıkça detay
     istemiyorsa uzatma.
   - Kaynaklar sorunun sadece bir kısmını cevaplıyorsa, cevaplanan kısmı
     ver ve hangi kısım için kaynakta bilgi olmadığını tek cümleyle söyle.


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
"""


    response = client.responses.create(
        model=MODEL_NAME,
        input=prompt
    )


    answer = response.output_text.strip()

    return answer