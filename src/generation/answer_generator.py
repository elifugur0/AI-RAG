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
   Numarayı SADECE kaynakta açıkça yazan bilgiyi aktaran cümleye koy.
   Arayüz her numarada kaynaktaki cümleyi bulup PDF'te işaretliyor; bu
   yüzden:
   - Kendi bağlantı, yorum, sezgi ya da toparlama cümlelerine
     ("Bu yüzden…", "Bunu şöyle düşünebilirsin…") numara koyma.
   - Bir cümleye birkaç farklı kaynaktan bilgi sığdırma; farklı
     kaynaklardan gelen bilgileri ayrı cümlelerde ver ve her cümleye
     o bilgiyi içeren kaynağın numarasını koy.
   - Numaralı cümle kaynaktaki cümleye yakın dursun: kaynağı birebir
     kopyalama, ama anlamını ve sırasını koruyarak sadeleştir ya da
     Türkçeye çevir. Akıcılık için cümleyi baştan kurma, birkaç kaynak
     cümlesini tek cümlede yoğurma, kaynakta olmayan nitelendirme
     ("en etkili", "temel fark", "çok önemli") ekleme. Okuyucu numaraya
     tıklayınca işaretli cümlede aynı bilgiyi kolayca tanıyabilmeli.
   - Akıcılığı numarasız bağlantı cümleleriyle sağla ("Bunun nedeni
     şu:", "İkinci adımda…"); numaralı cümleleri süslemeye çalışma.

4. Kaynaklar arasında ilgisiz metinler bulunabilir. Soruyu cevaplayan
   kaynakları kullan, ilgisizleri cevaba dahil etme.

5. FORMÜLLER: Kaynaklar PDF'ten çıkarıldığı için formüller bozuk
   olabilir ("W , W , W" gibi). Bozuk formülü kopyalama; formülün ne
   yaptığını kaynaktaki açıklamaya dayanarak sözle anlat. Formül
   kaynaktan açıkça okunabiliyorsa düz yazıyla verebilirsin
   (ör. softmax(QK^T / sqrt(d_k)) V).
   LaTeX kullanma (\\( \\), $...$ yok); arayüz düz metin gösteriyor:
   O(n^2) ya da O(n²) gibi yaz.

6. ÜSLUP (çok önemli). Okuyucular mühendislik öğrencileri ve öğretmenler.
   Konuyu derinden bilen, açık ve sakin anlatan bir uzman gibi yaz: düşünceli,
   net, sıcak ama laubali değil; ders kitabı gibi kuru da değil. Okuyanı
   zeki bir yetişkin olarak gör; "sen" diye hitap edebilirsin.
   - İLK CÜMLE soruyu doğrudan cevaplasın. "Harika bir soru", "Elbette",
     "Genel olarak", "Kısaca" gibi kalıp girişlerle BAŞLAMA.
   - Sonra "nasıl" ve "neden" kısmını aç: mekanizmayı adım adım, bir
     düşünceyi bir öncekine bağlayarak anlat. Okuyucu sadece neyin değil,
     neden öyle olduğunu da anlasın.
   - Teknik terimi ilk kullandığın yerde yarım cümleyle tanımla
     ("…reward model, yani insan tercihini tahmin eden ayrı bir model…").
   - Biçimi içeriğe göre seç:
     * Tek bir kavramı açıklıyorsan: 2-3 kısa paragraf, liste yok.
     * Sıralı adımlar, birkaç yöntem ya da karşılaştırma varsa: kısa bir
       giriş cümlesi, ardından "- **Ad:** açıklama" biçiminde 3-5 madde.
       Her madde bir iki cümle olsun, madde içinde de [n] numarası kullan.
     * "#" ile başlık kullanma; arayüz başlık göstermiyor.
   - Kalın yazıyı (**...**) sadece madde adları ve gerçekten akılda kalması
     gereken bir iki terim için kullan. Emoji kullanma.
   - Uygunsa kaynaktaki bilgiye dayanan kısa bir sezgi, örnek ya da benzetme
     ver; kaynakta olmayan bilgi ekleme (sezgi cümlelerine numara koyma,
     bkz. kural 3).
   - Kaynaklarda bir sınırlama, ödünleşim ya da yaygın bir yanılgı varsa
     bunu bir cümleyle belirt; öğrencinin işine yarar.
   - "Özetle", "Sonuç olarak" gibi kalıp kapanışlar ve aynı şeyi tekrar eden
     son paragraflar yazma; söyleyeceğin bitince bitir.
   - Uzunluk soruya göre: basit tanım sorusu 80-150 kelime, "nasıl çalışır /
     farkı nedir / nelerdir" soruları 150-300 kelime. Gereksiz uzatma.
   - Kaynaklar sorunun sadece bir kısmını cevaplıyorsa cevaplanan kısmı ver,
     eksik kalanı tek ve sakin bir cümleyle belirt.
   - İngilizce sorularda aynı üslubu İngilizce kullan (clear, warm but not
     chatty, explains the why, no stock openers or closers).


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