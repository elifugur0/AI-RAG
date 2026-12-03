import os
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH, override=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


if not OPENAI_API_KEY:
    raise ValueError(
        "OPENAI_API_KEY bulunamadı. "
        ".env dosyasını ve API key'i kontrol et."
    )


client = OpenAI(api_key=OPENAI_API_KEY, timeout=60, max_retries=2)  # takılırsa 60 sn sonra tekrar dener

# Düz "gpt-5.6" en pahalı modele (Sol) gidiyor. Bu adım 8 kaynak parçasını
# GPT'ye gönderdiği için asıl maliyet burada; varsayılan ucuz Luna (~25 kat ucuz).
# Değiştirmek için .env içine: KONTROL_MODELI=gpt-5.6-terra  (ya da gpt-5.6)
MODEL_NAME = os.getenv("KONTROL_MODELI", "gpt-5.6-luna")



def kaynaklari_hazirla(retrieval_results):
    """GPT'ye gidecek kaynak listesi: numara, kaynak adı, bölüm, sayfa ve metin."""
    sources = []
    for rank, result in enumerate(retrieval_results, start=1):
        payload = result.get("payload", {})
        bas, son = payload.get("page_start"), payload.get("page_end")
        sayfa = "" if not bas else (f"s. {bas}" if not son or son == bas else f"s. {bas}-{son}")
        sources.append({
            "no": rank,
            "kaynak": payload.get("source_name") or payload.get("doc_id"),
            "tur": payload.get("source_type"),
            "bolum": payload.get("section"),
            "sayfa": sayfa,
            "metin": payload.get("raw_text") or payload.get("text", ""),
        })
    return sources


def check_answerability(question, retrieval_results):

    sources = kaynaklari_hazirla(retrieval_results)


    prompt = f"""
Sen yapay zeka (makine öğrenmesi, derin öğrenme, büyük dil modelleri)
konusunda çalışan bir RAG sisteminde answerability kontrolü yapan
bir değerlendirme katmanısın.

Kaynaklar İngilizce ders kitabı bölümleri, ders notları ve makalelerdir.
Soru Türkçe ya da İngilizce olabilir; dil farkı tek başına ret sebebi değildir.
PDF'ten çıkarıldıkları için formüller bozuk görünebilir; formülün yanındaki
açıklama metni yeterliyse kaynak kullanılabilir.

Görevin:

Kullanıcının sorusunun cevabının verilen kaynaklardan
açıkça çıkarılıp çıkarılamayacağını belirlemek.

ÇOK ÖNEMLİ KURALLAR:

1. Yalnızca verilen kaynakları kullan.
2. Kendi genel bilgini kullanma.
3. Kaynaklarda açıkça bulunmayan bilgileri tahmin etme.
4. Kaynağın soruyla aynı konu hakkında olması yeterli değildir.
5. Sorunun cevabı kaynaklardan açıkça çıkarılabiliyorsa
   answerable değerini true yap.
6. Sorunun cevabı kaynaklardan çıkarılamıyorsa
   answerable değerini false yap.
7. Bir şeyin kaynaklarda belirtilmemesi,
   onun olmadığı anlamına gelmez.
8. KISMİ CEVAP: Kaynaklar sorunun en olası / yaygın
   durumunu (ya da bir kısmını) açıkça cevaplıyorsa,
   diğer durumlar için hüküm olmasa bile answerable
   true olsun. "Kaynaklar her durumu kapsamıyor"
   tek başına ret sebebi DEĞİLDİR; cevap katmanı
   hangi durum için geçerli olduğunu belirtecek.
   Bu durumda reason alanına kapsamı yaz.
9. Sadece hiçbir kaynak sorunun hiçbir durumunu
   açıkça cevaplamıyorsa false ver.
10. Kavram soruları ("X nedir?", "X nasıl çalışır?",
    "X ile Y farkı ne?") için kaynaklarda kavramın
    tanımı ya da açıklaması varsa true ver.
11. Kaynaklarda olmayan güncel bilgiler (en yeni model,
    bugünkü fiyat, belirli bir şirketin son sürümü vb.)
    soruluyorsa false ver.
12. reason alanını Türkçe yaz.

KULLANICI SORUSU:

{question}

KAYNAKLAR:

{json.dumps(sources, ensure_ascii=False, indent=2)}

Sadece aşağıdaki JSON formatında cevap ver:

{{
    "answerable": true veya false,
    "reason": "Kararın kısa açıklaması"
}}
"""


    response = client.responses.create(
        model=MODEL_NAME,
        input=prompt
    )


    response_text = response.output_text.strip()

    if response_text.startswith("```"):
        response_text = response_text.replace("```json", "")
        response_text = response_text.replace("```", "")
        response_text = response_text.strip()


    try:
        result = json.loads(response_text)

    except json.JSONDecodeError:

        raise ValueError(
            "OpenAI cevabı JSON formatına dönüştürülemedi.\n"
            f"Gelen cevap:\n{response_text}"
        )


    return result



if __name__ == "__main__":

    test_question = "LoRA neden tam fine-tuning'den daha az bellek kullanır?"
    test_results = [{"payload": {
        "source_name": "LoRA: Low-Rank Adaptation of Large Language Models",
        "section": "1 Introduction", "page_start": 1, "page_end": 2,
        "raw_text": ("We propose Low-Rank Adaptation, or LoRA, which freezes the pretrained "
                     "model weights and injects trainable rank decomposition matrices into each "
                     "layer of the Transformer architecture, greatly reducing the number of "
                     "trainable parameters for downstream tasks."),
    }}]
    result = check_answerability(question=test_question, retrieval_results=test_results)
    print("Soru:", test_question)
    print("Answerable:", result.get("answerable"))
    print("Reason:", result.get("reason"))
