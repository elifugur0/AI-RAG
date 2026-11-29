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

MODEL_NAME = "gpt-5.6"



def check_answerability(question, retrieval_results):

    sources = []

    for rank, result in enumerate(retrieval_results, start=1):

        payload = result.get("payload", {})

        source = {
            "rank": rank,
            "law_name": payload.get("law_name"),
            "article_label": payload.get("article_label") or f"Madde {payload.get('article_number')}",
            "article_number": payload.get("article_number"),
            "article_title": payload.get("article_title"),
            "text": payload.get("text", "")
        }

        sources.append(source)


    prompt = f"""
Sen bir Türk eğitim mevzuatı RAG sisteminde
answerability kontrolü yapan bir değerlendirme katmanısın.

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

    print("=" * 80)
    print("ANSWERABILITY TEST")
    print("=" * 80)

    test_question = (
        "Öğretmen adaylarına ücretsiz yemek verilir mi?"
    )


    test_results = [
        {
            "payload": {
                "law_name": "ogretmenlikKanunu.pdf",
                "article_number": "14",
                "article_title":
                    "Öğretmen adaylarına ilişkin mali ve sosyal hükümler",
                "text": (
                    "Öğretmen adaylarından askerlik yükümlülüğü "
                    "bulunanların askerlik hizmetleri, Akademideki "
                    "eğitimleri süresince ertelenir. "
                    "Öğretmen adayları hazırlık eğitim sürelerinde "
                    "genel sağlık sigortalısı sayılırlar."
                )
            }
        }
    ]


    result = check_answerability(
        question=test_question,
        retrieval_results=test_results
    )


    print("\nSoru:")
    print(test_question)

    print("\nAnswerable:")
    print(result.get("answerable"))

    print("\nReason:")
    print(result.get("reason"))