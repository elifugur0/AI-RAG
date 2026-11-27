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
    api_key=OPENAI_API_KEY
)

MODEL_NAME = "gpt-5.6"


# --------------------------------------------------
# KAYNAKLARI HAZIRLAMA
# --------------------------------------------------

def prepare_sources(retrieval_results):

    sources = []

    for rank, result in enumerate(
        retrieval_results,
        start=1
    ):

        payload = result.get(
            "payload",
            {}
        )

        source = {
            "rank": rank,
            "law_name": payload.get(
                "law_name"
            ),
            "article_number": payload.get(
                "article_number"
            ),
            "article_title": payload.get(
                "article_title"
            ),
            "text": payload.get(
                "text",
                ""
            )
        }

        sources.append(source)

    return sources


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
Sen Türk eğitim mevzuatı hakkında çalışan
bir RAG sisteminin cevap üretme katmanısın.

Görevin, kullanıcının sorusunu yalnızca
sana verilen kaynaklara dayanarak cevaplamaktır.

ÇOK ÖNEMLİ KURALLAR:

1. Yalnızca verilen kaynakları kullan.

2. Kendi genel bilgini kullanma.

3. Kaynaklarda bulunmayan bilgi ekleme.

4. Tahmin yapma.

5. Kaynaklardaki bilgiyi kullanıcıya
   açık, anlaşılır ve doğal Türkçe ile aktar.

6. Sorunun cevabını mümkün olduğunca
   doğrudan ver.

7. Gereksiz şekilde uzun cevap verme.

8. Cevabın dayandığı madde numarası
   kaynaklarda mevcutsa cevapta belirt.

9. Kaynakta açıkça yer almayan bir sonucu
   kesin bir bilgi gibi sunma.

10. Kaynaklar arasında ilgisiz metinler
    bulunabilir. Soruyu cevaplayan kaynakları
    kullan, ilgisiz kaynakları cevaba dahil etme.


KULLANICI SORUSU:

{question}


KAYNAKLAR:

{json.dumps(
    sources,
    ensure_ascii=False,
    indent=2
)}


Şimdi kullanıcının sorusuna yalnızca
yukarıdaki kaynaklara dayanarak cevap ver.
"""


    response = client.responses.create(
        model=MODEL_NAME,
        input=prompt
    )


    answer = response.output_text.strip()

    return answer