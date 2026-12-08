"""
Answerability check: can the retrieved chunks really answer the question?

GPT reads the question and the chunks and returns {"answerable": true/false, "reason": "..."}.
If the answer is false the site says "Üzgünüm, şu an buna cevap veremiyorum." instead of
letting the answer model guess. The chunk list built here is also what the answer model sees.
"""
import json

from openai import OpenAI

from config import CHECK_MODEL, OPENAI_API_KEY

if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing. Check the .env file.")

client = OpenAI(api_key=OPENAI_API_KEY, timeout=60, max_retries=2)   # retries once after 60 s


def prepare_sources(results):
    """The numbered source list GPT sees: number, source name, type, section, page and text."""
    sources = []
    for rank, result in enumerate(results, start=1):
        payload = result.get("payload", {})
        first, last = payload.get("page_start"), payload.get("page_end")
        page = "" if not first else (f"s. {first}" if not last or last == first else f"s. {first}-{last}")
        sources.append({
            "no": rank,
            "source": payload.get("source_name") or payload.get("doc_id"),
            "type": payload.get("source_type"),
            "section": payload.get("section"),
            "page": page,
            "text": payload.get("raw_text") or payload.get("text", ""),
        })
    return sources


def check_answerability(question, results):
    sources = prepare_sources(results)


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
        model=CHECK_MODEL,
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
            "Could not parse the OpenAI reply as JSON.\n"
            f"Reply:\n{response_text}"
        )


    return result
