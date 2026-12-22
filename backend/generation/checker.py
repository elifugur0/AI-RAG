import json

from openai import OpenAI

from config import checkModel, openaiApiKey

if not openaiApiKey:
    raise ValueError("OPENAI_API_KEY is missing. Check the .env file.")

client = OpenAI(api_key=openaiApiKey, timeout=60, max_retries=2)


# gpt'ye gidecek kaynak listesini hazırla
def prepareSources(results):
    sources = []
    rank = 0
    for result in results:
        rank = rank + 1
        payload = result.get("payload", {})
        first = payload.get("page_start")
        last = payload.get("page_end")

        if not first:
            page = ""
        elif not last or last == first:
            page = f"s. {first}"
        else:
            page = f"s. {first}-{last}"

        sources.append({
            "no": rank,
            "source": payload.get("source_name") or payload.get("doc_id"),
            "type": payload.get("source_type"),
            "section": payload.get("section"),
            "page": page,
            "text": payload.get("raw_text") or payload.get("text", ""),
        })
    return sources


# kaynaklarda cevap var mı, yoksa reddedelim mi
def checkAnswerability(question, results):
    sources = prepareSources(results)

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
13. out_of_scope: Soru yapay zeka, makine öğrenmesi, derin öğrenme,
    dil modelleri ya da bunların kullanımı ve uygulamaları
    konusunun TAMAMEN dışındaysa (hava durumu, spor, yemek,
    yapay zekayla ilgisi olmayan genel bilgi vb.) true ver.
    Soru bu konuyla ilgiliyse ama kaynaklar cevaplamıyorsa false ver.
    Emin değilsen false ver.

KULLANICI SORUSU:

{question}

KAYNAKLAR:

{json.dumps(sources, ensure_ascii=False, indent=2)}

Sadece aşağıdaki JSON formatında cevap ver:

{{
    "answerable": true veya false,
    "out_of_scope": true veya false,
    "reason": "Kararın kısa açıklaması"
}}
"""

    response = client.responses.create(
        model=checkModel,
        input=prompt
    )

    responseText = response.output_text.strip()

    if responseText.startswith("```"):
        responseText = responseText.replace("```json", "")
        responseText = responseText.replace("```", "")
        responseText = responseText.strip()

    try:
        result = json.loads(responseText)
    except json.JSONDecodeError:
        raise ValueError(
            "Could not parse the OpenAI reply as JSON.\n"
            f"Reply:\n{responseText}"
        )

    return result
