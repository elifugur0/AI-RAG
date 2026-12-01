# Öğretmen Mevzuat Asistanı

Öğretmenlerle ilgili kanun ve yönetmeliklerden, günlük dille sorulan sorulara **madde numarası göstererek** cevap veren Türkçe bir RAG (Retrieval-Augmented Generation) sohbet asistanı. Cevabı kaynaklarda bulamazsa uydurmak yerine reddeder.

Bitirme projesi — Ankara Bilim Üniversitesi.

## Ne yapıyor?

- **37 belge:** 31 kanun (7528 Öğretmenlik Mesleği Kanunu, 657 Devlet Memurları Kanunu, 1739 Millî Eğitim Temel Kanunu vb.), 5 MEB yönetmeliği ve 8. Dönem Toplu Sözleşme
- **1865 parça:** Belgeler madde, fıkra ve bent sınırlarından bölünür; her parça hangi belgenin hangi maddesi olduğunu bilir
- **Madde atıflı cevap:** İlk cümle net hüküm (Evet / Hayır / sayı), ardından dayanak madde
- **Takip soruları:** "Peki mazeret varsa?" gibi sorular önceki soruya bakılarak anlaşılır
- **Uydurma yok:** Kaynakta cevap yoksa sistem reddeder ve hangi maddelere baktığını gösterir

## Nasıl çalışıyor?

```
Hazırlık (bir kez)                         Her soruda
──────────────────                         ──────────
PDF'ler (mevzuat.gov.tr)                   Soru
   ↓  pdfplumber / Tesseract OCR              ↓  soruyu tamamla (son 2 soru-cevap, GPT)
Madde bazlı parçalayıcı                       ↓  mevzuat diline çevir (GPT)
   ↓  1865 parça                              ↓  hibrit arama: bge-m3 + BM25 → RRF → 30 aday
bge-m3 vektörleri (Qdrant) + BM25  ───────►   ↓  reranker (bge-reranker-v2-m3) → en iyi 8 parça
                                              ↓  cevaplanabilir mi? (GPT)
                                           Cevap (hüküm + madde no)  /  Ret (neden + bakılan maddeler)
```

Aynı anlamda bir soru daha önce cevaplandıysa arama ve GPT adımları atlanır, kayıtlı cevap döner (soru önbelleği).

| Katman | Kullanılan |
| --- | --- |
| PDF okuma | pdfplumber (dipnotlar yazı boyutundan ayıklanır), Tesseract OCR (taranmış PDF) |
| Parçalama | Kendi madde bazlı parçalayıcımız: `src/mevzuat_hazirla.py` |
| Anlam araması | BAAI/bge-m3 embedding + Qdrant (yerel mod, Docker gerekmez) |
| Kelime araması | BM25 + Türkçe kök bulma + rakam→yazı (19 → on dokuz) |
| Birleştirme | Reciprocal Rank Fusion (RRF) |
| Yeniden sıralama | BAAI/bge-reranker-v2-m3 (cross-encoder) |
| Sorgu dönüştürme, kontrol, cevap | OpenAI GPT |
| Arayüz | Flask REST API + HTML/CSS/JavaScript |
| Soru önbelleği | SQLite + bge-m3 benzerliği (ayrıntı: `docs/SORU_ONBELLEGI.md`) |

## Kurulum (Mac)

```bash
cd education-RAG
cp .env.example .env        # .env içine OPENAI_API_KEY yaz
bash kur.sh                 # sanal ortam + paketler + Qdrant yüklemesi (bir kez)
```

İlk kurulumda bge-m3 (~2.3 GB), ilk soruda reranker (~2.3 GB) modeli bir kez iner. Ayrıntılar: [KURULUM.md](KURULUM.md)

## Çalıştırma

```bash
source venv_mac/bin/activate
python app.py
```

Tarayıcıda: http://127.0.0.1:5001

API olarak da kullanılabilir:

```bash
curl -X POST http://127.0.0.1:5001/api/sor \
  -H "Content-Type: application/json" \
  -d '{"soru": "Okul müdürü kaç yıllığına görevlendirilir?"}'
```

## Test

```bash
python tests/zorluk_testi.py mevzuat_bge
```

`tests/zorluk_sorulari.json` içinde kolaydan çok zora 27 soru var: cevabı mevzuatta olan 25 soru ve cevabı olmayan 2 **tuzak soru** (sistemin bunları reddetmesi gerekir). Sonuçlar `tests/zorluk_sonuclari_<yöntem>.json` dosyasına yazılır.

| Aşama | Sonuç |
| --- | --- |
| mxbai embedding (sadece 7528) | 16/18 |
| bge-m3 embedding (sadece 7528) | 18/18 |
| 37 belge, yeni soru seti | 22/25 |
| Rakam→yazı, kardeş parça ekleme | 24/25 |
| Sorgu dönüştürme + reranker + sohbet hafızası | 25/25, tuzak sorular reddedildi |

Test ya da Qdrant yüklemesi yapmadan önce `app.py`'yi kapatın: yerel Qdrant klasörü aynı anda tek programa açılabilir.

## Mevzuatı güncelleme

1. Yeni PDF'i `data/pdfs/` klasörüne koyun (yönetmelikler `Y_` ile başlar, ör. `Y_atama_yer_degistirme.pdf`).
2. Parçaları yeniden üretin: `python src/mevzuat_hazirla.py` → `data/chunks/mevzuat_chunks.json` ve `mevzuat_rapor.txt`
3. Qdrant'a yükleyin: `python src/vector_db/qdrant_uploader.py mevzuat_bge`

## Klasör yapısı

```
app.py                          Flask sunucusu ve /api/sor uç noktası
templates/index.html            Sohbet arayüzü
templates/db.html               Soru önbelleği tablo görünümü (/db)
src/mevzuat_hazirla.py          PDF → madde bazlı parçalar
src/retrieval/
  retrieval_pipeline.py         Arama + cevap akışının tamamı (ask_question)
  turkce.py                     Türkçe küçültme, kök, rakam→yazı
  sorgu_donustur.py             Günlük dil → mevzuat dili; takip sorusunu tamamlama
  reranker.py                   Cross-encoder ile yeniden sıralama
  answerability.py              Kaynaklarda cevap var mı kontrolü
  soru_onbellek.py              Soru önbelleği: benzer eski soruya kayıtlı cevap
src/generation/answer_generator.py   Madde atıflı cevap üretimi
src/vector_db/                  Qdrant koleksiyonları ve yükleme
src/chunking/                   Karşılaştırma için denenen parçalayıcılar (LangChain, Chonkie, semantic)
data/pdfs/                      Kaynak PDF'ler
data/chunks/                    Üretilen parçalar
tests/                          Zorluk testi ve sonuçları
docs/                           Ek dokümanlar (soru önbelleği)
```

## Sınırlamalar

- Sorgu dönüştürme, kontrol ve cevap adımları OpenAI API'ye bağlıdır (internet ve maliyet).
- Mevzuat güncellemesi elle yapılır; sadece `data/pdfs` içindeki belgeler bilinir.
- Bir soru yaklaşık 10-25 saniye sürer.
- Cevaplar bilgilendirme amaçlıdır, hukuki danışmanlık yerine geçmez. Resmî Gazete ve mevzuat.gov.tr'deki metinler esastır.
