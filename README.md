# Yapay Zeka Kaynak Asistanı (RAG [A1])

Makine öğrenmesi, derin öğrenme ve büyük dil modelleri (LLM) hakkında **Türkçe ya da İngilizce** sorulan sorulara, ders kitapları ve makalelerden **kaynak göstererek** cevap veren bir RAG (Retrieval-Augmented Generation) sohbet asistanı. Cevabın geldiği cümleyi kaynak PDF'te sarıyla işaretleyerek gösterir; cevabı kaynaklarda bulamazsa uydurmak yerine reddeder.

Hedef kitle mühendislik öğrencileri ve öğretmenler. Arama modeli (bge-m3), kendi kaynaklarımızdan üretilen ~6400 soruyla **fine-tune** edildi.

Bitirme projesi — Ankara Bilim Üniversitesi.

## Kapsam

Sistem şu konulardaki sorulara cevap verir:

1. **Temeller:** makine öğrenmesi ve derin öğrenme, modelin nasıl öğrendiği, overfitting, optimizasyon
2. **LLM'ler nasıl çalışır:** token, embedding, Transformer ve attention, ön eğitim, fine-tuning, RLHF/DPO, ölçekleme
3. **Nasıl kullanılır:** prompt yazma, chain-of-thought, RAG, araç kullanan ajanlar
4. **Kullanım alanları:** eğitim, yazılım, tıp, bilim; görsel üretme ve anlama, konuşma tanıma
5. **Sınırlar ve sorumlu kullanım:** halüsinasyon, önyargı, güvenlik ve hizalama, yapay zeka metnini tespit etme
6. **Büyük modeller pratikte nasıl eğitilir:** dağıtık eğitim, bellek tasarrufu, quantization, LoRA/QLoRA, hızlı çıkarım

Kapsam dışı: güncel fiyatlar, haberler ve kaynaklarda olmayan yeni gelişmeler (sistem bunları reddeder).

## Kaynaklar

**193 belge, 15.962 parça:**

- *Dive into Deep Learning* (7 bölüm) ve Jurafsky & Martin, *Speech and Language Processing* (7 bölüm)
- Stanford CS229 ders notları
- 2012–2025 arası **178 makale**: Attention Is All You Need, BERT, GPT-1/2/3/4, Scaling Laws, Chinchilla, InstructGPT, LoRA, QLoRA, DPO, Constitutional AI, Llama 1-2-3, DeepSeek-R1, Chain-of-Thought, ReAct, prompt mühendisliği derlemeleri, halüsinasyon ve önyargı derlemeleri, Megatron-LM, ZeRO, FlashAttention, CLIP, DALL-E, difüzyon modelleri, Whisper…

Makalelerin listesi (arXiv numarası, başlık, kurum, yıl): `data/papers.json`. PDF'ler telif nedeniyle repoda değil; kurulumda GitHub Release'ten ve arXiv'den indirilir.

## Ne yapıyor?

- **Kaynaklı cevap:** Cevaptaki her bilgi `[1]`, `[2]` gibi numaralarla kaynağa bağlanır. Numaralar okuma sırasıyla verilir; aynı bölümden gelen parçalar tek kaynakta birleşir. Numaralar yalnızca kaynakta açıkça yazan bilgiye konur, yorum ve bağlantı cümleleri numarasızdır.
- **PDF'te cümle vurgusu:** Bir numaraya ya da alttaki kaynak etiketine tıklayınca kaynak PDF sağ panelde açılır ve cevabın geldiği cümle sarıyla işaretlenir (çok dilli cross-encoder ile cümle eşleştirme, ek API maliyeti yok). Emin olunamazsa yanlış yeri boyamak yerine ilgili sayfa açılır.
- **İki dilli:** Kaynaklar İngilizce; soru Türkçe ya da İngilizce olabilir, cevap sorunun dilinde yazılır. Türkçe cevapta teknik terimin İngilizcesi parantez içinde verilir.
- **Çok parçalı sorular:** "Overfitting nedir, nasıl anlaşılır ve nasıl önlenir?" gibi sorular alt sorulara bölünüp her biri ayrı aranır.
- **Takip soruları:** "Peki neden daha az bellek kullanıyor?" gibi sorular önceki soruya bakılarak tamamlanır.
- **Uydurma yok:** Kaynakta cevap yoksa sistem nedenini söyleyerek reddeder (ör. "GPT-5'in API fiyatı ne kadar?").
- **Soru önbelleği:** Anlamca aynı bir soru daha önce sorulduysa kayıtlı cevap saniyeler içinde döner (`/db` sayfasından görülebilir).
- **Arayüz:** kaynak kitaplığı (Library), sistemin nasıl çalıştığını anlatan sayfa (How it works), her cevapta arama adımları (Search steps), sayfa yenilense de korunan sohbet.

## Nasıl çalışıyor?

```
Hazırlık (bir kez)                           Her soruda
──────────────────                           ──────────
Kitap bölümleri + makaleler (PDF)            Soru (TR / EN)
   ↓  başlık/bölüm bazlı parçalayıcı            ↓  takip sorusuysa tamamla (son 2 soru-cevap, GPT)
   ↓  15.962 parça (kaynak + bölüm + sayfa)     ↓  çok parçalıysa alt sorulara böl (GPT)
fine-tune bge-m3 vektörleri (Qdrant) + BM25 ►   ↓  hibrit arama: bge-m3 + BM25 → RRF → 30 aday
                                                ↓  reranker (bge-reranker-v2-m3) → en iyi parçalar
                                                ↓  + aynı bölümün komşu parçaları (en fazla 12)
                                                ↓  cevaplanabilir mi? (GPT)
                                             Cevap ([n] kaynaklı, PDF'te vurgulu)  /  Ret (neden + bakılan kaynaklar)
```

| Katman | Kullanılan |
| --- | --- |
| PDF okuma ve parçalama | Kendi başlık/bölüm bazlı parçalayıcımız (`backend/ingest/chunker.py`): iki sütunlu makaleler, stilsiz ve satır içi başlıklar, kaynakça/dipnot/içindekiler temizliği |
| Anlam araması | BAAI/bge-m3, kendi kaynaklarımızla fine-tune edilmiş (v2, zor negatiflerle) + Qdrant (Docker) |
| Kelime araması | BM25, Türkçe ve İngilizce kök bulma |
| Birleştirme | Reciprocal Rank Fusion (RRF) |
| Yeniden sıralama | BAAI/bge-reranker-v2-m3 (cross-encoder) |
| Soru tamamlama/bölme, kontrol, cevap | OpenAI GPT |
| Atıf düzeni ve cümle vurgusu | `backend/generation/citations.py`, `backend/generation/highlight.py` (PyMuPDF) |
| Arayüz | Flask REST API + HTML/CSS/JavaScript |
| Soru önbelleği | SQLite + bge-m3 benzerliği (ayrıntı: `docs/SORU_ONBELLEGI.md`) |

## Fine-tuning

Arama modeli bge-m3, kendi kaynaklarımızla eğitildi:

1. **Eğitim verisi:** GPT her parça için 1 Türkçe + 1 İngilizce soru yazdı (6402 soru, `backend/finetune/dataset.py`). Test sorularına çok benzeyen sorular eğitimden çıkarıldı (sızıntı önlemi).
2. **Kısmi fine-tuning (Mac, Apple GPU):** son 4/24 katman, `backend/finetune/mac.py`
3. **Tam fine-tuning (Google Colab, T4):** 24/24 katman, kelime tablosu donuk, `backend/finetune/colab.py`
4. **v2 (Google Colab, T4):** zor negatiflerle (benzer ama yanlış bölümler), 2 tur, `backend/finetune/colabv2.py`. **Sitenin kullandığı model budur.**

Sadece arama ölçümü, OpenAI'sız (33 soruluk test seti; 29 ölçülen soru + 4 tuzak soru; 3 Aralık 2026, 30 kaynaklık sürümde):

| Ölçüm | Hazır bge-m3 | Kısmi FT | Tam FT | **v2** |
| --- | --- | --- | --- | --- |
| Hit@8 (doğru kaynak GPT'ye giden parçalarda) | %93 | %93 | %90 | **%97** |
| Hit@3 | %76 | %76 | %76 | **%79** |
| MRR | 0.609 | 0.611 | 0.592 | **0.631** |

Tam sistemde (v2) normal soruların hepsi cevaplandı, 4 tuzak sorunun 4'ü de doğru reddedildi. Ayrıntılı rapor: [`docs/sunum_materyali/Fine_Tuning_Raporu.pdf`](docs/sunum_materyali/Fine_Tuning_Raporu.pdf)

> Bu ölçümler kaynaklar 193'e çıkarılmadan önce yapıldı. Qdrant'ta şu an yalnızca sitenin modeli (v2) yeni parçalarla yüklü; diğer modellerle karşılaştırma için önce `python backend/ingest/indexer.py bge bge_ft bge_ft_full` çalıştırılmalı.

## Kurulum (Mac)

Gereken: Docker Desktop (açık), Python 3, bir OpenAI API anahtarı.

```bash
cd AI-RAG
cp .env.example .env        # .env içine OPENAI_API_KEY yaz
bash setup.sh               # Qdrant + sanal ortam + paketler + PDF'ler + model + parçalama + Qdrant yüklemesi
```

`setup.sh` kaynak PDF'leri ve fine-tune edilmiş modeli GitHub Release'ten (`models-v1`), Release'te olmayan makaleleri arXiv'den indirir. 16 bin parçanın vektöre çevrilmesi Mac'te 30-60 dakika sürer. İlk soruda reranker modeli (~2.3 GB) bir kez iner. Ayrıntılar: [KURULUM.md](KURULUM.md)

## Çalıştırma

```bash
bash start.sh               # Qdrant kapalıysa açar, siteyi başlatır
```

Tarayıcıda: http://127.0.0.1:5001 · Soru önbelleği: http://127.0.0.1:5001/db · Qdrant paneli: http://localhost:6333/dashboard

API olarak:

```bash
curl -X POST http://127.0.0.1:5001/api/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "LoRA ile QLoRA arasındaki fark nedir?"}'
```

## Yeni kaynak eklemek

1. `data/papers.json`'a bir satır ekle (`arxiv`, `file` = `makale_YIL_kisa_ad`, `title`, `author`, `year`). arXiv dışı bir PDF ise doğrudan `data/pdfs/` içine koy.
2. `bash update.sh` — eksikleri indirir (başlıkları arXiv'den kontrol ederek), PDF'leri parçalar, Qdrant'ı yeniler, sitedeki kitaplığı (`frontend/static/sources.json`) günceller. Kodda başka değişiklik gerekmez.

## Test

```bash
python tests/eval.py run --no-api    # sadece arama, OpenAI'sız (bedava)
python tests/eval.py run --full      # arama + kontrol + cevap
python tests/cache.py                # soru önbelleği eşik testi
```

`tests/questions.json` içinde 33 soru var: 27 normal, 2 takip ve 4 **tuzak soru** (cevabı kaynaklarda yok, sistemin reddetmesi gerekir). Her sorunun doğru kaynağı (belge + bölüm) işaretli. Sonuçlar `tests/results/` klasörüne yazılır.

## Klasör yapısı

Sistemin ayrıntılı anlatımı (her adım, neden böyle yapıldığı, API): [docs/MIMARI.md](docs/MIMARI.md)

```
frontend/
  templates/index.html      Sohbet arayüzü (Library, How it works, PDF paneli)
  templates/db.html         Soru önbelleği tablo görünümü (/db)
  static/sources.json       Kitaplıktaki kaynak listesi (chunker üretir)
backend/
  app.py                    Flask sunucusu: /api/ask, /api/highlight, /api/sources, /db
  config.py                 Bütün yollar, model adları ve ayarlar
  ingest/                   Hazırlık (bir kez)
    download.py               data/papers.json'daki makaleleri arXiv'den indirir (başlık kontrollü)
    chunker.py                PDF → başlık/bölüm bazlı parçalar + kitaplık listesi
    indexer.py                Parçaları vektöre çevirip Qdrant'a yükler
  embedding/
    model.py                  Embedding modeli (bge-m3): metin → vektör
    qdrant.py                 Qdrant bağlantısı ve koleksiyonlar
  retrieval/                Arama
    pipeline.py               Soru → arama → kontrol → cevap akışının tamamı (ask_question)
    query.py                  Takip sorusunu tamamlama, soruyu alt sorulara bölme, İngilizce arama metni
    bm25.py                   Türkçe + İngilizce kelime ayırma, kök bulma ve BM25 araması
    reranker.py               Cross-encoder ile yeniden sıralama
    cache.py                  Soru önbelleği (SQLite)
  generation/               GPT tarafı
    checker.py                Kaynaklarda cevap var mı kontrolü
    generator.py              [n] kaynaklı cevap üretimi (üslup kuralları burada)
    citations.py              Atıf numaralarını okuma sırasına koyma, aynı bölümü birleştirme
    highlight.py              Cevap cümlesini PDF'te bulup işaretleme
  finetune/                 Eğitim verisi üretimi (dataset.py), Mac / Colab / Kaggle eğitim betikleri
tests/
  questions.json            33 soruluk test seti
  eval.py                   Arama / cevap ölçümü (Hit@8, Hit@3, MRR)
  cache.py                  Önbellek eşik testi
  results/                  Test sonuçları
docs/                       Mimari, soru önbelleği, fine-tuning raporu, sunum materyali
data/
  papers.json               Eklenen makalelerin listesi
  pdfs/                     Kaynak PDF'ler (repoda yok)
  chunks/                   Parçalar (chunks.json, repoda yok) ve parçalama raporu (report.txt)
models/                     Fine-tune edilmiş modeller (repoda yok, ~1.1 GB her biri)
setup.sh / start.sh         Tek seferlik kurulum / siteyi başlatma
update.sh                   Kaynak ekleme: indir → parçala → Qdrant'a yükle
models.sh                   Fine-tune modelleri GitHub Release'ten indirir
docker-compose.yml          Qdrant (Docker)
```

## Sınırlamalar

- Soru tamamlama, kontrol ve cevap adımları OpenAI API'ye bağlıdır (internet ve maliyet).
- Sistem sadece `data/pdfs` içindeki kaynakları bilir; kaynaklarda olmayan güncel gelişmeleri kapsamaz.
- PDF'ten çıkarılan formüller bozuk olabilir; sistem formülleri kaynaktaki açıklamaya dayanarak sözle anlatır.
- Cümle vurgusu atıfların yaklaşık %80'inde doğru cümleyi, kalanında yakın bir cümleyi ya da yalnızca ilgili sayfayı gösterir.
- Test seti küçük (29 ölçülen soru); küçük MRR farkları anlamlı sayılmamalı.
- Bir soru yaklaşık 10-30 saniye sürer (önbellekten gelen cevaplar 1-2 saniye).
