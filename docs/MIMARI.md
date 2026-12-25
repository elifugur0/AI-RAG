# Sistem mimarisi

Bu doküman sistemin parçalarını ve bir sorunun baştan sona nasıl cevaplandığını anlatır.
Rapor şablonundaki "sistem tasarımı / mimari" bölümleri için hazırlandı. Dosya adları ve
kod İngilizce, açıklamalar Türkçe.

## 1. Büyük resim

Sistem iki aşamadan oluşur:

1. **Hazırlık (ingest, bir kez ya da yeni kaynak eklenince):** PDF'ler indirilir, parçalara
   bölünür, her parça vektöre çevrilip Qdrant'a yüklenir.
2. **Soru-cevap (her soruda):** soru aranır, bulunan parçaların soruyu gerçekten cevaplayıp
   cevaplamadığı kontrol edilir, cevap kaynak numaralarıyla yazılır, arayüz cevabın geldiği
   cümleyi PDF'te işaretler.

```
                  HAZIRLIK (backend/ingest)
  data/papers.json ──► download.py ──► data/pdfs/*.pdf
                                         │
                                         ▼
                                    chunker.py ──► data/chunks/chunks.json (16.761 parça)
                                         │              │
                                         │              └──► frontend/static/sources.json (kitaplık)
                                         ▼
                                    indexer.py ──► Qdrant (Docker) koleksiyonu
                                    (embedding/model.py ile vektör)

                  SORU-CEVAP (backend/app.py → retrieval/pipeline.py)
  Tarayıcı (frontend) ──POST /api/ask──► cache.py ──(varsa)──► kayıtlı cevap
                                           │ (yoksa)
                                           ▼
                                      query.py: takip sorusunu tamamla, çok parçalıysa böl
                                           ▼
                                      pipeline.search(): bge-m3 (Qdrant) + BM25 → RRF → reranker
                                           ▼
                                      generation/checker.py: kaynaklar cevaplıyor mu?
                                           ▼
                                      generation/generator.py: [n] kaynaklı cevap
                                           ▼
                                      generation/citations.py: numaraları okuma sırasına koy
  Tarayıcı ◄── JSON (cevap + kaynaklar) ──┘
  Tarayıcı ──POST /api/highlight──► generation/highlight.py: cümleyi PDF'te bul, sarıyla işaretle
```

## 2. Klasörler

| Klasör | Görevi |
| --- | --- |
| `frontend/` | Arayüz. `index.html` sayfanın iskeleti, `static/html/` sayfa parçaları (libraries, header, city, chat, library, howItWorks, reader, pdf), `db.html` önbellek tablosu, `static/css/` ve `static/js/` içinde aynı bölüm adını taşıyan stil ve kod dosyaları, `static/` favicon ve kaynak listesi |
| `backend/app.py` | Flask web sunucusu: sayfaları ve API'yi sunar |
| `backend/config.py` | Bütün yollar, model adları ve ayarlar tek yerde |
| `backend/ingest/` | Hazırlık: indirme, parçalama, Qdrant'a yükleme |
| `backend/embedding/` | Embedding modeli (metin → vektör) ve Qdrant bağlantısı |
| `backend/retrieval/` | Arama tarafı: soru işleme, hibrit arama, yeniden sıralama, önbellek |
| `backend/generation/` | GPT tarafı: cevaplanabilirlik kontrolü, cevap yazma, atıf düzeni, PDF vurgusu |
| `backend/finetune/` | Arama modelinin fine-tuning'i (eğitim verisi üretimi ve kullanılan v3 modelinin Colab betiği) |
| `tests/` | 100 ve 77 soruluk test setleri, değerlendirme ve önbellek eşik testleri |
| `data/` | PDF'ler, parçalar, önbellek veritabanı, makale listesi |

## 3. Hazırlık aşaması (ingest)

### 3.1 İndirme — `backend/ingest/download.py`
`data/papers.json`'daki her makale için arXiv'den gerçek başlık alınır ve listedeki başlıkla
karşılaştırılır. Tutmazsa (yanlış arXiv numarası) PDF indirilmez ve raporda gösterilir. Böylece
yanlış bir PDF sessizce sisteme giremez.

### 3.2 Parçalama (chunking) — `backend/ingest/chunker.py`
Hazır parçalayıcılar (LangChain, Chonkie) metni sabit uzunlukta keser ve başlıkları bilmez.
Bizim parçalayıcımız PDF'in **başlık yapısını** çıkarır ve parçaları bölüm sınırında keser:

- Yazı boyutu ve kalınlığından başlıklar bulunur (numaralı, Romen rakamlı, harfli, satır içi başlıklar).
- İki sütunlu makalelerde önce sol, sonra sağ sütun okunur.
- Sayfa üst/alt bilgisi, dipnot, kod bloğu, kaynakça, teşekkür ve içindekiler atılır.
- Her bölüm ~1.200 karakterlik parçalara bölünür; her parçanın başına bağlam eklenir:
  `[Dive into Deep Learning | 10.2 Attention Scoring > 10.2.1 Dot-Product Attention | s. 9]`
- Her parçada belge, bölüm, sayfa aralığı ve parça sırası tutulur (PDF'te doğru sayfayı açmak için).

### 3.3 Vektöre çevirme ve yükleme — `backend/ingest/indexer.py`
Her parça fine-tune edilmiş **bge-m3** modeliyle 1024 boyutlu bir vektöre çevrilip Qdrant'a
yüklenir. Parçanın numarası (sıra + 1) hem Qdrant'ta hem BM25'te aynıdır; iki aramanın sonuçları
bu numarayla birleştirilir. Parçalar değişmediyse yükleme atlanır.

## 4. Soru-cevap aşaması

| Adım | Dosya | Ne yapar | GPT? |
| --- | --- | --- | --- |
| 1. Önbellek | `retrieval/cache.py` | Anlamca aynı soru daha önce sorulduysa kayıtlı cevabı döndürür | Sadece benzer aday varsa kısa kontrol |
| 2. Takip sorusu | `retrieval/query.py` | "Peki neden?" → son iki soru-cevaba bakarak tam soru | Evet |
| 3. Soru bölme | `retrieval/query.py` | "Nedir, nasıl anlaşılır, nasıl önlenir?" → 2-3 alt soru | Sadece birden fazla soru kalıbı varsa |
| 4. Anlam araması | `retrieval/pipeline.py`, `embedding/` | bge-m3 vektörüyle Qdrant'ta en yakın 30 parça | Hayır |
| 5. Kelime araması | `retrieval/bm25.py` | BM25 ile en iyi 30 parça (Türkçe + İngilizce kök bulma) | Hayır |
| 6. Birleştirme | `retrieval/pipeline.py` | Reciprocal Rank Fusion: iki listenin sıralarını tek listede toplar | Hayır |
| 7. Yeniden sıralama | `retrieval/reranker.py` | jina-reranker-v3.5 soruyu 30 adayın hepsiyle birlikte okuyup sıralar, en iyi 8'i seçer | Hayır |
| 8. Komşu parçalar | `retrieval/pipeline.py` | Bulunan parçanın öncesi/sonrası eklenir (en fazla 12) | Hayır |
| 9. Kontrol | `generation/checker.py` | Bu parçalar soruyu cevaplıyor mu? Hayırsa İngilizce terimlerle bir kez daha aranır, yine yoksa ret | Evet |
| 10. Cevap | `generation/generator.py` | Sadece parçalara dayanarak, sorunun dilinde, [n] numaralı cevap | Evet |
| 11. Atıf düzeni | `generation/citations.py` | Numaraları 1, 2, 3 diye okuma sırasına koyar, aynı bölümü tek kaynak yapar | Hayır |
| 12. PDF vurgusu | `generation/highlight.py` | Tıklanan numaradaki cümlenin kaynaktaki karşılığını bulup PDF'te sarıyla işaretler | Hayır |

### Neden hibrit arama?
- **Anlam araması (bge-m3)** eş anlamlıları ve Türkçe-İngilizce eşleşmeyi yakalar
  ("model ezber yapıyor" ↔ "overfitting").
- **Kelime araması (BM25)** tam terimleri yakalar ("LoRA", "softmax", "GPT-3").
- **RRF** iki listeyi skorlarına değil sıralarına bakarak birleştirir: her liste, içindeki
  her sonuca `1 / (60 + sıra)` puan verir.
- **Reranker** daha yavaş ama daha isabetlidir; bu yüzden sadece ilk 30 adaya uygulanır.

### Neden cevaplanabilirlik kontrolü?
GPT, parçalar soruyu cevaplamasa bile kendi bilgisiyle cevap yazmaya meyillidir. Ayrı bir kontrol
adımı "kaynakta yoksa söyle" kuralını garanti eder; test setindeki 4 tuzak sorunun 4'ü de reddedildi.

### PDF vurgusu nasıl çalışır?
1. Cevapta numaranın hemen önündeki cümle (ve gerekirse ondan önceki cümle) alınır.
2. Kaynak parça cümlelere bölünür; reranker her kaynak cümlesini cevap cümlesiyle puanlar.
3. Eşiği geçen en iyi cümle PDF sayfasında harf dizisi olarak aranır (satır sonu tireleri ve
   boşluk farkları sorun olmaz) ve PyMuPDF ile sarı işaret eklenir.
4. Emin olunamazsa yanlış yer boyanmaz; ilgili sayfa açılır.

## 5. Fine-tuning

Hazır bge-m3, kaynaklarımızdaki terimleri ve Türkçe soru → İngilizce metin eşleşmesini yeterince
iyi bilmiyordu. `backend/finetune/dataset.py` ile GPT her parça için 1 Türkçe + 1 İngilizce soru
yazdı (~6.400 soru-parça çifti). Test sorularına çok benzeyen üretilmiş sorular eğitimden çıkarıldı.
Dört deneme yapıldı (kısmi, tam, zor negatiflerle v2, 204 kaynakla v3); site **v3**'ü kullanıyor. Güncel ölçümler README'de.
Ayrıntılar README'de ve `docs/sunum_materyali/Fine_Tuning_Raporu.pdf`'te.

## 6. API

| Uç nokta | Girdi | Çıktı |
| --- | --- | --- |
| `POST /api/ask` | `{"question": "...", "history": [{"question", "answer"}]}` | `answer`, `answerable`, `reason`, `sources[]`, `citation_count`, `chunks_checked`, `search_query`, `full_question`, `cache` |
| `POST /api/highlight` | `{"sentence", "previous", "file", "text", "page_start", "page_end"}` | `highlight` (id), `page`, `real_page`, `sentences` |
| `GET /api/sources` | — | kaynak listesi (`doc_id`, `title`, `type`, `author`, `year`, `file`, `pages`, `chapter`) |
| `GET /api/search?q=...&target=...` | — | GPT'siz arama teşhisi (geliştirme için) |
| `GET /db` | — | önbellek tablosu |

## 7. Ayarlar (`backend/config.py` ve `.env`)

| Ayar | Varsayılan | Açıklama |
| --- | --- | --- |
| `OPENAI_API_KEY` | — | `.env` içinde, zorunlu |
| `ANSWER_MODEL` | gpt-5.6-luna | cevabı yazan model |
| `CHECK_MODEL` | gpt-5.6-luna | cevaplanabilirlik kontrolü |
| `QUERY_MODEL` | gpt-5.6 | takip sorusu tamamlama, çeviri, önbellek kontrolü |
| `SPLIT_MODEL` | gpt-5.6-luna | soru bölme |
| `RAG_CACHE=0` | açık | önbelleği kapatır |
| `RAG_NO_API=1` | kapalı | OpenAI'yi hiç çağırmaz (bedava test) |
| `QDRANT_MODE=local` | docker | Docker'sız Qdrant (`qdrant_data/`) |
| `RAG_DATASET` | bge_ft_v3 | sitenin kullandığı arama modeli |
