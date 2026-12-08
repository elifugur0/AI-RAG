# Yapay Zeka Kaynak Asistanı (AI-RAG)

Makine öğrenmesi, derin öğrenme ve büyük dil modelleri (LLM) hakkında **Türkçe ya da İngilizce** sorulan sorulara, ders kitapları ve makalelerden **kaynak göstererek** cevap veren bir RAG (Retrieval-Augmented Generation) sohbet asistanı. Cevabı kaynaklarda bulamazsa uydurmak yerine reddeder.

Arama modeli (bge-m3), kendi kaynaklarımızdan üretilen ~6400 soruyla **fine-tune** edildi.

Bitirme projesi — Ankara Bilim Üniversitesi.

## Ne yapıyor?

- **~180 kaynak:** Dive into Deep Learning (7 bölüm), Jurafsky & Martin – *Speech and Language Processing* (7 bölüm), Stanford CS229 ders notları, 17 temel makale ve 2012–2025 arası ~150 arXiv makalesi (eğitim, optimizasyon, Transformer mimarisi, ön eğitim, fine-tuning/LoRA, RLHF/DPO, embedding ve RAG, değerlendirme, verimli çıkarım, çok kipli modeller, açık modeller; liste `data/makale_listesi.json`). Temel makaleler: Attention Is All You Need, BERT, GPT-1/2/3/4, Scaling Laws, Chinchilla, RAG, LoRA, InstructGPT, Let's Verify Step by Step, RLHF, Constitutional AI …)
- **İki dilli:** Kaynaklar İngilizce; soru Türkçe gelirse aramadan önce İngilizce teknik terimlere çevrilir, cevap sorunun dilinde yazılır. Türkçe cevapta teknik terimin İngilizcesi parantez içinde verilir.
- **Kaynak gösterme:** Cevaptaki her bilgi `[1]`, `[3]` gibi numaralarla kaynağa bağlanır; numaraya tıklayınca kaynak, bölüm ve sayfa açılır.
- **Takip soruları:** "Peki BERT'te nasıl?" gibi sorular önceki soruya bakılarak anlaşılır.
- **Uydurma yok:** Kaynakta cevap yoksa sistem reddeder (ör. "GPT-5'in fiyatı ne?").
- **Soru önbelleği:** Anlamca aynı bir soru daha önce sorulduysa kayıtlı cevap saniyeler içinde döner.

## Nasıl çalışıyor?

```
Hazırlık (bir kez)                           Her soruda
──────────────────                           ──────────
Kitap bölümleri + makaleler (PDF)            Soru (TR / EN)
   ↓  başlık/bölüm bazlı parçalayıcı            ↓  soruyu tamamla (son 2 soru-cevap, GPT)
   ↓  parçalar (kaynak + bölüm + sayfa)         ↓  İngilizce teknik arama metni yaz (GPT)
bge-m3 vektörleri (Qdrant) + BM25  ─────────►   ↓  hibrit arama: bge-m3 + BM25 → RRF → 30 aday
                                                ↓  reranker (bge-reranker-v2-m3) → en iyi 8 parça
                                                ↓  cevaplanabilir mi? (GPT)
                                             Cevap ([n] kaynaklı)  /  Ret (neden + bakılan kaynaklar)
```

| Katman | Kullanılan |
| --- | --- |
| PDF okuma ve parçalama | Kendi başlık/bölüm bazlı parçalayıcımız (`src/kaynak_hazirla.py`): iki sütunlu makaleler, kaynakça/dipnot temizliği |
| Anlam araması | BAAI/bge-m3 (fine-tune edilmiş sürümü de var) + Qdrant (Docker) |
| Kelime araması | BM25, Türkçe ve İngilizce kök bulma |
| Birleştirme | Reciprocal Rank Fusion (RRF) |
| Yeniden sıralama | BAAI/bge-reranker-v2-m3 (cross-encoder) |
| Sorgu dönüştürme, kontrol, cevap | OpenAI GPT |
| Arayüz | Flask REST API + HTML/CSS/JavaScript |
| Soru önbelleği | SQLite + bge-m3 benzerliği (ayrıntı: `docs/SORU_ONBELLEGI.md`) |

## Fine-tuning

Arama modeli bge-m3, kendi kaynaklarımızla iki şekilde eğitildi:

1. **Eğitim verisi:** GPT her parça için 1 Türkçe + 1 İngilizce soru yazdı (6402 soru, `src/finetune/veri_uret.py`). Test sorularına çok benzeyen 16 soru eğitimden çıkarıldı (sızıntı önlemi).
2. **Kısmi fine-tuning (Mac, Apple GPU):** son 4/24 katman, `src/finetune/mac_egitim.py`
3. **Tam fine-tuning (Google Colab, T4):** 24/24 katman, kelime tablosu donuk, `src/finetune/colab_egitim.py`

Tam sistem sonuçları (33 soruluk test seti; 29 ölçülen soru + 4 tuzak soru):

| Ölçüm | Hazır bge-m3 | Kısmi FT | Tam FT |
| --- | --- | --- | --- |
| Hit@8 (doğru kaynak GPT'ye giden 8 parçada) | %97 | **%100** | %97 |
| Hit@3 | %76 | %76 | %76 |
| MRR | 0.638 | 0.646 | **0.654** |
| Tuzak sorularda doğru ret | %100 | %100 | %100 |

Fine-tuning, doğru kaynağın her soruda reranker'a giden 30 adayın içine girmesini sağladı; son sıralamayı büyük ölçüde reranker belirliyor. Ayrıntılı rapor, grafikler ve süreç: [`docs/sunum_materyali/Fine_Tuning_Raporu.pdf`](docs/sunum_materyali/Fine_Tuning_Raporu.pdf)

## Kurulum (Mac)

Gereken: Docker Desktop (açık), Python 3, bir OpenAI API anahtarı.

```bash
cd AI-RAG
cp .env.example .env        # .env içine OPENAI_API_KEY yaz
bash kur.sh                 # Qdrant (Docker) + sanal ortam + paketler + parçalama + Qdrant yüklemesi
```

> **Not:** Kaynak PDF'ler telifli olduğu için repoda yok. Çalıştırmadan önce `data/pdfs/` klasörüne konmaları gerekir (ekip içinde ayrıca paylaşılıyor).

İlk kurulumda bge-m3 (~2.3 GB), ilk soruda reranker (~2.3 GB) modeli bir kez iner. Ayrıntılar: [KURULUM.md](KURULUM.md)

## Çalıştırma

```bash
source venv_mac/bin/activate
python app.py
```

Tarayıcıda: http://127.0.0.1:5001 · Qdrant paneli: http://localhost:6333/dashboard

API olarak:

```bash
curl -X POST http://127.0.0.1:5001/api/sor \
  -H "Content-Type: application/json" \
  -d '{"soru": "LoRA ince ayar yaparken hangi ağırlıkları eğitir?"}'
```

## Test

```bash
python tests/ai_test.py once --tam                                # hazır bge-m3
python tests/ai_test.py sonra --tam --yontem ai_kaynaklar_ft      # fine-tune edilmiş model
```

`tests/ai_test_seti.json` içinde 33 soru var: 27 normal, 2 takip ve 4 **tuzak soru** (cevabı kaynaklarda yok, sistemin reddetmesi gerekir). Her sorunun doğru kaynağı (belge + bölüm) işaretli. Sonuçlar `tests/sonuclar/` klasörüne yazılır.

## Klasör yapısı

```
app.py                          Flask sunucusu ve /api/sor uç noktası
docker-compose.yml              Qdrant (Docker)
kur.sh                          Tek seferlik kurulum
templates/index.html            Sohbet arayüzü
templates/db.html               Soru önbelleği tablo görünümü (/db)
src/kaynak_hazirla.py           PDF → başlık/bölüm bazlı parçalar
src/kaynak_indir.py             data/makale_listesi.json'daki arXiv makalelerini indirir (başlık kontrollü)
kaynaklari_guncelle.sh          İndir → parçala → Qdrant'a yükle (tek komut)
src/retrieval/
  retrieval_pipeline.py         Arama + cevap akışının tamamı (ask_question)
  turkce.py                     Türkçe + İngilizce kelime ayırma ve kök bulma (BM25)
  sorgu_donustur.py             İngilizce teknik arama metni; takip sorusunu tamamlama
  reranker.py                   Cross-encoder ile yeniden sıralama
  answerability.py              Kaynaklarda cevap var mı kontrolü
  soru_onbellek.py              Soru önbelleği
src/generation/answer_generator.py   [n] kaynaklı cevap üretimi
src/vector_db/                  Qdrant koleksiyonları ve yükleme
src/finetune/                   Eğitim verisi üretimi, Mac / Colab / Kaggle eğitim betikleri
tests/                          Test seti, test betiği ve sonuçlar
docs/                           Soru önbelleği dokümanı, fine-tuning raporu ve sunum materyali
data/pdfs/                      Kaynak PDF'ler (repoda yok)
data/chunks/                    Üretilen parçalar
models/                         Fine-tune edilmiş modeller (repoda yok, ~1.1 GB her biri)
```

## Sınırlamalar

- Sorgu dönüştürme, kontrol ve cevap adımları OpenAI API'ye bağlıdır (internet ve maliyet).
- Sistem sadece `data/pdfs` içindeki kaynakları bilir; kaynaklarda olmayan güncel gelişmeleri kapsamaz.
- PDF'ten çıkarılan formüller bozuk olabilir; sistem formülleri kaynaktaki açıklamaya dayanarak sözle anlatır.
- Test seti küçük (29 ölçülen soru); 0.01'den küçük MRR farkları anlamlı sayılmamalı.
- Bir soru yaklaşık 5-25 saniye sürer (önbellekten gelen cevaplar 1-2 saniye).

## Yeni kaynak eklemek

1. `data/makale_listesi.json`'a bir satır ekle (arXiv numarası, dosya adı `makale_YIL_kisa_ad`, başlık, kurum, yıl).
   arXiv dışı bir PDF ise doğrudan `data/pdfs/` içine koy.
2. `bash kaynaklari_guncelle.sh` — eksikleri indirir, yeni PDF'leri parçalar, Qdrant'ı yeniler,
   sitedeki kitaplığı (`static/kaynaklar.json`) günceller. Kodda başka bir değişiklik gerekmez.

