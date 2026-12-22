# RAG [A1]: Yapay Zeka Kaynak Asistanı

Yapay zeka hakkında **Türkçe ya da İngilizce** sorulan sorulara ders kitapları, makaleler ve resmi dokümantasyonlardan **kaynak göstererek** cevap veren bir RAG (Retrieval-Augmented Generation) asistanı. Cevabın geldiği cümleyi kaynak PDF'te sarıyla işaretler. Cevap kaynaklarda yoksa uydurmak yerine reddeder.

Hedef kitle: mühendislik öğrencileri ve öğretmenler.

## Kapsam

1. **Temeller:** makine öğrenmesi, sinir ağları, optimizasyon, overfitting, CNN, RNN/LSTM
2. **LLM'ler nasıl çalışır:** token, embedding, attention, Transformer, ön eğitim, akıl yürüten modeller
3. **Pratikte eğitim:** fine-tuning, LoRA, RLHF, dağıtık eğitim, quantization
4. **Prompt, RAG ve arama:** prompt teknikleri, RAG, vektör veritabanları, hybrid search, reranker
5. **Yapay zekayı pratikte kullanmak:** etkili prompt yazma, model seçimi, güvenlik, kod asistanları
6. **Sınırlar ve sorumlu yapay zeka:** halüsinasyon, önyargı, hizalama, açıklanabilirlik
7. **Uygulamalar:** görüntü ve ses üretimi, kod, tıp, eğitim, öneri sistemleri, robotik

Kapsam dışı: güncel haberler, fiyatlar ve kaynaklarda olmayan gelişmeler.

**Kaynaklar:** 276 belge (239 makale, 23 kitap bölümü, 13 resmi dokümantasyon, 1 ders notu), 21.701 parça. Makale listesi `data/papers.json`'da. PDF'ler telif nedeniyle repoda değil, kurulumda indirilir.

## Nasıl çalışıyor?

```
Soru (TR / EN)
  → takip sorusuysa tamamla, çok parçalıysa alt sorulara böl
  → hybrid arama: fine-tune edilmiş bge-m3 (Qdrant) + BM25 → RRF ile birleştir → 30 aday
  → reranker (jina-reranker-v3.5) → en iyi 8 parça
  → kaynaklarda cevap var mı? (GPT)
  → [n] kaynaklı cevap (GPT) + PDF'te cümle vurgusu   ya da   gerekçeli ret
```

Aynı soru daha önce sorulduysa cevap soru önbelleğinden (SQLite) birkaç saniyede gelir.

| Katman | Kullanılan |
| --- | --- |
| PDF okuma ve parçalama | Başlık/bölüm bazlı kendi parçalayıcımız (pdfplumber) |
| Anlam araması | bge-m3 (kendi verimizle fine-tune), Qdrant (Docker) |
| Kelime araması | BM25 |
| Yeniden sıralama | jina-reranker-v3.5 |
| Kontrol ve cevap | OpenAI GPT |
| Cümle vurgusu | PyMuPDF |
| Arayüz | Flask + HTML/CSS/JavaScript |

Ayrıntılı anlatım: [docs/MIMARI.md](docs/MIMARI.md)

## Fine-tuning

Arama modeli bge-m3, kaynaklardan GPT ile üretilen Türkçe ve İngilizce sorularla fine-tune edildi. Test sorularına benzeyen sorular eğitimden çıkarıldı. Sitenin kullandığı model, zor negatiflerle eğitilen **v3** (`backend/finetune/kagglev3.py`). Ayrıntılı rapor: `docs/sunum_materyali/`

**Son ölçüm** (17 Aralık 2026, 204 kaynaklı sürüm; 276 kaynaklı sürümün ölçümü yapılacak):

| Test seti | Hit@8 | MRR |
| --- | --- | --- |
| 100 soru, dev / final | %93 / %88 | 0.644 / 0.467 |
| 77 soru, dev / final | %96 / %96 | 0.693 / 0.576 |

## Kurulum ve çalıştırma (Mac)

Gereken: Docker Desktop, Python 3, OpenAI API anahtarı.

```bash
cp .env.example .env      # içine OPENAI_API_KEY yaz
bash setup.sh             # Qdrant, paketler, PDF'ler, model, parçalama ve yükleme
bash start.sh             # siteyi başlatır → http://127.0.0.1:5001
```

Ayrıntılar: [KURULUM.md](KURULUM.md). Yeni kaynak eklemek için `data/papers.json`'a satır ekleyip `bash update.sh` çalıştır.

## Test

```bash
python tests/eval.py deneme --site --file tests/questions_100.json --split dev
python tests/eval.py deneme --no-api --file tests/questions_temel.json --split dev
```

Test setleri: `questions_100.json` (tuzak sorular dahil), `questions_77.json` (diğer kaynaklar), `questions_temel.json` ("nedir, nasıl çalışır" tipi temel sorular).

## Klasör yapısı

```
frontend/    arayüz (sohbet sayfası, soru önbelleği sayfası)
backend/
  ingest/      PDF indirme, parçalama, Qdrant'a yükleme
  embedding/   bge-m3 ve Qdrant bağlantısı
  retrieval/   arama: soru bölme, BM25, reranker, soru önbelleği
  generation/  kontrol, cevap, atıflar, PDF vurgusu
  finetune/    eğitim verisi ve eğitim betikleri
tests/       test setleri ve ölçüm betikleri
docs/        mimari ve sunum materyali
data/        makale listesi, PDF'ler ve parçalar (repoda yok)
```

## Sınırlamalar

- Kontrol ve cevap adımları OpenAI API'ye bağlı (internet ve maliyet).
- Sistem sadece kendi kaynaklarını bilir.
- Cümle vurgusu atıfların yaklaşık %80'inde doğru cümleyi, kalanında yakın bir cümleyi ya da ilgili sayfayı gösterir.
- Yeni bir soru 20-30 saniye sürebilir, önbellekten gelen cevap 1-2 saniye.
