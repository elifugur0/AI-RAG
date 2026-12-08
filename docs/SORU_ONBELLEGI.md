# Soru Önbelleği (Semantic Cache)

Daha önce sorulmuş bir soru (aynı kelimelerle ya da farklı kelimelerle ama aynı anlamda)
tekrar sorulduğunda, sistem arama ve GPT adımlarını hiç çalıştırmadan kayıtlı cevabı döndürür.
Böylece tekrar eden sorular anında cevaplanır ve API maliyeti düşer.

## Nerede?

| Ne | Nerede |
| --- | --- |
| Önbellek modülü | `backend/retrieval/cache.py` |
| Akışa bağlandığı yer | `backend/retrieval/pipeline.py` → `ask_question()` |
| Veritabanı dosyası | `data/cache.sqlite3` (ilk soruda kendiliğinden oluşur, git'e eklenmez) |
| API alanı | `/api/sor` cevabındaki `onbellek` alanı |
| Arayüz notu | `templates/index.html`: "Bu cevap daha önce sorulan benzer bir sorudan geldi" |
| Veritabanı görüntüleme | `http://127.0.0.1:5001/db` (`templates/db.html`) |

## Ne kullanıldı?

- **SQLite** (Python'un içindeki `sqlite3`): kurulum gerektirmez, tek dosya. WAL modunda açılır,
  böylece okuma ve yazma birbirini kilitlemez.
- **BAAI/bge-m3**: aramada zaten kullanılan embedding modeli. Ek model yüklenmez.
- **NumPy**: kayıtlı soruların vektörleriyle yeni sorunun vektörü tek matris çarpımıyla
  karşılaştırılır (kosinüs benzerliği; vektörler normalize olduğu için çarpım = kosinüs).

## Tablo

`questions` tablosu:

| Alan | Açıklama |
| --- | --- |
| `id` | Otomatik numara |
| `question` | Arama için kullanılan tam soru (takip sorusuysa sohbet bağlamıyla tamamlanmış hâli) |
| `embedding` | bge-m3 vektörü (float32, BLOB) |
| `answer` | Üretilen cevap metni |
| `result_json` | Kaynaklar dahil tüm sonuç (arayüze olduğu gibi döner) |
| `version` | Etiket: `arama modeli:chunks.json değişme zamanı:cevap üslubu` |
| `created` | Kayıt zamanı |
| `uses` | Bu kaydın önbellekten kaç kez döndürüldüğü |

## Nasıl çalışıyor?

```
Soru
  ↓  soruyu tamamla (takip sorusuysa sohbet bağlamıyla tek başına anlaşılır hâle getir)
  ↓  bge-m3 ile tam sorunun vektörü
  ↓  aynı sürümdeki kayıtlı sorularla benzerlik
  ↓
Benzerlik ≥ 0.88 olan en fazla 3 aday (sayıları aynı olanlar)
  ↓  metin birebir aynı mı? ── evet ──► kayıtlı cevap
  ↓  GPT: "Bu iki soru aynı şeyi mi soruyor?" ── EVET ──► kayıtlı cevap (~1-2 sn)
  │ HAYIR / aday yok
  ↓  normal akış: hibrit arama → reranker → cevaplanabilir mi? → cevap
  ↓
Cevaplanabildiyse önbelleğe kaydet
```

## Güvenlik kuralları

Hepsi konudan bağımsızdır; belirli bir konuya ya da kelimeye göre elle eklenmiş kural yoktur.

1. **İki aşamalı karar.** Embedding benzerliği (≥ 0.88) sadece aday bulur. Adayın gerçekten
   aynı soru olup olmadığına kısa bir GPT kontrolü karar verir (olumlu/olumsuz, özne/nesne,
   kişi, süre farkları "farklı soru" sayılır). Hata olursa önbellek atlanır, normal akış çalışır.
2. **Sayı kontrolü.** İki soruda geçen sayılar farklıysa ("GPT-2" / "GPT-3", "%15" / "%20")
   eşleşme sayılmaz.
3. **Anahtar tam sorudur.** "Peki BERT'te nasıl?" gibi takip soruları önce sohbet bağlamıyla
   tamamlanır, önbellek bu tamamlanmış soruyla çalışır. Arama, kontrol ve cevap adımları da
   yalnızca bu tam soruyu kullandığı için aynı tam soru her zaman aynı cevaba gider.
4. **Sadece cevaplanmış sorular.** "Cevap veremiyorum" sonuçları kaydedilmez; veri eklenince
   aynı soru yeniden denenebilsin.
5. **Sürüm kontrolü.** Chunk dosyası yeniden üretilirse (yeni PDF eklendiğinde) eski kayıtlar
   otomatik olarak kullanılmaz.

## Ayarlar

| Ayar | Nasıl |
| --- | --- |
| Aday eşiği | `cache.py` içinde `CANDIDATE_THRESHOLD` (varsayılan 0.88) |
| Aday sayısı | `AZAMI_ADAY` (varsayılan 3; her aday bir GPT kontrolü demek) |
| Eşik testi | `python tests/cache.py` |
| Kapatma | Terminalde `export RAG_CACHE=0`, sonra `bash start.sh` |
| Sıfırlama | `data/cache.sqlite3` dosyasını silmek yeterli |

## Veritabanını görüntüleme

Uygulama açıkken tarayıcıda **http://127.0.0.1:5001/db** adresine git. Tablo görünümünde
her kaydın sorusu, cevabı (tıklayınca tamamı açılır), kaynakları, kaç kez kullanıldığı,
tarihi ve sürümü görünür. Yanlış bir kayıt **Sil** ile, hepsi **Tümünü sil** ile silinebilir.

Terminalden bakmak için:

```bash
sqlite3 data/cache.sqlite3 "SELECT id, question, uses, created FROM questions;"
```

## Neden sadece eşik yetmiyor?

`tests/cache.py` aynı anlamdaki soru çiftlerini (ör. "Overfitting nedir ve nasıl
anlaşılır?" / "Aşırı öğrenme nedir, nasıl fark edilir?") ve yakın ama farklı soruları
(ör. "öğrenme oranı küçük mü seçilmeli?" / "büyük mü seçilmeli?", "ödül modeli" / "politika modeli")
bge-m3 ile karşılaştırır ve her eşikte kaç doğru karar verildiğini yazdırır.

Zıt anlamlı sorular gerçek eş anlamlı sorulardan daha benzer çıkabildiği için hiçbir eşik
tek başına doğru ayrım yapamıyor. Bu yüzden embedding sadece
aday bulmak için kullanılıyor, son kararı GPT kontrolü veriyor.
