# Soru Önbelleği (Semantic Cache)

Daha önce sorulmuş bir soru (aynı kelimelerle ya da farklı kelimelerle ama aynı anlamda)
tekrar sorulduğunda, sistem arama ve GPT adımlarını hiç çalıştırmadan kayıtlı cevabı döndürür.
Böylece tekrar eden sorular anında cevaplanır ve API maliyeti düşer.

## Nerede?

| Ne | Nerede |
| --- | --- |
| Önbellek modülü | `src/retrieval/soru_onbellek.py` |
| Akışa bağlandığı yer | `src/retrieval/retrieval_pipeline.py` → `ask_question()` |
| Veritabanı dosyası | `data/soru_onbellek.sqlite3` (ilk soruda kendiliğinden oluşur, git'e eklenmez) |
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

`sorular` tablosu:

| Alan | Açıklama |
| --- | --- |
| `id` | Otomatik numara |
| `soru` | Arama için kullanılan tam soru (takip sorusuysa sohbet bağlamıyla tamamlanmış hâli) |
| `embedding` | bge-m3 vektörü (float32, BLOB) |
| `cevap` | Üretilen cevap metni |
| `sonuc_json` | Kaynaklar dahil tüm sonuç (arayüze olduğu gibi döner) |
| `surum` | Veri seti etiketi: `yöntem:chunk dosyasının değişme zamanı` |
| `tarih` | Kayıt zamanı |
| `kullanim` | Bu kaydın önbellekten kaç kez döndürüldüğü |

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

Hepsi konudan bağımsızdır; belirli bir kanuna ya da kelimeye göre elle eklenmiş kural yoktur.

1. **İki aşamalı karar.** Embedding benzerliği (≥ 0.88) sadece aday bulur. Adayın gerçekten
   aynı soru olup olmadığına kısa bir GPT kontrolü karar verir (olumlu/olumsuz, özne/nesne,
   kişi, süre farkları "farklı soru" sayılır). Hata olursa önbellek atlanır, normal akış çalışır.
2. **Sayı kontrolü.** İki soruda geçen sayılar farklıysa ("4 gün" / "6 gün", "657" / "7528")
   eşleşme sayılmaz.
3. **Anahtar tam sorudur.** "Peki mazeret varsa?" gibi takip soruları önce sohbet bağlamıyla
   tamamlanır, önbellek bu tamamlanmış soruyla çalışır. Arama, kontrol ve cevap adımları da
   yalnızca bu tam soruyu kullandığı için aynı tam soru her zaman aynı cevaba gider.
4. **Sadece cevaplanmış sorular.** "Cevap veremiyorum" sonuçları kaydedilmez; veri eklenince
   aynı soru yeniden denenebilsin.
5. **Sürüm kontrolü.** Chunk dosyası yeniden üretilirse (mevzuat güncellemesi) eski kayıtlar
   otomatik olarak kullanılmaz.

## Ayarlar

| Ayar | Nasıl |
| --- | --- |
| Aday eşiği | `soru_onbellek.py` içinde `ADAY_ESIGI` (varsayılan 0.88) |
| Aday sayısı | `AZAMI_ADAY` (varsayılan 3; her aday bir GPT kontrolü demek) |
| Eşik testi | `python tests/onbellek_esik_testi.py` |
| Kapatma | Terminalde `export SORU_ONBELLEK=0`, sonra `python app.py` |
| Sıfırlama | `data/soru_onbellek.sqlite3` dosyasını silmek yeterli |

## Veritabanını görüntüleme

Uygulama açıkken tarayıcıda **http://127.0.0.1:5001/db** adresine git. Tablo görünümünde
her kaydın sorusu, cevabı (tıklayınca tamamı açılır), kaynak maddeleri, kaç kez kullanıldığı,
tarihi ve sürümü görünür. Yanlış bir kayıt **Sil** ile, hepsi **Tümünü sil** ile silinebilir.

Terminalden bakmak için:

```bash
sqlite3 data/soru_onbellek.sqlite3 "SELECT id, soru, kullanim, tarih FROM sorular;"
```

## Neden sadece eşik yetmiyor?

`tests/onbellek_esik_testi.py` ile ölçülen bge-m3 benzerlikleri:

| Soru çifti | Benzerlik | Olması gereken |
| --- | --- | --- |
| yer değiştirebilir mi / yer değiştirmesi hangi durumlarda olur | 0.964 | eşleşmeli |
| hazırlık eğitiminde başarısız aday (iki yazım) | 0.921 | eşleşmeli |
| sözleşmeli kadroya nasıl geçer / kadrolu öğretmenliğe nasıl atanır | 0.938 | eşleşmeli |
| öğretmene şiddet / öğretmenin öğrenciye şiddeti | 0.958 | eşleşmemeli |
| yer değiştirebilir mi / yer değiştiremez mi | 0.992 | eşleşmemeli |

Zıt anlamlı sorular gerçek eş anlamlı sorulardan daha benzer çıkabildiği için hiçbir eşik
tek başına doğru ayrım yapamıyor (en iyi eşik 9 çiftte 7 doğru). Bu yüzden embedding sadece
aday bulmak için kullanılıyor, son kararı GPT kontrolü veriyor.
