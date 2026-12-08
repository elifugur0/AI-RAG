# Düzeltilecekler listesi (193 kaynakla ilk deneme, 8 Aralık 2026)

**Durum (8 Aralık öğleden sonra):** 1-9 arası maddeler kodda düzeltildi; parçalama değiştiği için
`bash update.sh` ile bir kez yeniden parçalama + Qdrant yüklemesi gerekiyor, sonra tekrar test.
Eski hâller: `_yedek/8aralik_oncesi/`.

Elif kontrol ederken bulunanlar. Hepsi toplanınca birlikte düzeltilecek.

## Cevap ekranı
1. [1] ve [2] aynı yeri gösteriyor (aynı parça iki kez kaynak olmuş olabilir).
2. [9]'a tıklayınca PDF açılıyor ama çizili (vurgulu) cümle yok.
3. "Search steps / Nasıl arandı?" bölümü cevabın altında görünmüyor.
4. Alttaki kaynak kutucukları (PDF adı + sayfa) tıklanınca PDF yerine sadece düz metin açıyor.
5. Kaynak kutucukları numaralı atıflarla ([1], [2] ...) eşleşmiyor; sırası ve numarası tutmuyor.
6. Cevapta çok kaynak listelenip birkaçı atıf alıyor (4 Aralık'ta da görülmüştü).

7a. Atıf numaraları metinde sırasız çıkıyor (ör. 1, 4, 2, 3, 10, 8, 6, 11, 12); okuma sırasına göre 1, 2, 3... olmalı.
7b. Sağ paneldeki başlık alanı bazı kaynaklarda bölüm adı yerine uzun paragraf gösteriyor
    (ör. RAG derlemesinde tüm özet, halüsinasyon derlemesinde "5.1.1 Data Filtering. To reduce ..." gibi cümle).
    Alan çok büyüyor ve kapatılamıyor; "Close" tüm paneli kapatıyor.
7d. Sağ panelde PDF'in üstündeki başlık alanı (kaynak adı, bölüm, sayfa, Open in new tab, Close) yer kaplıyor;
    PDF açık kalırken bu alanı küçültme/gizleme imkânı yok. "Close" tüm paneli kapatıyor.
7c. "Search steps" bazı cevaplarda var, bazılarında yok (soru bölünmediğinde görünmüyor olabilir).

## Kitaplık (Library)
7. Yeni kaynakların çoğunun kapak resmi yok, kırık resim (?) görünüyor.

## Parçalama (backend/ingest/chunker.py)
8. Tree of Thoughts makalesi düzgün okunmadı (ortalama parça 349 karakter, gövde yazı 5.2 pt algılandı).
9. 7-8 belgede bölüm başlıkları bulunamadı (Foundation Models raporu, BLOOM, RAG derlemesi, vLLM,
   halüsinasyon/NLG derlemesi, eğitimde LLM derlemesi, LLM'leri pratikte kullanma, verimli fine-tuning rehberi);
   atıflarda bölüm adı genel kalıyor.

## Not
- Arayüz dosyaları (index.html, highlight.py, app.py) en son 4 Aralık'ta değişti; test edilmemiş 4 Aralık değişiklikleri
  (3 sayfalık PDF paneli, cümle vurgusu, ana sayfa çakışma düzeltmesi) şu an ilk kez deneniyor.

## Sonra
- Cevap üslubu: Claude'a yakın, öğrenci ve öğretmenlere anlatır gibi.
- API'siz test (tests/eval.py --no-api) ile eski skorla karşılaştırma.
- GitHub Release'teki kaynak_pdfler.zip'i 193 PDF ile yenilemek.
