# İki parçalı sorular: ayrı ayrı sormak vs. birlikte sormak (4 Aralık 2026)

Site: RAG [A1], arama modeli fine-tune edilmiş bge-m3 v2, reranker bge-reranker-v2-m3, GPT'ye giden parça sayısı 8.

**Ayrı ayrı:** önce "overfitting nasıl anlaşılır", ardından "peki nasıl engellenir?" (sohbet bağlamıyla)
**Birlikte:** "overfitting nedir nasıl anlaşılır ve nasıl önleyebiliriz?"

| Konu | Ayrı ayrı sorunca | Birlikte sorunca | Birlikte + soru bölme | Bölme + teknik terimli arama |
|---|---|---|---|---|
| Overfitting nedir | ✓ | ✓ | ✓ | ✓ |
| Eğitim ve doğrulama hatasını karşılaştır | ✓ | ✓ | ✓ | ✓ |
| Genelleme boşluğu (generalization gap) | ✓ adıyla | ~ var, adı geçmiyor | ✓ | ✓ |
| Model karmaşıklığı artınca test hatasının yükselmesi | ✓ | ✓ | ✓ | ✓ |
| Farklı veri kümelerinde çok farklı sonuç = yüksek varyans | ✓ teşhis kısmında | ~ var ama cevabın sonunda, önleme kısmına karışmış | ✓ teşhis kısmında | ✗ yok |
| Model karmaşıklığını uygun tutmak | ✓ | ✓ | ✓ | ✓ |
| Düzenlileştirme (regularization) ve λ | ✓ | ✓ | ✓ | ✓ |
| λ çok büyürse yüksek yanlılık | ✓ | ✓ | ✓ | ✗ yok |
| **Weight decay** | ✓ | ✗ yok | ✗ yok | ✓ |
| **Daha fazla veri toplamak** | ✓ | ✗ yok | ✓ | ✗ yok |
| **Çapraz doğrulama, test verisine bakmamak** | ✓ | ✗ yok | ✗ yok | ✓ (k-fold) |
| Dropout | ✗ yok | ✗ yok | ✗ yok | ✓ |
| Early stopping | ✗ yok | ✗ yok | ✗ yok | ✗ yok |

## Sonuç

- Ayrı ayrı sorunca önleme kısmında 5 yöntem geliyor, birlikte sorunca 2.
- Sebep: soru tek parça aranıyor ve GPT'ye en alakalı 8 parça gidiyor. İki konu aynı 8 yeri paylaşınca önleme tarafına az parça kalıyor.
- Bir gün önce "Modelim eğitim verisini ezberliyor, nasıl anlarım ve nasıl önlerim?" sorusunda önleme kısmı tamamen boş kalmıştı (8 parçanın hepsi "anlama" tarafından geldi).
- Çözüm (4 Aralık 2026): çok parçalı soru GPT (Luna) ile alt sorulara bölünür, her alt soru ayrı aranır ve reranker parçaları kendi alt sorusuna göre puanlar; her alt soruya eşit kontenjan verilir.
- Bölme ile sonuç: soru "Overfitting nedir? | Overfitting nasıl anlaşılır? | Overfitting nasıl önlenebilir?" diye üçe bölündü. Teşhis kısmı ayrı sormak kadar eksiksiz; önleme kısmında 2 yerine 3 yöntem (karmaşıklığı azaltmak, düzenlileştirme, daha fazla veri). Süre 12-17 sn yerine 33 sn.
- Kalan eksik (weight decay, dropout, early stopping, çapraz doğrulama) bölmeden değil aramadan: bu bölümler kaynaklarda var (D2L 2.7 Weight Decay s.55, 4.6 Dropout s.165, 4.5.4 Early Stopping s.161; CS229 9.3 cross validation s.142) ama "Overfitting nasıl önlenebilir?" araması onları getirmedi.
- Teknik terimli arama (4 Aralık 2026): bölme çağrısı her alt soru için İngilizce, teknik terimli bir arama metni de üretir (ek GPT çağrısı yok). GPT'siz arama testinde "Overfitting nasıl önlenebilir?" için Weight Decay 33. → 4., Dropout 92. → 6., Early Stopping 15. → 9. sıraya çıktı. Ayrıca bir alt sorunun kontenjanını aynı bölümün iki parçası dolduramaz.
- Sonuç ("overfitting nedir, nasıl anlaşılır ve nasıl önlenir?", 34.9 sn): önleme kısmında karmaşıklık kontrolü, düzenlileştirme (J(θ)+λR(θ)), weight decay, dropout ve k-fold çapraz doğrulama geldi; ayrı ayrı sormanın 5 yöntemine ulaşıldı ve ilk kez dropout çıktı. Eksik: daha fazla veri, early stopping, yüksek varyans açıklaması ve λ'nın aşırı büyümesi uyarısı.
