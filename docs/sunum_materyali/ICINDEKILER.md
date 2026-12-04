# Sunum ve rapor materyali

**Özet rapor: `Fine_Tuning_Raporu.pdf`** (ne yapıldı, sonuçlar, yorumlar, karar). Grafikler: `grafik_tam_sistem.png`, `grafik_sadece_arama.png`, `grafik_loss.png`.

Proje sırasında alınan ekran görüntüleri ve terminal çıktıları. Rapordaki ve sunumdaki
"geliştirme süreci", "sonuçlar" ve "karşılaşılan sorunlar" bölümleri için.

## 1. Altyapı: Qdrant Docker'da

| Dosya | Ne gösteriyor |
|---|---|
| `01_docker_qdrant_konteyneri.png` | Docker Desktop'ta Qdrant konteyneri çalışıyor |
| `02_qdrant_yukleme_3242_parca.png` | 30 PDF'ten çıkan 3242 parçanın bge-m3 vektörleriyle Qdrant'a (`ai_kaynaklar_bge`) yüklenmesi |

## 2. Sistem çalışıyor: iki dilli, kaynak gösteren cevap

| Dosya | Ne gösteriyor |
|---|---|
| `03_site_attention_cevabi_kaynakli.png` | "Transformer'daki attention mekanizması nasıl işliyor?" sorusuna Türkçe, her cümlesi [n] ile kaynağa bağlı cevap; benzer soru önbellekten 1.5 sn'de geldi |
| `11_chatgpt_attention_cevabi_karsilastirma.txt` | Aynı soruya ChatGPT'nin cevabı (karşılaştırma için). ChatGPT daha öğretici ama kaynak göstermiyor ve örneği hatalı; bizim sistem kaynaklı ama formülü anlatan bölümü (3.2.1) getiremedi -> fine-tuning motivasyonu |

## 3. Değerlendirme: fine-tuning ÖNCESİ (test seti: 33 soru)

| Dosya | Ne gösteriyor |
|---|---|
| `09_test_once_ilk_deneme.txt` | İlk çalıştırma. Llama 3 "tuzak" sorusu aslında kaynakta varmış (d2l 11.8.1: 15T token) -> test seti düzeltildi |
| `10_test_once_final.txt` | Düzeltilmiş setle ÖNCE sonucu |

ÖNCE (tam sistem: hibrit arama + reranker + GPT):

| Ölçüm | Sonuç |
|---|---|
| Hit@8 | %97 (28/29) |
| Hit@3 | %76 (22/29) |
| MRR | 0.638 |
| Tuzak sorularda doğru ret | %100 (4/4) |

ÖNCE (sadece arama modeli, bge-m3): Hit@8 %90 · Hit@30 %97 · MRR 0.642

## 4. Fine-tuning

| Dosya | Ne gösteriyor |
|---|---|
| `04_egitim_verisi_uretimi_luna.png`, `04b_egitim_verisi_uretimi_cikti.txt` | GPT-5.6 Luna ile her parça için 1 Türkçe + 1 İngilizce soru üretimi: 6402 soru, ~15 dk, ~0.65 $ |
| `07_mac_egitim_baslangic.png` | Mac (Apple GPU / MPS) üzerinde eğitimin başlaması; test sorularına benzeyen 16 soru elendi (sızıntı önlemi) |
| `08_mac_egitim_loss_dususu.png` | Kısmi fine-tuning (son 4/24 katman, 50M parametre): loss 0.48 -> ~0.17, adım başı ~4 sn, 400 adım |
| `08b_mac_egitim_bitti_24dk.png` | Eğitim tamamlandı: 400 adım, 24.6 dk, ortalama train_loss 0.215 |

## 4b. Fine-tuning sonucu: sadece arama modeli (bge-m3, reranker yok)

| Dosya | Ne gösteriyor |
|---|---|
| `14_finetuning_once_sonra_sadece_arama.txt` | Eğitimin tam çıktısı ve 29 sorunun doğru kaynak sırası, önce -> sonra |

| Ölçüm | Önce | Sonra |
|---|---|---|
| Hit@8 | %90 | %86 |
| Hit@30 | %97 | **%100** |
| MRR | 0.642 | 0.640 |

Yorum: Genel sıralama değişmedi (8 soru iyileşti, 10 soru kötüleşti, 11 aynı). Ama
doğru kaynak artık her soruda ilk 30 aday içinde (reranker'a giden havuz). En çok
iyileşen sorular: 1 (attention formülü, 17 -> 8), 4 (pozisyon bilgisi, 14 -> 7),
10 (ezber/overfitting, ilk 30'da yoktu -> 15).

## 4c. Tam fine-tuning (Colab T4 GPU, modelin tamamı)

| Dosya | Ne gösteriyor |
|---|---|
| `17_colab_t4_gpu_baglandi.png` | Saat 15:20'de Colab'da ücretsiz T4 GPU bulundu (15 GB GPU belleği) |
| `18_colab_veri_paketi_yukleme.png` | Eğitim paketi (colab_paket.zip, 3 MB) yükleniyor |
| `19_colab_tam_egitim_basliyor.png` | 3242 parça, 6402 soru, 33 test sorusu yüklendi; bge-m3 (2.27 GB) indiriliyor |
| `20_colab_sizinti_onlemi_16_soru_elendi.png` | Sızıntı önlemi: test sorularına çok benzeyen (benzerlik ≥ 0.85) 16 üretilmiş soru eğitimden çıkarıldı, örnekleriyle |
| `22_colab_tam_egitim_sonuc.png` | Tam eğitim bitti (9.3 dk), SONRA ölçümü ve 29 sorunun önce -> sonra sırası |
| `23_colab_tam_egitim_loss_tablosu.png` | Tam eğitimin loss tablosu: 0.94 (10. adım) -> 0.24 (100. adım) |
| `24_colab_tam_egitim_soru_bazinda_sonuc.png` | Tam eğitim: 29 sorunun önce -> sonra sırası ve model kaydı |

Sadece arama modeli (bge-m3, reranker yok), aynı 29 soru, metin uzunluğu 384:

| Ölçüm | Önce (hazır bge-m3) | Kısmi FT (Mac, son 4/24 katman) | Tam FT (Colab T4, 24/24 katman) |
|---|---|---|---|
| Hit@8 | %90 | %86 | %90 |
| Hit@30 | %97 | **%100** | **%100** |
| MRR | 0.642 | 0.640 | 0.618 |

Yorum: İki fine-tuning de doğru kaynağı her soruda ilk 30 adaya (reranker havuzu) soktu, ama
genel sıralamayı (MRR) iyileştirmedi. Tam eğitimde iyileşen: 1 (17->8), 3 (4->1), 4 (14->3),
10 (yok->17), 11, 19; kötüleşen: 2 (1->4), 7 (1->3), 9 (2->4), 14 (2->18), 24 (4->8).

## 4d. Tam sistem testleri (arama + reranker + GPT)

| Dosya | Ne gösteriyor |
|---|---|
| `25_qdrant_yukleme_tam_model.txt` | Tam modelin vektörleriyle 3242 parçanın Qdrant'a yüklenmesi |
| `26_test_sonra_kismi_ft_tam_sistem.txt` | Kısmi FT ile tam sistem: Hit@8 %100, Hit@3 %76, MRR 0.646, tuzak %100 |
| `27_test_sonra_tam_ft_tam_sistem.txt` | Tam FT ile tam sistem: Hit@8 %97, Hit@3 %76, MRR 0.654, tuzak %100 |

| Ölçüm | Önce | Kısmi FT | Tam FT |
|---|---|---|---|
| Hit@8 | %97 | **%100** | %97 |
| Hit@3 | %76 | %76 | %76 |
| MRR | 0.638 | 0.646 | **0.654** |
| Tuzakta doğru ret | %100 | %100 | %100 |

## 5. Karşılaşılan sorunlar ve çözümleri

| Dosya | Sorun | Çözüm |
|---|---|---|
| `05_sorun_colab_gpu_atanamadi.png`, `06_sorun_colab_gpu_yok_hatasi.png` | Colab'da ücretsiz GPU yok ("Arka uç atanamadı") | Eğitim Mac'in GPU'sunda (MPS) yapıldı |
| `12_sorun_mps_dropout_hatasi.txt` | MPS'te hızlı attention (SDPA) eğitimde dropout'u desteklemiyor | Standart (eager) attention kullanıldı |
| `13_sorun_mac_bellek_yetmedi.txt` | Tüm modeli eğitmek Mac belleğine sığmadı (adım başı 3.5 dk + bellek hatası) | Kısmi fine-tuning: sadece son 4 katman, eğitimde 256 token |
| `15_sorun_kaggle_gpu_telefon_dogrulamasi.png` | Kaggle'da GPU seçeneği kapalı (gri) | Hesap telefonla doğrulandı |
| `16_sorun_kaggle_gpu_sirasi_queued.png` | Kaggle'da GPU sırası uzun sürdü (Queued) | Aynı anda Colab tekrar denendi, T4 bulundu |
| `21_sorun_colab_t4_bellek_yetmedi.png` | Colab T4'te (15 GB) modelin tamamını eğitmek belleğe sığmadı (CUDA out of memory). ÖNCE ölçümü tamamlandı: Hit@8 %90, MRR 0.627 | Kelime-gömme tablosu (256M parametre) donduruldu, 24 katmanın hepsi eğitildi; metin uzunluğu 384, mini-batch 8 |
| (ekran görüntüsü yok) | Lightning AI yeni kayıt almıyordu | Kullanılmadı |

## 6. Cevap kalitesi deneyleri

| Dosya | İçerik |
|---|---|
| `28_soru_bolme_ayri_vs_birlikte.md` | İki parçalı soru (overfitting nasıl anlaşılır + nasıl önlenir): ayrı sorunca 5 önleme yöntemi, birlikte sorunca 2. Soru bölme özelliğinin gerekçesi |
