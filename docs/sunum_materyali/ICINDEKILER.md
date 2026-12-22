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
| `29`–`36` (test sonuçları), `37`/`38` (teşhis), `39`/`40` (denemeler) | **Kaynak sayısı 30'dan 204'e çıkınca arama başarısı düştü** (11 Aralık). Yeni 100 soruluk sette v3 ile Hit@8: dev %82, final %76 (eski 30 kaynakta %97). Kanıtlar: (1) Kaçan 20 sorunun hepsinin PDF'i ve parçaları sistemde var, test etiketleri de eşleşiyor, yani kaynak eksik değil. (2) `tests/diagnose.py`: dev setinde kaçan 10 sorunun 9'unda doğru parça reranker'a ulaşıyor ama **hazır reranker onu 8. sıranın altına itiyor**. Soru 87'de bizim fine-tune modelimiz doğru parçayı 1. sıraya koyuyor, reranker 22. sıraya düşürüyor. (3) Kaçan 10 sorunun 9'u Türkçe: Türkçe kaçırma %21 (9/42), İngilizce %7 (1/14). Hazır reranker "Türkçe soru, İngilizce metin" eşleşmesinde zayıf. (4) Reranker'ı kapatmak (`none`: Hit@8 %80, MRR 0.468) ya da oyunu azaltmak (`fuse`: Hit@8 %82, MRR 0.438) ortalamayı düşürdü (reranker'lı hali: Hit@8 %82, MRR 0.524). Yani reranker ortalamada faydalı, sadece Türkçe sorularda yanılıyor | **Denenecek:** reranker'ı da kendi verimizle fine-tune etmek (`backend/finetune/colabReranker.py`, Colab T4). 7000 Türkçe + 3000 İngilizce üretilmiş soru, her biri 1 doğru parça + 3 zor negatif. Başarı ölçütü: dev setinde Hit@8 ve MRR'nin %82 / 0.524'ten yükselmesi. Final seti, karar verildikten sonra yalnızca bir kez ölçülecek. Sonuç bu satıra eklenecek |

## 6. Cevap kalitesi deneyleri

| Dosya | İçerik |
|---|---|
| `28_soru_bolme_ayri_vs_birlikte.md` | İki parçalı soru (overfitting nasıl anlaşılır + nasıl önlenir): ayrı sorunca 5 önleme yöntemi, birlikte sorunca 2. Soru bölme özelliğinin gerekçesi |

## 7. 100 soruluk yeni test seti: v2 ve v3 karşılaştırması (11 Aralık 2026)

193 kaynağa çıkıldıktan sonra yeni test seti (`tests/questions_100.json`, dev 62 + final 38 soru) ile yalnız arama (`--no-api`) ölçümü.

| Dosya | İçerik |
|---|---|
| `29_test_v2_v3_karsilastirma_100_soru.txt` | v3: eski set Hit@8 %86 / MRR 0.478, dev %82 / 0.524, final %76 / 0.422. v2: eski set %79 / 0.431, dev %80 / 0.519. Sonda `--split finalü` yazım hatası (0 soru, sıfıra bölme) |
| `30_test_v2_final_split.txt` | v2 final: Hit@8 %74 / MRR 0.413 |
| `31_ekran_v3_eski_set_sonuc.png` | Ekran görüntüsü: v3, eski 33 soruluk set (Hit@8 %86, MRR 0.478) |
| `32_ekran_v3_dev_sonuc.png` | Ekran görüntüsü: v3, dev seti (Hit@8 %82, MRR 0.524) |
| `33_ekran_v3_final_sonuc.png` | Ekran görüntüsü: v3, final seti (Hit@8 %76, MRR 0.422) |
| `34_ekran_v2_eski_set_sonuc.png` | Ekran görüntüsü: v2, eski set (Hit@8 %79, MRR 0.431) |
| `35_ekran_v2_dev_sonuc_ve_finalu_hatasi.png` | Ekran görüntüsü: v2, dev seti (Hit@8 %80, MRR 0.519) + `finalü` yazım hatası |
| `36_ekran_v2_final_sonuc.png` | Ekran görüntüsü: v2, final seti (Hit@8 %74, MRR 0.413) |

Not: Kaçırılan 20 sorunun hepsinin PDF'i ve parçaları sistemde var, test etiketleri de eşleşiyor. Yani sorun eksik kaynak değil, arama sıralaması. Sıralamanın hangi aşamada kaybedildiği `tests/diagnose.py` ile incelenecek.
| `37_teshis_reranker_sorunu_dev.txt` | `tests/diagnose.py` çıktısı (v3, dev): kaçan 10 sorunun 9'unda doğru parça reranker'a ulaşıyor ama reranker 8'in altına itiyor. Soru 87: bizim model 1. sıra, reranker sonrası 22. sıra. Sorun fine-tune modelimizde değil, hazır reranker'da |
| `38_ekran_teshis_reranker_sorunu_dev.png` | Ekran görüntüsü: diagnose çıktısı (37 numaralı dosyanın ekran hali) |
| `39_ekran_v3_dev_fuse.png` | Deneme: reranker tek başına karar vermesin, dense + BM25 + reranker sıraları RRF ile birleşsin (`--rerank=fuse`). Hit@8 %82 (aynı), Hit@3 %54, MRR 0.438 (daha kötü) |
| `40_ekran_v3_dev_reranker_yok.png` | Deneme: reranker kapalı (`--rerank=none`). Hit@8 %80, Hit@3 %59, MRR 0.468 (daha kötü). Sonuç: reranker ortalamada faydalı, kapatmak ya da oyunu azaltmak çözüm değil |
| `41_sorun_colab_gpu_kota_reranker.png` | Sorun: reranker eğitimi için Colab'da "GPU arka ucuna bağlanılamıyor" (ücretsiz kota doldu). Çözüm: başka bir Google hesabıyla Colab'a girildi, T4 bulundu (Kaggle sürümü `backend/finetune/kaggleReranker.py` yedek olarak hazır) |
| `42_colab_reranker_t4_baglandi.png` | Reranker eğitimi ikinci hesapta T4 GPU'ya bağlandı ve çalışmaya başladı |
| `43_colab_reranker_once_ve_egitim.png` | Reranker fine-tuning (Colab T4): 54 benzer soru elendi (sızıntı), 10000 eğitim + 600 ölçüm sorusu, 9903 eğitim örneği. ÖNCE (hazır reranker, 16 aday): tr 1. sıra %84, ilk 3 %93, MRR 0.895; en %84 / %95 / 0.899. Loss satırları |
| `44_colab_reranker_sonra.png` | Eğitim bitti (2476 adım, 53.1 dk). SONRA: tr 1. sıra %92, ilk 3 %98, MRR 0.950; en %91 / %97 / 0.945. Model `bge-reranker-ai-v1.zip` (1.15 GB). Not: bu ölçüm üretilmiş sorularla; asıl ölçüm `tests/eval.py` dev seti |
| `45_ekran_v3_dev_reranker_ft.png` | **Fine-tune reranker ile dev testi:** Hit@8 %89 (50/56), Hit@3 %59, MRR 0.515. Önceki (hazır reranker): %82 / %57 / 0.524. Kurtarılan: 35, 38, 62, 74, 76, 87. Yeni kaçan: 17, 27. Kaçanların hepsi Türkçe (6/42 = %14, önce %21); İngilizce 0/14 |
| `46_cikti_v3_final_reranker_ft.txt` | **Fine-tune reranker ile FINAL testi (34 soru, bir kez):** Hit@8 %79 (27/34), Hit@3 %47, MRR 0.417. Önceki (hazır reranker): %76 (26/34) / %53 / 0.422. Kurtarılan: 23, 42, 75, 80, 88. Yeni kaçan: 15, 39, 49, 68 (hepsi Türkçe, önce 4-8. sıradaydı). Dev + final birlikte: Hit@8 72/90 → 77/90 (%80 → %86) |
| `47_cikti_v3_dev_sadece_dense.txt` | Deneme: sadece fine-tune bge-m3 v3 (BM25 yok, reranker yok, `--rerank=dense`). Dev: Hit@8 %80 (45/56), Hit@3 %57, MRR 0.451. Fine-tune reranker'lı sistemden (%89) kötü. Kaçan 11 sorunun hepsi Türkçe; İngilizce 14/14. Sonuç: reranker gerekli, BM25+reranker birlikte katkı veriyor |
| `48_cikti_paralel_dil_testi.txt` | **Paralel dil testi** (`tests/questions_parallel.json`): dev setindeki 50 normal soru hem Türkçe hem İngilizce, beklenen kaynak aynı. Bizim reranker ile: TR 43/50, EN 41/50. Sadece dense: TR 40/50, EN 41/50. Sonuç: dil sorun değil; Türkçe sorulardaki düşük oran o soruların zor konulardan seçilmesinden. 6 soru iki dilde de kaçıyor (14, 17, 22, 27, 45, 82); çoğunda doğru makale bulunuyor ama beklenen bölüm (section) değil |
| `49_ekran_v3_dev_jina_v35.png`, `49_cikti_v3_dev_jina_v35.txt` | **Jina denemesi, 1. adım: hazır jina-reranker-v3.5 (listwise, float32, 30 aday) ile dev testi** (ekran görüntüsü + tam çıktı): Hit@8 %91 (51/56), Hit@3 %71, MRR 0.610. Bizim fine-tune reranker: %89 / %59 / 0.515. Jina 17, 22, 27 ve 86'yı kurtardı; 38 ve 76'yı kaçırdı. Bedeli hız: soru başına ortanca 30 sn (bizim reranker 3.5 sn), float32 + Mac MPS |
| `50_ekran_v3_dev_jina_hizli.png` | **Jina denemesi, 2. adım: float16 + 20 aday** (`--dtype=float16 --candidates=20`). Dev: Hit@8 %88 (49/56), Hit@3 %71, MRR 0.603. Süre: soru başına ortanca 10.5 sn (1. adımda 30 sn). Sıralama kalitesi korundu; 62 ve 74 kaçtı (büyük ihtimalle 20 adayın dışında kaldılar). Bizim fine-tune reranker: %89 / %59 / 0.515, 3.5 sn |
| `51_ekran_v3_dev_jina_f16_30.png` | **Jina denemesi, 3. adım: float16 + 30 aday.** Dev: Hit@8 %91 (51/56), Hit@3 %71, MRR 0.610, yani 1. adımla birebir aynı kalite. Süre: soru başına ortanca 16.4 sn, en uzun 28 sn (1. adımda ortanca 30, en uzun 143 sn). Sonuç: float16 kaliteyi bozmuyor; 2. adımdaki 2 kayıp aday sayısının 20'ye düşmesinden |
| `52_ekran_v3_final_jina.png` | **Jina denemesi, 4. adım: FINAL testi (34 soru, bir kez)**, float16 + 30 aday. Hit@8 %88 (30/34), Hit@3 %56, MRR 0.466. Önceki finaller: hazır bge %76 / %53 / 0.422; bizim fine-tune reranker %79 / %47 / 0.417. Jina final setinde üç ölçüde de en iyi. Kaçanlar: 49, 65, 75, 88 |
| `53_ekran_site_ilerleme_ekrani.jpg` | Sitede canlı ilerleme ekranı (`/api/ask_stream`): soru beklenirken adımlar (context → search → rerank, 30 aday → check → write), sayaç ve kaynak yerinde parıldayan kutular. Site artık v3 (bge-m3-ai-v3) + Jina v3.5 |
| `54_ekran_site_v3_jina_cevap.jpg` | Aynı sorunun cevabı: GQA sorusu, 3 kaynak, 28.3 sn (sohbet bağlamı adımı dahil). [1] tıklanınca GQA makalesi s. 2'de doğru cümle vurgulandı ("Grouped-query attention divides query heads into G groups...") |

## 8. Hiç test edilmemiş 77 kaynak için yeni test seti (14 Aralık 2026)

204 kaynaktan 77'sini önceki test setlerinin hiçbir sorusu kapsamıyordu. Bu kaynaklar çıkarılmadı, her biri için yeni soru yazıldı (`tests/questions_77.json`). Sistem: v3 (bge-m3-ai-v3) + jina-reranker-v3.5, 30 aday, yalnız arama (`--no-api`).

| Dosya | İçerik |
|---|---|
| `55_ekran_v3_jina_77_kaynak_dev.png`, `55_cikti_v3_jina_77_kaynak_dev.txt` | **77 kaynak seti, dev (52 soru: 43 tr, 9 en):** Hit@8 %96 (50/52), Hit@3 %83 (43/52), MRR 0.691, 27 soru 1. sırada. Kaçan iki soru da İngilizce: 113 (GPT-2 eğitim verisi) ve 137 (GSM8K verifier'ları). Türkçe kaçırma 0/43. Farklı kaynak ve soruları ölçtüğü için 100 soruluk setin sonuçlarıyla doğrudan kıyaslanmaz. Sonuç dosyası `tests/results/eval_yeni77_dev_20261214_1423.json` |
| `56_ekran_site_soru137_gsm8k_cevap.png` | Testte kaçan 137 sitede doğru cevaplandı. Testte ilk 8'in 8'i de GSM8K makalesinden ama beklenen "4.2 Verification" yerine "4 Methods" geldi. O parçadaki yöntem cümlesi PDF'te vurgulandı. Kaçırma, test etiketinin katılığından |
| `57_ekran_site_soru113_gpt2_cevap.png` | Testte kaçan 113 sitede doğru cevaplandı ama asıl bölümden değil: GPT-2'nin "2.1 Training Dataset" bölümü gelmedi, cevap GPT-2 özetinden ve Extracting Training Data makalesinden yazıldı. 2.1'in orta parçası Table 1'in Fransızca örnekleriyle dolu (parçalama gürültüsü) |
| `59_ekran_v3_jina_77_kaynak_final.png`, `59_cikti_v3_jina_77_kaynak_final.txt` | **77 kaynak seti, FINAL (25 soru, bir kez):** Hit@8 %92 (23/25), Hit@3 %68 (17/25), MRR 0.568. Kaçan: 121 (tr, LaMDA: doğru makale, 4.1 yerine 7 Results geldi) ve 160 (en, MMLU: asıl makaleden sadece Introduction, ilk sıralar MMLU'yu kullanan başka makalelerin). Belge düzeyinde 25/25 |

## 9. Bütün test sonuçlarının üç kuralla yeniden puanlanması (14 Aralık 2026)

Test yeniden çalıştırılmadı. Her sonuç dosyasındaki ilk 8 parça üç kuralla yeniden sayıldı: (1) bölüm, yani resmi kural; (2) üst bölüm de kabul ("4 Methods" → "4.2"); (3) belge düzeyi, yani sadece doğru makale ya da kitap.

| Dosya | İçerik |
|---|---|
| `58_cikti_yeniden_puanlama_tum_testler.txt` | Resmi kural bütün dosyalarda resmi sayıları birebir verdi (betik doğru). Üst bölüm kuralı yalnız 2 soruyu değiştiriyor (eski setten 5, yeni setten 137). Şu anki sistemde (v3 + Jina) kaçan bütün sorularda doğru makale ilk 8'de: dev 51/56 → 56/56, final 30/34 → 34/34, 77 set dev 50/52 → 52/52, 77 set final 23/25 → 25/25. Kaçırmalar "yanlış belge" değil, "doğru belgenin yanlış bölümü". Bu durumda cevabın doğru mu eksik mi olduğu ayrıca ölçülmeli |

## 10. Testte kaçan 13 sorunun cevap kontrolü (14 Aralık 2026)

`tests/answerCheck.py` ile kaçan 13 soru (100 soruluk setten 9, 77 kaynak setinden 4) sitedeki akışla çalıştırıldı: soru bölme, kontrol ve cevap, önbellek kapalı. Cevaplar `tests/results/answers_missed_20261214_1524.json` dosyasında.

| Dosya | İçerik |
|---|---|
| `60_ekran_cevap_kontrolu_13_soru.png`, `60_cikti_cevap_kontrolu_13_soru.txt` | 13/13 cevaplandı. Beklenen bölümün metniyle karşılaştırma: 10 doğru ve tam, 1 doğru ama ayrıntı eksik (113), 2 kısmen (38 Atlas, 76 GPTQ/AWQ mekanizması). Yanlış bilgi yok; eksik kısımlarda sistem "kaynakta yok" dedi. Sitedeki akışta beklenen bölüm 2/13 soruda geldi (testte 0/13). Kısmen cevaplanan ikisi birden çok yöntemi karşılaştıran ve soru bölmenin devreye girmediği sorular |

## 11. Başlık düzeltmesinden sonra dört set, sitedeki akışla (17 Aralık 2026)

Bozuk başlıklar düzeltildi (şekil içi büyük yazı, yazar kurumu, tarih), parçalar yeniden oluşturuldu (16.761) ve Qdrant'a baştan yüklendi. Testler `eval.py --site` ile sitenin akışıyla (soru bölme + komşu parçalar) çalıştırıldı. Sonuç dosyaları `tests/results/eval_site_*_20261217_*.json`.

| Dosya | İçerik |
|---|---|
| `61_ekran_site_100_final.png` | 100 soru final: Hit@8 30/34 (%88), Hit@3 %53, MRR 0.467 (önceki %88) |
| `62_ekran_site_100_dev.png` | 100 soru dev: Hit@8 52/56 (%93), Hit@3 %71, MRR 0.644 (önceki %91) |
| `63_ekran_site_77_final.png` | 77 kaynak final: Hit@8 24/25 (%96), Hit@3 %68, MRR 0.576 (önceki %92) |
| `64_ekran_site_77_dev.png` | 77 kaynak dev: Hit@8 50/52 (%96), Hit@3 %85, MRR 0.693 (önceki %96) |

Kaçan 11 sorunun hepsinde doğru makale bulunanlar arasında. Aynı sorular sitede de soruldu: site ve test 10 soruda birebir aynı parçaları buldu, 11 sorunun hepsi kaynaklı cevaplandı, yanlış bilgi yok.

## 12. Temel kavram testi, 276 kaynak (18 Aralık 2026)

Kaynaklar 276'ya çıkarıldı (21.701 parça) ve Qdrant'a yüklendi (`bge_ft_v3`). 32 "nedir / nasıl çalışır" sorusu sitenin akışıyla, API'siz test edildi (`tests/questions_temel.json`, dev). Sonuç dosyası `tests/results/eval_temel_once_20261218_1609.json`. Kaynak çeşitliliği kuralından (bir PDF'ten en fazla 3 parça) önceki sonuç.

| Dosya | İçerik |
|---|---|
| `65_ekran_temel_32_soru_once.png` | Hit@8 28/32 (%88), Hit@3 24/32 (%75), MRR 0.629; doğru belge 30/32 (%94) |
| `65_cikti_temel_32_soru_once.txt` | Aynı testin tam terminal çıktısı |

Bölümü kaçan 4 soru: 304 (CNN), 318 (hybrid search), 323 (RLHF), 325 (GAN).

## 13. Kaynak çeşitliliği kuralından sonra temel kavram testi (18 Aralık 2026)

`retrieval/pipeline.py`'ye `pickVaried` eklendi: reranker sırasından 8 parça seçilirken aynı bölüm iki kez alınmıyor, bir PDF'ten en fazla 3 parça alınıyor. Aynı 32 soru tekrar test edildi. Sonuç dosyası `tests/results/eval_temel_cesitli_20261218_1634.json`.

| Dosya | İçerik |
|---|---|
| `66_ekran_temel_32_soru_cesitli.png` | Hit@8 28/32 (%88), Hit@3 24/32 (%75), MRR 0.635 (önce 0.629); doğru belge 31/32 (%97, önce %94) |

Bir soruda aynı PDF'ten gelen en fazla parça 8'den 3'e indi, soru başına farklı kaynak sayısı ortalama 3,8'den 5,2'ye çıktı. GAN sorusunda d2l'in GAN bölümü artık listede.

## 14. Reranker karşılaştırması: dense, hibrit, hibrit + reranker (21 Aralık 2026)

Aynı 100 soru (`tests/questions_100.json`, 90 ölçülen soru; 10 tuzak soru sayılmıyor) üç şekilde, sadece arama yapılarak (GPT'siz) test edildi. 276 kaynak, `bge_ft_v3`. Komut: `bash tests/rerankCompare.sh`.

| Dosya | İçerik |
|---|---|
| `67_ekran_karsilastirma_dense_100.png` | Sadece dense: Hit@8 69/90 (%77), Hit@3 50/90 (%56), MRR 0.416, doğru belge %96 |
| `68_ekran_karsilastirma_hibrit_100.png` | Hibrit (dense + BM25, RRF): Hit@8 65/90 (%72), Hit@3 50/90 (%56), MRR 0.428, doğru belge %98 |
| `69_ekran_karsilastirma_reranker_100.png` | Hibrit + jina-reranker-v3.5 (sitenin kullandığı): Hit@8 75/90 (%83), Hit@3 61/90 (%68), MRR 0.552, doğru belge %99 |
| `70_grafik_reranker_karsilastirma.png` | Üç yöntemin grafiği |

Reranker, hibrit sıralamaya göre 36 soruda doğru bölümü yukarı taşıdı, 13 soruda aşağı indirdi, 41 soruda değiştirmedi. Örnek: 48. soru ("StarCoder eğitim verisindeki kişisel bilgileri nasıl temizledi?") hibritte ilk 8'de yoktu, reranker ile 1. sıraya çıktı. 12. soruda ("word2vec'teki negatif örnekleme ne işe yarar?") BM25 eklenince doğru bölüm 1.'den 5.'ye düştü, reranker tekrar 1.'ye çıkardı.

Not: Hibrit tek başına Hit@8'de dense'ten düşük (%72'ye karşı %77), ama doğru belgeyi daha sık buluyor (%98'e karşı %96). BM25 kelime eşleşmesiyle doğru belgeyi getiriyor ama sıralamayı bozabiliyor. Reranker bu sıralamayı düzeltiyor.

Sonuç dosyaları: `tests/results/eval_karsilastirma_dense_100_20261221_1344.json`, `eval_karsilastirma_hibrit_100_20261221_1345.json`, `eval_karsilastirma_reranker_100_20261221_1411.json`.

## 15. Son sistem testleri, 276 kaynak (21 Aralık 2026)

Rapor 9. bölüm için son sistemle yapılan testler. Komut: `bash tests/finalTests.sh`. Önbellek kapalı.

| Dosya | İçerik |
|---|---|
| `71_ekran_final_100_tam_sistem.png` | 100 soru, tam sistem (soru bölme + arama + reranker + GPT): Hit@8 78/90 (%87), Hit@3 68/90 (%76), MRR 0.639, doğru belge %99, beklenen bölüme atıf 76/90 (%84), normal sorular %100 cevaplandı, 10 tuzak sorunun 10'u reddedildi |
| `72_ekran_final_77_site.png` | 77 kapsama sorusu, site yolu (GPT'siz): Hit@8 68/77 (%88), Hit@3 %78, MRR 0.618, doğru belge %99 |
| `73_ekran_final_temel_32_site.png` | 32 temel kavram sorusu, site yolu: Hit@8 28/32 (%88), Hit@3 %75, MRR 0.635, doğru belge %97 |

Cevap süresi (100 soru, tam sistem): normal sorularda ortalama 24.8 s, medyan 24.5 s, %90'ı 29.3 s altında, en uzun 34.6 s; 90 sorunun 6'sı 30 s'yi geçti, 40 s'yi geçen yok. Tuzak sorularda ortalama 23.4 s.

Kaçan bölümlerin çoğunda doğru makale bulunuyor ama yöntem bölümü yerine Abstract/Introduction geliyor (örnek: 15 ALiBi, 23 Anthropic RLHF, 40 Lost in the Middle, 62 filigran).

Bulunan hata: İngilizce tuzak sorular (92, 95, 98) Türkçe ret mesajıyla cevaplanıyor ("Üzgünüm, şu an buna cevap veremiyorum.").

Sonuç dosyaları: `tests/results/eval_final_100_tam_20261221_1538.json`, `eval_final_77_site_20261221_1601.json`, `eval_final_temel_site_20261221_1613.json`.
