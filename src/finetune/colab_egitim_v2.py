# =====================================================================
# bge-m3 FINE-TUNING v2 (Google Colab, T4 GPU) - zor negatiflerle
# Colab: Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU
#
# v1'den (colab_egitim.py) farkları:
#  - ZOR NEGATİF: her soru için hazır bge-m3'ün "yanlışlıkla" üst sıralara
#    koyduğu ama doğru bölüm OLMAYAN bir parça eklenir (10.-40. sıradan).
#    Model "benzer görünen ama yanlış" parçayı ayırt etmeyi öğrenir.
#    v1'de yalnızca rastgele (kolay) negatifler vardı; MRR neredeyse değişmedi.
#  - 2 tur (v1: 1 tur)
#  - Ölçüm ve sızıntı önlemi v1 ile birebir aynı (karşılaştırma adil olsun)
# Çıktı: bge-m3-ai-v2.zip (otomatik iner) -> proje/models/bge-m3-ai-v2
# =====================================================================
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "datasets", "accelerate"], check=True)

import json, random, zipfile, time
import torch
from google.colab import files
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers
from datasets import Dataset

assert torch.cuda.is_available(), "GPU yok! Çalışma zamanı türünü T4 GPU yap."
print("GPU:", torch.cuda.get_device_name(0))

# ---------- 1) paket ----------
if not os.path.exists("paket/egitim_ciftleri.jsonl"):
    print("colab_paket.zip dosyasını seç (proje/data/finetune/colab_paket.zip):")
    yuklenen = files.upload()
    zipfile.ZipFile(next(iter(yuklenen))).extractall("paket")
parcalar = json.load(open("paket/kaynak_chunks.json", encoding="utf-8"))
test = json.load(open("paket/ai_test_seti.json", encoding="utf-8"))["sorular"]
ciftler = [json.loads(l) for l in open("paket/egitim_ciftleri.jsonl", encoding="utf-8") if '"soru"' in l]
print(f"{len(parcalar)} parça | {len(ciftler)} üretilmiş soru | {len(test)} test sorusu")

TEMEL = "BAAI/bge-m3"
model = SentenceTransformer(TEMEL, device="cuda")
model.max_seq_length = 384

# ---------- 2) sızıntı önlemi (v1 ile aynı) ----------
test_sorular = [s["soru"] for s in test]
tv = model.encode(test_sorular, normalize_embeddings=True, batch_size=64, convert_to_tensor=True)
cv = model.encode([c["soru"] for c in ciftler], normalize_embeddings=True, batch_size=128,
                  show_progress_bar=True, convert_to_tensor=True)
benzerlik = (cv @ tv.T).max(dim=1).values.tolist()
ESIK = 0.85
tut = [i for i, b in enumerate(benzerlik) if b < ESIK]
elenen = len(ciftler) - len(tut)
ciftler = [ciftler[i] for i in tut]
cv = cv[tut]
print(f"Test sorularına çok benzeyen {elenen} soru elendi. Kalan: {len(ciftler)}")

# ---------- 3) ölçüm (v1 ile aynı: sadece dense arama) ----------
metinler = [p["text"] for p in parcalar]

def olc(m, etiket):
    pv = m.encode(metinler, normalize_embeddings=True, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    sonuc = []
    for s in test:
        if s["tur"] == "tuzak":
            continue
        soru = s["soru"]
        if s["tur"] == "takip":
            onceki = next(x for x in test if x["id"] == s["onceki"])
            soru = onceki["soru"] + " " + soru
        q = m.encode(soru, normalize_embeddings=True, convert_to_tensor=True)
        sira_idx = torch.topk(pv @ q, 30).indices.tolist()
        sonuc.append(next((r for r, i in enumerate(sira_idx, start=1)
                           if any(parcalar[i]["doc_id"] == b["doc"] and b["bolum"] in (parcalar[i]["section"] or "")
                                  for b in s["beklenen"])), None))
    n = len(sonuc)
    ozet = {"hit@8": sum(1 for r in sonuc if r and r <= 8) / n, "hit@30": sum(1 for r in sonuc if r) / n,
            "mrr@30": sum(1 / r for r in sonuc if r) / n}
    print(f"[{etiket}] dense Hit@8 %{100*ozet['hit@8']:.0f} | Hit@30 %{100*ozet['hit@30']:.0f} | MRR {ozet['mrr@30']:.3f}")
    return ozet, sonuc, pv

once, once_siralar, pv = olc(model, "ÖNCE")

# ---------- 4) zor negatif madenciliği ----------
# Her soru için hazır modelin 10.-40. sıraya koyduğu parçalardan, sorunun kendi
# bölümünden (section_id) OLMAYAN birini seç. İlk 10'u almıyoruz: orada başka bir
# kaynakta aynı konuyu doğru anlatan parça olabilir (yanlış negatif riski).
rng = random.Random(42)
negatifler, atlanan = [], 0
for bas in range(0, len(ciftler), 256):
    skor = cv[bas:bas+256] @ pv.T
    en_iyi = torch.topk(skor, 40, dim=1).indices.tolist()
    for c, aday in zip(ciftler[bas:bas+256], en_iyi):
        uygun = [i for i in aday[10:] if parcalar[i]["section_id"] != c["section_id"]]
        if uygun:
            negatifler.append(parcalar[rng.choice(uygun)]["text"])
        else:
            negatifler.append(None); atlanan += 1
uclu = [(c["soru"], c["metin"], n) for c, n in zip(ciftler, negatifler) if n]
print(f"Zor negatifli eğitim örneği: {len(uclu)} (negatif bulunamayan: {atlanan})")
del cv, tv, pv
torch.cuda.empty_cache()

# ---------- 5) eğitim ----------
for p in model[0].auto_model.embeddings.word_embeddings.parameters():
    p.requires_grad = False   # T4 belleği için (v1 ile aynı); 24 katmanın hepsi eğitiliyor
rng.shuffle(uclu)
veri = Dataset.from_dict({"anchor": [u[0] for u in uclu], "positive": [u[1] for u in uclu],
                          "negative": [u[2] for u in uclu]})
kayip = CachedMultipleNegativesRankingLoss(model, mini_batch_size=8)
args = SentenceTransformerTrainingArguments(
    output_dir="cikti", num_train_epochs=2, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=veri, loss=kayip).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

# ---------- 6) sonra ----------
sonra, sonra_siralar, _ = olc(model, "SONRA")
print("\nSoru bazında sıra (önce -> sonra), '-' = ilk 30'da yok:")
idler = [s["id"] for s in test if s["tur"] != "tuzak"]
for i, a, b in zip(idler, once_siralar, sonra_siralar):
    isaret = "↑" if (b or 99) < (a or 99) else ("↓" if (b or 99) > (a or 99) else " ")
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3} {isaret}")

# ---------- 7) kaydet + indir ----------
model.half()
model.save("bge-m3-ai-v2")
json.dump({"temel_model": TEMEL, "yer": "colab T4",
           "egitim": "v2: zor negatif (10.-40. sıra, farklı bölüm), 24/24 katman (kelime tablosu donuk), 2 tur",
           "egitim_sorusu": len(uclu), "elenen": elenen, "once": once, "sonra": sonra,
           "once_sira": once_siralar, "sonra_sira": sonra_siralar, "tarih": time.strftime("%Y-%m-%d %H:%M")},
          open("bge-m3-ai-v2/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)
with zipfile.ZipFile("bge-m3-ai-v2.zip", "w", zipfile.ZIP_STORED) as z:
    for kok, _, dosyalar in os.walk("bge-m3-ai-v2"):
        for d in dosyalar:
            z.write(os.path.join(kok, d))
print(f"bge-m3-ai-v2.zip hazır ({os.path.getsize('bge-m3-ai-v2.zip')/1e9:.2f} GB), indiriliyor...")
files.download("bge-m3-ai-v2.zip")
