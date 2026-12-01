# =====================================================================
# bge-m3 FINE-TUNING (Google Colab, GPU)
# Bu dosya Colab'da tek hücre olarak çalıştırılır. Çalışma > Çalışma zamanı
# türünü değiştir > T4 GPU seçili olmalı.
#
# Adımlar:
#  1) colab_paket.zip yüklenir (eğitim çiftleri + parçalar + test seti)
#  2) Test sorularına çok benzeyen üretilmiş sorular elenir (sızıntı önlemi)
#  3) ÖNCE: hazır bge-m3 ile test setinde sadece-arama (dense) ölçümü
#  4) Eğitim: MultipleNegativesRankingLoss (soru -> doğru parça). 24 katmanın
#     hepsi eğitilir; sadece kelime-gömme tablosu (250k x 1024) dondurulur,
#     yoksa T4'ün 15 GB belleği yetmiyor.
#  5) SONRA: aynı ölçüm, eğitilmiş modelle
#  6) Model fp16 olarak kaydedilir ve bge-m3-ai.zip indirilir
# =====================================================================
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # bellek parçalanmasını azaltır
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "datasets", "accelerate"], check=True)

import json, os, random, zipfile, time
import numpy as np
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
    print("colab_paket.zip dosyasını seç:")
    yuklenen = files.upload()
    zipfile.ZipFile(next(iter(yuklenen))).extractall("paket")
parcalar = json.load(open("paket/kaynak_chunks.json", encoding="utf-8"))
test = json.load(open("paket/ai_test_seti.json", encoding="utf-8"))["sorular"]
ciftler = [json.loads(l) for l in open("paket/egitim_ciftleri.jsonl", encoding="utf-8") if '"soru"' in l]
print(f"{len(parcalar)} parça | {len(ciftler)} üretilmiş soru | {len(test)} test sorusu")

TEMEL = "BAAI/bge-m3"
model = SentenceTransformer(TEMEL, device="cuda")
model.max_seq_length = 384   # Mac'teki ölçümle aynı; bellek için de daha uygun

# ---------- 2) sızıntı önlemi ----------
test_sorular = [s["soru"] for s in test]
tv = model.encode(test_sorular, normalize_embeddings=True, batch_size=64)
cv = model.encode([c["soru"] for c in ciftler], normalize_embeddings=True, batch_size=128, show_progress_bar=True)
benzerlik = (cv @ tv.T).max(axis=1)
ESIK = 0.85
elenen = [(c["soru"], test_sorular[int((cv[i:i+1] @ tv.T).argmax())]) for i, c in enumerate(ciftler) if benzerlik[i] >= ESIK]
ciftler = [c for i, c in enumerate(ciftler) if benzerlik[i] < ESIK]
print(f"Test sorularına çok benzeyen {len(elenen)} soru elendi. Kalan: {len(ciftler)}")
for a, b in elenen[:5]:
    print("   elenen:", a, " ~ ", b)

# ---------- 3) ölçüm fonksiyonu (sadece dense arama, reranker yok) ----------
metinler = [p["text"] for p in parcalar]

def olc(m, etiket):
    pv = m.encode(metinler, normalize_embeddings=True, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    sonuc = []
    for s in test:
        if s["tur"] == "tuzak":
            continue
        soru = s["soru"]
        if s["tur"] == "takip":   # takip sorusunu önceki soruyla birleştir (basit bağlam)
            onceki = next(x for x in test if x["id"] == s["onceki"])
            soru = onceki["soru"] + " " + soru
        q = m.encode(soru, normalize_embeddings=True, convert_to_tensor=True)
        sira_idx = torch.topk(pv @ q, 30).indices.tolist()
        sira = next((r for r, i in enumerate(sira_idx, start=1)
                     if any(parcalar[i]["doc_id"] == b["doc"] and b["bolum"] in (parcalar[i]["section"] or "")
                            for b in s["beklenen"])), None)
        sonuc.append(sira)
    n = len(sonuc)
    ozet = {"hit@8": sum(1 for r in sonuc if r and r <= 8) / n, "hit@30": sum(1 for r in sonuc if r) / n,
            "mrr@30": sum(1 / r for r in sonuc if r) / n}
    print(f"[{etiket}] dense Hit@8 %{100*ozet['hit@8']:.0f} | Hit@30 %{100*ozet['hit@30']:.0f} | MRR {ozet['mrr@30']:.3f}")
    return ozet, sonuc

once, once_siralar = olc(model, "ÖNCE")

# ---------- 4) eğitim ----------
# Bellek: 250 bin kelimelik gömme tablosu modelin yarısı (256M parametre). Onu dondurunca
# gradyan + optimizer belleği ~3 GB azalır; 24 transformer katmanının hepsi yine eğitilir.
for p in model[0].auto_model.embeddings.word_embeddings.parameters():
    p.requires_grad = False
egitilen = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Eğitilen: {egitilen/1e6:.0f}M parametre (24/24 katman, kelime tablosu hariç)")
del cv, tv
torch.cuda.empty_cache()
random.Random(42).shuffle(ciftler)
veri = Dataset.from_dict({"anchor": [c["soru"] for c in ciftler], "positive": [c["metin"] for c in ciftler]})
kayip = CachedMultipleNegativesRankingLoss(model, mini_batch_size=8)
args = SentenceTransformerTrainingArguments(
    output_dir="cikti", num_train_epochs=1, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,   # aynı parça bir batch'te iki kez olmasın
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=veri, loss=kayip).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

# ---------- 5) sonra ----------
sonra, sonra_siralar = olc(model, "SONRA")
print("\nSoru bazında sıra (önce -> sonra):")
idler = [s["id"] for s in test if s["tur"] != "tuzak"]
for i, a, b in zip(idler, once_siralar, sonra_siralar):
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3}")

# ---------- 6) kaydet + indir ----------
model.half()
model.save("bge-m3-ai")
json.dump({"temel_model": TEMEL, "yer": "colab T4", "egitim": "24/24 katman (kelime tablosu donuk), 1 tur",
           "egitim_sorusu": len(ciftler), "elenen": len(elenen), "once_sira": once_siralar, "sonra_sira": sonra_siralar,
           "once": once, "sonra": sonra, "tarih": time.strftime("%Y-%m-%d %H:%M")},
          open("bge-m3-ai/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)
with zipfile.ZipFile("bge-m3-ai.zip", "w", zipfile.ZIP_STORED) as z:
    for kok, _, dosyalar in os.walk("bge-m3-ai"):
        for d in dosyalar:
            z.write(os.path.join(kok, d))
print(f"bge-m3-ai.zip hazır ({os.path.getsize('bge-m3-ai.zip')/1e9:.2f} GB), indiriliyor...")
files.download("bge-m3-ai.zip")
