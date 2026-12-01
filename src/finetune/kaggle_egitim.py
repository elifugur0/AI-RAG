# =====================================================================
# bge-m3 TAM FINE-TUNING (Kaggle, GPU)
# Kaggle notebook'unda tek hücre olarak çalışır.
#   - Ayarlar: Accelerator = GPU T4 x2 (ya da P100), Internet = On
#   - Input: colab_paket.zip'in yüklendiği dataset (egitim_ciftleri.jsonl,
#     kaynak_chunks.json, ai_test_seti.json)
# Mac'teki kısmi eğitimden (son 4/24 katman) farkı: burada modelin TAMAMI eğitilir.
# Çıktı: /kaggle/working/bge-m3-ai-tam.zip  (Output sekmesinden indirilir)
# =====================================================================
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"      # T4 x2 olsa da tek GPU kullan (daha sorunsuz)
os.environ["WANDB_DISABLED"] = "true"
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U",
                "sentence-transformers", "datasets", "accelerate"], check=True)

import glob, json, random, time, zipfile
import torch
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

assert torch.cuda.is_available(), "GPU yok! Sağdaki Settings > Accelerator: GPU T4 x2 seç."
print("GPU:", torch.cuda.get_device_name(0))

# ---------- 1) veriyi bul (Kaggle zip'i açmış da olabilir, açmamış da) ----------
def bul(ad):
    s = glob.glob(f"/kaggle/input/**/{ad}", recursive=True)
    return s[0] if s else None

if not bul("egitim_ciftleri.jsonl"):
    z = bul("colab_paket.zip")
    assert z, "Veri bulunamadı! Sağdaki Input bölümüne colab_paket.zip'in olduğu dataset'i ekle."
    zipfile.ZipFile(z).extractall("/kaggle/working/paket")

def yol(ad):
    return bul(ad) or f"/kaggle/working/paket/{ad}"

parcalar = json.load(open(yol("kaynak_chunks.json"), encoding="utf-8"))
test = json.load(open(yol("ai_test_seti.json"), encoding="utf-8"))["sorular"]
ciftler = [json.loads(l) for l in open(yol("egitim_ciftleri.jsonl"), encoding="utf-8") if '"soru"' in l]
print(f"{len(parcalar)} parça | {len(ciftler)} üretilmiş soru | {len(test)} test sorusu")

TEMEL = "BAAI/bge-m3"
MAX_LEN = 384      # Mac'teki ÖNCE ölçümüyle aynı (karşılaştırma adil olsun)
model = SentenceTransformer(TEMEL, device="cuda")
model.max_seq_length = MAX_LEN

# ---------- 2) sızıntı önlemi ----------
test_sorular = [s["soru"] for s in test]
tv = model.encode(test_sorular, normalize_embeddings=True, convert_to_tensor=True)
cv = model.encode([c["soru"] for c in ciftler], normalize_embeddings=True, batch_size=128,
                  show_progress_bar=True, convert_to_tensor=True)
enbuyuk, _ = (cv @ tv.T).max(dim=1)
ESIK = 0.85
elenen = sum(1 for v in enbuyuk.tolist() if v >= ESIK)
ciftler = [c for c, v in zip(ciftler, enbuyuk.tolist()) if v < ESIK]
print(f"Test sorularına çok benzeyen {elenen} soru elendi. Eğitimde kalan: {len(ciftler)}")

# ---------- 3) ölçüm (sadece dense arama) ----------
def olc(m, etiket):
    pv = m.encode([p["text"] for p in parcalar], normalize_embeddings=True, batch_size=64,
                  show_progress_bar=True, convert_to_tensor=True)
    siralar = []
    for s in test:
        if s["tur"] == "tuzak":
            continue
        soru = s["soru"]
        if s["tur"] == "takip":
            onceki = next(x for x in test if x["id"] == s["onceki"])
            soru = onceki["soru"] + " " + soru
        q = m.encode(soru, normalize_embeddings=True, convert_to_tensor=True)
        enyakin = torch.topk(pv @ q, 30).indices.tolist()
        siralar.append(next((r for r, i in enumerate(enyakin, start=1)
                             if any(parcalar[i]["doc_id"] == b["doc"] and b["bolum"] in (parcalar[i]["section"] or "")
                                    for b in s["beklenen"])), None))
    n = len(siralar)
    ozet = {"hit@8": round(sum(1 for r in siralar if r and r <= 8) / n, 3),
            "hit@30": round(sum(1 for r in siralar if r) / n, 3),
            "mrr@30": round(sum(1 / r for r in siralar if r) / n, 3)}
    print(f"\n[{etiket}] sadece-arama  Hit@8 %{100*ozet['hit@8']:.0f} | Hit@30 %{100*ozet['hit@30']:.0f} | MRR {ozet['mrr@30']:.3f}\n")
    return ozet, siralar

once, once_sira = olc(model, "ÖNCE")

# ---------- 4) eğitim: modelin tamamı ----------
random.Random(42).shuffle(ciftler)
veri = Dataset.from_dict({"anchor": [c["soru"] for c in ciftler], "positive": [c["metin"] for c in ciftler]})
kayip = CachedMultipleNegativesRankingLoss(model, mini_batch_size=16)
args = SentenceTransformerTrainingArguments(
    output_dir="/kaggle/working/tmp", num_train_epochs=1, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=veri, loss=kayip).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

# ---------- 5) sonra ----------
sonra, sonra_sira = olc(model, "SONRA")
print("Soru bazında doğru kaynağın sırası (önce -> sonra), '-' = ilk 30'da yok:")
idler = [s["id"] for s in test if s["tur"] != "tuzak"]
for i, a, b in zip(idler, once_sira, sonra_sira):
    isaret = "↑" if (b or 99) < (a or 99) else ("↓" if (b or 99) > (a or 99) else " ")
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3} {isaret}")

# ---------- 6) kaydet + zip ----------
model.half()
model.save("/kaggle/working/bge-m3-ai-tam")
json.dump({"temel_model": TEMEL, "yer": "kaggle", "egitim": "tam model, 1 tur", "egitim_sorusu": len(ciftler),
           "elenen": elenen, "once": once, "sonra": sonra, "once_sira": once_sira, "sonra_sira": sonra_sira,
           "tarih": time.strftime("%Y-%m-%d %H:%M")},
          open("/kaggle/working/bge-m3-ai-tam/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)
with zipfile.ZipFile("/kaggle/working/bge-m3-ai-tam.zip", "w", zipfile.ZIP_STORED) as z:
    for kok, _, dosyalar in os.walk("/kaggle/working/bge-m3-ai-tam"):
        for d in dosyalar:
            tam = os.path.join(kok, d)
            z.write(tam, os.path.relpath(tam, "/kaggle/working"))
subprocess.run(["rm", "-rf", "/kaggle/working/bge-m3-ai-tam", "/kaggle/working/tmp", "/kaggle/working/paket"])
print(f"HAZIR: bge-m3-ai-tam.zip ({os.path.getsize('/kaggle/working/bge-m3-ai-tam.zip')/1e9:.2f} GB) -> Output sekmesinden indir")
