# =====================================================================
# bge-m3 TAM FINE-TUNING (Kaggle, GPU)
# Kaggle notebook'unda tek hücre olarak çalışır.
#   - Ayarlar: Accelerator = GPU T4 x2 (ya da P100), Internet = On
#   - Input: colab_paket.zip'in yüklendiği dataset (egitim_ciftleri.jsonl,
#     chunks.json, questions.json)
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
def find_file(doc_name):
    s = glob.glob(f"/kaggle/input/**/{doc_name}", recursive=True)
    return s[0] if s else None

if not find_file("egitim_ciftleri.jsonl"):
    z = find_file("colab_paket.zip")
    assert z, "Veri bulunamadı! Sağdaki Input bölümüne colab_paket.zip'in olduğu dataset'i ekle."
    zipfile.ZipFile(z).extractall("/kaggle/working/paket")

def path_(doc_name):
    return find_file(doc_name) or f"/kaggle/working/paket/{doc_name}"

pieces = json.load(open(path_("chunks.json"), encoding="utf-8"))
test = json.load(open(path_("questions.json"), encoding="utf-8"))["questions"]
pairs = [json.loads(l) for l in open(path_("egitim_ciftleri.jsonl"), encoding="utf-8") if '"soru"' in l]
print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru | {len(test)} test sorusu")

BASE_MODEL = "BAAI/bge-m3"
MAX_LEN = 384      # Mac'teki ÖNCE ölçümüyle aynı (karşılaştırma adil olsun)
model = SentenceTransformer(BASE_MODEL, device="cuda")
model.max_seq_length = MAX_LEN

# ---------- 2) sızıntı önlemi ----------
test_questions = [s["question"] for s in test]
tv = model.encode(test_questions, normalize_embeddings=True, convert_to_tensor=True)
cv = model.encode([c["soru"] for c in pairs], normalize_embeddings=True, batch_size=128,
                  show_progress_bar=True, convert_to_tensor=True)
largest, _ = (cv @ tv.T).max(dim=1)
THRESHOLD = 0.85
removed = sum(1 for v in largest.tolist() if v >= THRESHOLD)
pairs = [c for c, v in zip(pairs, largest.tolist()) if v < THRESHOLD]
print(f"Test sorularına çok benzeyen {removed} soru elendi. Eğitimde kalan: {len(pairs)}")

# ---------- 3) ölçüm (sadece dense arama) ----------
def measure(m, label):
    pv = m.encode([p["text"] for p in pieces], normalize_embeddings=True, batch_size=64,
                  show_progress_bar=True, convert_to_tensor=True)
    ranks = []
    for s in test:
        if s["type"] == "trap":
            continue
        question_text = s["question"]
        if s["type"] == "followup":
            previous = next(x for x in test if x["id"] == s["previous"])
            question_text = previous["question"] + " " + question_text
        q = m.encode(question_text, normalize_embeddings=True, convert_to_tensor=True)
        nearest = torch.topk(pv @ q, 30).indices.tolist()
        ranks.append(next((r for r, i in enumerate(nearest, start=1)
                             if any(pieces[i]["doc_id"] == b["doc"] and b["section"] in (pieces[i]["section"] or "")
                                    for b in s["expected"])), None))
    n = len(ranks)
    summary = {"hit@8": round(sum(1 for r in ranks if r and r <= 8) / n, 3),
            "hit@30": round(sum(1 for r in ranks if r) / n, 3),
            "mrr@30": round(sum(1 / r for r in ranks if r) / n, 3)}
    print(f"\n[{label}] sadece-arama  Hit@8 %{100*summary['hit@8']:.0f} | Hit@30 %{100*summary['hit@30']:.0f} | MRR {summary['mrr@30']:.3f}\n")
    return summary, ranks

before, rank_before = measure(model, "ÖNCE")

# ---------- 4) eğitim: modelin tamamı ----------
random.Random(42).shuffle(pairs)
data = Dataset.from_dict({"anchor": [c["soru"] for c in pairs], "positive": [c["metin"] for c in pairs]})
loss_value = CachedMultipleNegativesRankingLoss(model, mini_batch_size=16)
args = SentenceTransformerTrainingArguments(
    output_dir="/kaggle/working/tmp", num_train_epochs=1, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=loss_value).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

# ---------- 5) sonra ----------
after, rank_after = measure(model, "SONRA")
print("Soru bazında doğru kaynağın sırası (önce -> sonra), '-' = ilk 30'da yok:")
id_list = [s["id"] for s in test if s["type"] != "trap"]
for i, a, b in zip(id_list, rank_before, rank_after):
    mark = "↑" if (b or 99) < (a or 99) else ("↓" if (b or 99) > (a or 99) else " ")
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3} {mark}")

# ---------- 6) kaydet + zip ----------
model.half()
model.save("/kaggle/working/bge-m3-ai-tam")
json.dump({"temel_model": BASE_MODEL, "yer": "kaggle", "egitim": "tam model, 1 tur", "egitim_sorusu": len(pairs),
           "elenen": removed, "once": before, "sonra": after, "once_sira": rank_before, "sonra_sira": rank_after,
           "tarih": time.strftime("%Y-%m-%d %H:%M")},
          open("/kaggle/working/bge-m3-ai-tam/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)
with zipfile.ZipFile("/kaggle/working/bge-m3-ai-tam.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, paths in os.walk("/kaggle/working/bge-m3-ai-tam"):
        for d in paths:
            full = os.path.join(root, d)
            z.write(full, os.path.relpath(full, "/kaggle/working"))
subprocess.run(["rm", "-rf", "/kaggle/working/bge-m3-ai-tam", "/kaggle/working/tmp", "/kaggle/working/paket"])
print(f"HAZIR: bge-m3-ai-tam.zip ({os.path.getsize('/kaggle/working/bge-m3-ai-tam.zip')/1e9:.2f} GB) -> Output sekmesinden indir")
