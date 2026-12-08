# =====================================================================
# bge-m3 FINE-TUNING v2 (Google Colab, T4 GPU) - zor negatiflerle
# Colab: Çalışma zamanı > Çalışma zamanı türünü değiştir > T4 GPU
#
# v1'den (colab.py) farkları:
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
    uploaded = files.upload()
    zipfile.ZipFile(next(iter(uploaded))).extractall("paket")
pieces = json.load(open("paket/chunks.json", encoding="utf-8"))
test = json.load(open("paket/questions.json", encoding="utf-8"))["questions"]
pairs = [json.loads(l) for l in open("paket/egitim_ciftleri.jsonl", encoding="utf-8") if '"soru"' in l]
print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru | {len(test)} test sorusu")

BASE_MODEL = "BAAI/bge-m3"
model = SentenceTransformer(BASE_MODEL, device="cuda")
model.max_seq_length = 384

# ---------- 2) sızıntı önlemi (v1 ile aynı) ----------
test_questions = [s["question"] for s in test]
tv = model.encode(test_questions, normalize_embeddings=True, batch_size=64, convert_to_tensor=True)
cv = model.encode([c["soru"] for c in pairs], normalize_embeddings=True, batch_size=128,
                  show_progress_bar=True, convert_to_tensor=True)
similarity = (cv @ tv.T).max(dim=1).values.tolist()
THRESHOLD = 0.85
keep = [i for i, b in enumerate(similarity) if b < THRESHOLD]
removed = len(pairs) - len(keep)
pairs = [pairs[i] for i in keep]
cv = cv[keep]
print(f"Test sorularına çok benzeyen {removed} soru elendi. Kalan: {len(pairs)}")

# ---------- 3) ölçüm (v1 ile aynı: sadece dense arama) ----------
contents = [p["text"] for p in pieces]

def measure(m, label):
    pv = m.encode(contents, normalize_embeddings=True, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    outcome = []
    for s in test:
        if s["type"] == "trap":
            continue
        question_text = s["question"]
        if s["type"] == "followup":
            previous = next(x for x in test if x["id"] == s["previous"])
            question_text = previous["question"] + " " + question_text
        q = m.encode(question_text, normalize_embeddings=True, convert_to_tensor=True)
        order_idx = torch.topk(pv @ q, 30).indices.tolist()
        outcome.append(next((r for r, i in enumerate(order_idx, start=1)
                           if any(pieces[i]["doc_id"] == b["doc"] and b["section"] in (pieces[i]["section"] or "")
                                  for b in s["expected"])), None))
    n = len(outcome)
    summary = {"hit@8": sum(1 for r in outcome if r and r <= 8) / n, "hit@30": sum(1 for r in outcome if r) / n,
            "mrr@30": sum(1 / r for r in outcome if r) / n}
    print(f"[{label}] dense Hit@8 %{100*summary['hit@8']:.0f} | Hit@30 %{100*summary['hit@30']:.0f} | MRR {summary['mrr@30']:.3f}")
    return summary, outcome, pv

before, ranks_before, pv = measure(model, "ÖNCE")

# ---------- 4) zor negatif madenciliği ----------
# Her soru için hazır modelin 10.-40. sıraya koyduğu parçalardan, sorunun kendi
# bölümünden (section_id) OLMAYAN birini seç. İlk 10'u almıyoruz: orada başka bir
# kaynakta aynı konuyu doğru anlatan parça olabilir (yanlış negatif riski).
rng = random.Random(42)
negatives, skipped = [], 0
for start_ in range(0, len(pairs), 256):
    sc = cv[start_:start_+256] @ pv.T
    best = torch.topk(sc, 40, dim=1).indices.tolist()
    for c, candidate in zip(pairs[start_:start_+256], best):
        suitable = [i for i in candidate[10:] if pieces[i]["section_id"] != c["section_id"]]
        if suitable:
            negatives.append(pieces[rng.choice(suitable)]["text"])
        else:
            negatives.append(None); skipped += 1
triplets = [(c["soru"], c["metin"], n) for c, n in zip(pairs, negatives) if n]
print(f"Zor negatifli eğitim örneği: {len(triplets)} (negatif bulunamayan: {skipped})")
del cv, tv, pv
torch.cuda.empty_cache()

# ---------- 5) eğitim ----------
for p in model[0].auto_model.embeddings.word_embeddings.parameters():
    p.requires_grad = False   # T4 belleği için (v1 ile aynı); 24 katmanın hepsi eğitiliyor
rng.shuffle(triplets)
data = Dataset.from_dict({"anchor": [u[0] for u in triplets], "positive": [u[1] for u in triplets],
                          "negative": [u[2] for u in triplets]})
loss_value = CachedMultipleNegativesRankingLoss(model, mini_batch_size=8)
args = SentenceTransformerTrainingArguments(
    output_dir="cikti", num_train_epochs=2, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=loss_value).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

# ---------- 6) sonra ----------
after, ranks_after, _ = measure(model, "SONRA")
print("\nSoru bazında sıra (önce -> sonra), '-' = ilk 30'da yok:")
id_list = [s["id"] for s in test if s["type"] != "trap"]
for i, a, b in zip(id_list, ranks_before, ranks_after):
    mark = "↑" if (b or 99) < (a or 99) else ("↓" if (b or 99) > (a or 99) else " ")
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3} {mark}")

# ---------- 7) kaydet + indir ----------
model.half()
model.save("bge-m3-ai-v2")
json.dump({"temel_model": BASE_MODEL, "yer": "colab T4",
           "egitim": "v2: zor negatif (10.-40. sıra, farklı bölüm), 24/24 katman (kelime tablosu donuk), 2 tur",
           "egitim_sorusu": len(triplets), "elenen": removed, "once": before, "sonra": after,
           "once_sira": ranks_before, "sonra_sira": ranks_after, "tarih": time.strftime("%Y-%m-%d %H:%M")},
          open("bge-m3-ai-v2/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)
with zipfile.ZipFile("bge-m3-ai-v2.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, paths in os.walk("bge-m3-ai-v2"):
        for d in paths:
            z.write(os.path.join(root, d))
print(f"bge-m3-ai-v2.zip hazır ({os.path.getsize('bge-m3-ai-v2.zip')/1e9:.2f} GB), indiriliyor...")
files.download("bge-m3-ai-v2.zip")
