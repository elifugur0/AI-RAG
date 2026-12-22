import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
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

# ilk fine-tune denemesi (v1): colab T4 GPU'da bge-m3'ü kendi soru-parça çiftlerimizle eğit
assert torch.cuda.is_available(), "GPU yok! Çalışma zamanı türünü T4 GPU yap."
print("GPU:", torch.cuda.get_device_name(0))

# veri paketini yükle (chunks + test soruları + üretilmiş sorular)
if not os.path.exists("paket/egitim_ciftleri.jsonl"):
    print("colab_paket.zip dosyasını seç:")
    uploaded = files.upload()
    zipfile.ZipFile(next(iter(uploaded))).extractall("paket")

pieces = json.load(open("paket/chunks.json", encoding="utf-8"))
test = json.load(open("paket/questions.json", encoding="utf-8"))["questions"]
pairs = []
for line in open("paket/egitim_ciftleri.jsonl", encoding="utf-8"):
    if '"soru"' in line:
        pairs.append(json.loads(line))
print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru | {len(test)} test sorusu")

baseModel = "BAAI/bge-m3"
model = SentenceTransformer(baseModel, device="cuda")
model.max_seq_length = 384

# test sorularına çok benzeyen eğitim sorularını çıkar (sızıntı olmasın)
testQuestions = []
for s in test:
    testQuestions.append(s["question"])
pairQuestions = []
for c in pairs:
    pairQuestions.append(c["soru"])

tv = model.encode(testQuestions, normalize_embeddings=True, batch_size=64)
cv = model.encode(pairQuestions, normalize_embeddings=True, batch_size=128, show_progress_bar=True)
similarity = (cv @ tv.T).max(axis=1)
threshold = 0.85

removed = []
kept = []
for i in range(len(pairs)):
    c = pairs[i]
    if similarity[i] >= threshold:
        closest = int((cv[i:i + 1] @ tv.T).argmax())
        removed.append((c["soru"], testQuestions[closest]))
    else:
        kept.append(c)
pairs = kept
print(f"Test sorularına çok benzeyen {len(removed)} soru elendi. Kalan: {len(pairs)}")
for a, b in removed[:5]:
    print("   elenen:", a, " ~ ", b)

contents = []
for p in pieces:
    contents.append(p["text"])


# doğru parça ilk 30'da kaçıncı sırada
def findRank(orderIdx, expected):
    r = 0
    for i in orderIdx:
        r = r + 1
        for b in expected:
            section = pieces[i]["section"] or ""
            if pieces[i]["doc_id"] == b["doc"] and b["section"] in section:
                return r
    return None


# sadece arama ile ölç: Hit@8, Hit@30, MRR
def measure(m, label):
    pv = m.encode(contents, normalize_embeddings=True, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    outcome = []
    for s in test:
        if s["type"] == "trap":
            continue
        questionText = s["question"]
        if s["type"] == "followup":
            previous = None
            for x in test:
                if x["id"] == s["previous"]:
                    previous = x
                    break
            questionText = previous["question"] + " " + questionText
        q = m.encode(questionText, normalize_embeddings=True, convert_to_tensor=True)
        orderIdx = torch.topk(pv @ q, 30).indices.tolist()
        outcome.append(findRank(orderIdx, s["expected"]))

    n = len(outcome)
    hit8 = 0
    hit30 = 0
    reciprocals = []
    for r in outcome:
        if r:
            hit30 = hit30 + 1
            reciprocals.append(1 / r)
            if r <= 8:
                hit8 = hit8 + 1
    summary = {"hit@8": hit8 / n, "hit@30": hit30 / n, "mrr@30": sum(reciprocals) / n}
    print(f"[{label}] dense Hit@8 %{100*summary['hit@8']:.0f} | Hit@30 %{100*summary['hit@30']:.0f} | MRR {summary['mrr@30']:.3f}")
    return summary, outcome


before, ranksBefore = measure(model, "ÖNCE")

# kelime tablosu donuk, geri kalan 24 katman eğitiliyor
for p in model[0].auto_model.embeddings.word_embeddings.parameters():
    p.requires_grad = False
trained = 0
for p in model.parameters():
    if p.requires_grad:
        trained = trained + p.numel()
print(f"Eğitilen: {trained/1e6:.0f}M parametre (24/24 katman, kelime tablosu hariç)")
del cv, tv
torch.cuda.empty_cache()

random.Random(42).shuffle(pairs)
anchors = []
positives = []
for c in pairs:
    anchors.append(c["soru"])
    positives.append(c["metin"])
data = Dataset.from_dict({"anchor": anchors, "positive": positives})

lossValue = CachedMultipleNegativesRankingLoss(model, mini_batch_size=8)
args = SentenceTransformerTrainingArguments(
    output_dir="cikti", num_train_epochs=1, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=lossValue).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

after, ranksAfter = measure(model, "SONRA")
print("\nSoru bazında sıra (önce -> sonra):")
idList = []
for s in test:
    if s["type"] != "trap":
        idList.append(s["id"])
for i, a, b in zip(idList, ranksBefore, ranksAfter):
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3}")

# modeli kaydet, zipleyip indir
model.half()
model.save("bge-m3-ai")
info = {"temel_model": baseModel, "yer": "colab T4", "egitim": "24/24 katman (kelime tablosu donuk), 1 tur",
        "egitim_sorusu": len(pairs), "elenen": len(removed), "once_sira": ranksBefore, "sonra_sira": ranksAfter,
        "once": before, "sonra": after, "tarih": time.strftime("%Y-%m-%d %H:%M")}
json.dump(info, open("bge-m3-ai/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)

with zipfile.ZipFile("bge-m3-ai.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, paths in os.walk("bge-m3-ai"):
        for d in paths:
            z.write(os.path.join(root, d))
print(f"bge-m3-ai.zip hazır ({os.path.getsize('bge-m3-ai.zip')/1e9:.2f} GB), indiriliyor...")
files.download("bge-m3-ai.zip")
