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

# v2: her soruya bir de "zor negatif" (benzer ama yanlış parça) ekleyerek eğit, 2 tur
assert torch.cuda.is_available(), "GPU yok! Çalışma zamanı türünü T4 GPU yap."
print("GPU:", torch.cuda.get_device_name(0))

if not os.path.exists("paket/egitim_ciftleri.jsonl"):
    print("colab_paket.zip dosyasını seç (proje/data/finetune/colab_paket.zip):")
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

# test sorularına çok benzeyen eğitim sorularını çıkar
testQuestions = []
for s in test:
    testQuestions.append(s["question"])
pairQuestions = []
for c in pairs:
    pairQuestions.append(c["soru"])

tv = model.encode(testQuestions, normalize_embeddings=True, batch_size=64, convert_to_tensor=True)
cv = model.encode(pairQuestions, normalize_embeddings=True, batch_size=128,
                  show_progress_bar=True, convert_to_tensor=True)
similarity = (cv @ tv.T).max(dim=1).values.tolist()
threshold = 0.85

keep = []
for i in range(len(similarity)):
    if similarity[i] < threshold:
        keep.append(i)
removed = len(pairs) - len(keep)

keptPairs = []
for i in keep:
    keptPairs.append(pairs[i])
pairs = keptPairs
cv = cv[keep]
print(f"Test sorularına çok benzeyen {removed} soru elendi. Kalan: {len(pairs)}")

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
    return summary, outcome, pv


before, ranksBefore, pv = measure(model, "ÖNCE")

# zor negatif: sorunun 10. ile 40. sırada bulduğu, farklı bölümden bir parça
rng = random.Random(42)
negatives = []
skipped = 0
for start_ in range(0, len(pairs), 256):
    sc = cv[start_:start_+256] @ pv.T
    best = torch.topk(sc, 40, dim=1).indices.tolist()
    for c, candidate in zip(pairs[start_:start_+256], best):
        suitable = []
        for i in candidate[10:]:
            if pieces[i]["section_id"] != c["section_id"]:
                suitable.append(i)
        if suitable:
            negatives.append(pieces[rng.choice(suitable)]["text"])
        else:
            negatives.append(None)
            skipped = skipped + 1

triplets = []
for c, n in zip(pairs, negatives):
    if n:
        triplets.append((c["soru"], c["metin"], n))
print(f"Zor negatifli eğitim örneği: {len(triplets)} (negatif bulunamayan: {skipped})")
del cv, tv, pv
torch.cuda.empty_cache()

for p in model[0].auto_model.embeddings.word_embeddings.parameters():
    p.requires_grad = False
rng.shuffle(triplets)

anchors = []
positives = []
negativeTexts = []
for u in triplets:
    anchors.append(u[0])
    positives.append(u[1])
    negativeTexts.append(u[2])
data = Dataset.from_dict({"anchor": anchors, "positive": positives, "negative": negativeTexts})

lossValue = CachedMultipleNegativesRankingLoss(model, mini_batch_size=8)
args = SentenceTransformerTrainingArguments(
    output_dir="cikti", num_train_epochs=2, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=lossValue).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

after, ranksAfter, _ = measure(model, "SONRA")
print("\nSoru bazında sıra (önce -> sonra), '-' = ilk 30'da yok:")
idList = []
for s in test:
    if s["type"] != "trap":
        idList.append(s["id"])
for i, a, b in zip(idList, ranksBefore, ranksAfter):
    # yukarı çıktıysa ↑, düştüyse ↓ (bulunamadıysa 99 sayılıyor)
    newRank = b or 99
    oldRank = a or 99
    if newRank < oldRank:
        mark = "↑"
    elif newRank > oldRank:
        mark = "↓"
    else:
        mark = " "
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3} {mark}")

model.half()
model.save("bge-m3-ai-v2")
info = {"temel_model": baseModel, "yer": "colab T4",
        "egitim": "v2: zor negatif (10.-40. sıra, farklı bölüm), 24/24 katman (kelime tablosu donuk), 2 tur",
        "egitim_sorusu": len(triplets), "elenen": removed, "once": before, "sonra": after,
        "once_sira": ranksBefore, "sonra_sira": ranksAfter, "tarih": time.strftime("%Y-%m-%d %H:%M")}
json.dump(info, open("bge-m3-ai-v2/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)

with zipfile.ZipFile("bge-m3-ai-v2.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, paths in os.walk("bge-m3-ai-v2"):
        for d in paths:
            z.write(os.path.join(root, d))
print(f"bge-m3-ai-v2.zip hazır ({os.path.getsize('bge-m3-ai-v2.zip')/1e9:.2f} GB), indiriliyor...")
files.download("bge-m3-ai-v2.zip")
