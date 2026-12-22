import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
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

# kaggle'da tam model eğitimi (colab GPU kotası dolunca kullanıldı)
assert torch.cuda.is_available(), "GPU yok! Sağdaki Settings > Accelerator: GPU T4 x2 seç."
print("GPU:", torch.cuda.get_device_name(0))


# dosyayı kaggle'ın input klasörlerinde ara
def findFile(docName):
    s = glob.glob(f"/kaggle/input/**/{docName}", recursive=True)
    if s:
        return s[0]
    return None


if not findFile("egitim_ciftleri.jsonl"):
    z = findFile("colab_paket.zip")
    assert z, "Veri bulunamadı! Sağdaki Input bölümüne colab_paket.zip'in olduğu dataset'i ekle."
    zipfile.ZipFile(z).extractall("/kaggle/working/paket")


def path_(docName):
    return findFile(docName) or f"/kaggle/working/paket/{docName}"


pieces = json.load(open(path_("chunks.json"), encoding="utf-8"))
test = json.load(open(path_("questions.json"), encoding="utf-8"))["questions"]
pairs = []
for line in open(path_("egitim_ciftleri.jsonl"), encoding="utf-8"):
    if '"soru"' in line:
        pairs.append(json.loads(line))
print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru | {len(test)} test sorusu")

baseModel = "BAAI/bge-m3"
maxLen = 384
model = SentenceTransformer(baseModel, device="cuda")
model.max_seq_length = maxLen

# test sorularına çok benzeyen eğitim sorularını çıkar
testQuestions = []
for s in test:
    testQuestions.append(s["question"])
pairQuestions = []
for c in pairs:
    pairQuestions.append(c["soru"])

tv = model.encode(testQuestions, normalize_embeddings=True, convert_to_tensor=True)
cv = model.encode(pairQuestions, normalize_embeddings=True, batch_size=128,
                  show_progress_bar=True, convert_to_tensor=True)
largest, _ = (cv @ tv.T).max(dim=1)
threshold = 0.85

removed = 0
kept = []
for c, v in zip(pairs, largest.tolist()):
    if v >= threshold:
        removed = removed + 1
    else:
        kept.append(c)
pairs = kept
print(f"Test sorularına çok benzeyen {removed} soru elendi. Eğitimde kalan: {len(pairs)}")


# doğru parça ilk 30'da kaçıncı sırada
def findRank(nearest, expected):
    r = 0
    for i in nearest:
        r = r + 1
        for b in expected:
            section = pieces[i]["section"] or ""
            if pieces[i]["doc_id"] == b["doc"] and b["section"] in section:
                return r
    return None


def measure(m, label):
    texts = []
    for p in pieces:
        texts.append(p["text"])
    pv = m.encode(texts, normalize_embeddings=True, batch_size=64,
                  show_progress_bar=True, convert_to_tensor=True)

    ranks = []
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
        nearest = torch.topk(pv @ q, 30).indices.tolist()
        ranks.append(findRank(nearest, s["expected"]))

    n = len(ranks)
    hit8 = 0
    hit30 = 0
    reciprocals = []
    for r in ranks:
        if r:
            hit30 = hit30 + 1
            reciprocals.append(1 / r)
            if r <= 8:
                hit8 = hit8 + 1
    summary = {"hit@8": round(hit8 / n, 3),
               "hit@30": round(hit30 / n, 3),
               "mrr@30": round(sum(reciprocals) / n, 3)}
    print(f"\n[{label}] sadece-arama  Hit@8 %{100*summary['hit@8']:.0f} | Hit@30 %{100*summary['hit@30']:.0f} | MRR {summary['mrr@30']:.3f}\n")
    return summary, ranks


before, rankBefore = measure(model, "ÖNCE")

random.Random(42).shuffle(pairs)
anchors = []
positives = []
for c in pairs:
    anchors.append(c["soru"])
    positives.append(c["metin"])
data = Dataset.from_dict({"anchor": anchors, "positive": positives})

lossValue = CachedMultipleNegativesRankingLoss(model, mini_batch_size=16)
args = SentenceTransformerTrainingArguments(
    output_dir="/kaggle/working/tmp", num_train_epochs=1, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=lossValue).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

after, rankAfter = measure(model, "SONRA")
print("Soru bazında doğru kaynağın sırası (önce -> sonra), '-' = ilk 30'da yok:")
idList = []
for s in test:
    if s["type"] != "trap":
        idList.append(s["id"])
for i, a, b in zip(idList, rankBefore, rankAfter):
    newRank = b or 99
    oldRank = a or 99
    if newRank < oldRank:
        mark = "↑"
    elif newRank > oldRank:
        mark = "↓"
    else:
        mark = " "
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3} {mark}")

# modeli kaydet ve zip'le, output sekmesinden indirilecek
model.half()
model.save("/kaggle/working/bge-m3-ai-tam")
info = {"temel_model": baseModel, "yer": "kaggle", "egitim": "tam model, 1 tur", "egitim_sorusu": len(pairs),
        "elenen": removed, "once": before, "sonra": after, "once_sira": rankBefore, "sonra_sira": rankAfter,
        "tarih": time.strftime("%Y-%m-%d %H:%M")}
json.dump(info, open("/kaggle/working/bge-m3-ai-tam/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)

with zipfile.ZipFile("/kaggle/working/bge-m3-ai-tam.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, paths in os.walk("/kaggle/working/bge-m3-ai-tam"):
        for d in paths:
            full = os.path.join(root, d)
            z.write(full, os.path.relpath(full, "/kaggle/working"))
subprocess.run(["rm", "-rf", "/kaggle/working/bge-m3-ai-tam", "/kaggle/working/tmp", "/kaggle/working/paket"])
print(f"HAZIR: bge-m3-ai-tam.zip ({os.path.getsize('/kaggle/working/bge-m3-ai-tam.zip')/1e9:.2f} GB) -> Output sekmesinden indir")
