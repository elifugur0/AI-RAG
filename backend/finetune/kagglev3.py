import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "datasets", "accelerate"], check=True)

import json, random, re, zipfile, time, gc
import torch
import glob
from sentence_transformers import SentenceTransformer, CrossEncoder, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.losses import CachedMultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers
from datasets import Dataset

# v3'ün kaggle'daki 2 turluk hali. 204 kaynakla eğitim, her soruya 2 zor negatif
#   1) 10.-40. sırada bulunan farklı bölümden bir parça
#   2) aynı makalenin abstract / introduction gibi genel bir bölümü (reranker ile kontrol ediliyor)
assert torch.cuda.is_available(), "GPU yok! Çalışma zamanı türünü T4 GPU yap."
print("GPU:", torch.cuda.get_device_name(0))

epochs = 2
margin = 0.15
threshold = 0.85
outputName = "bge-m3-ai-v3-2tur"

# kaggle'da veri input klasöründe: dosyaları paket/ altına bağla ya da zip'i aç
found = glob.glob("/kaggle/input/**/egitim_ciftleri_v3.jsonl", recursive=True)
if found:
    os.makedirs("paket", exist_ok=True)
    src = os.path.dirname(found[0])
    for name in ("chunks.json", "questions.json", "questions_100.json", "egitim_ciftleri_v3.jsonl"):
        if not os.path.exists(f"paket/{name}"):
            os.symlink(os.path.join(src, name), f"paket/{name}")
else:
    zips = glob.glob("/kaggle/input/**/colab_paket_v3.zip", recursive=True)
    assert zips, "Paket bulunamadı: colab_paket_v3.zip'i Dataset olarak ekle (Add Input)."
    zipfile.ZipFile(zips[0]).extractall("paket")

pieces = json.load(open("paket/chunks.json", encoding="utf-8"))
testOld = json.load(open("paket/questions.json", encoding="utf-8"))["questions"]
testBig = json.load(open("paket/questions_100.json", encoding="utf-8"))["questions"]
pairs = []
for line in open("paket/egitim_ciftleri_v3.jsonl", encoding="utf-8"):
    if '"soru"' in line:
        pairs.append(json.loads(line))
print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru | test: {len(testOld)} + {len(testBig)}")

# parca_no 1'den başlıyor, liste 0'dan
for c in pairs:
    c["idx"] = c["parca_no"] - 1
    assert pieces[c["idx"]]["section_id"] == c["section_id"], "chunks.json ile eğitim verisi uyuşmuyor"

baseModel = "BAAI/bge-m3"
model = SentenceTransformer(baseModel, device="cuda")
model.max_seq_length = 384

# test sorularına çok benzeyen eğitim sorularını çıkar
testQuestions = []
for s in testOld + testBig:
    testQuestions.append(s["question"])
pairQuestions = []
for c in pairs:
    pairQuestions.append(c["soru"])

tv = model.encode(testQuestions, normalize_embeddings=True, batch_size=64, convert_to_tensor=True)
cv = model.encode(pairQuestions, normalize_embeddings=True, batch_size=128,
                  show_progress_bar=True, convert_to_tensor=True)
similarity = (cv @ tv.T).max(dim=1).values.tolist()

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


# eval.py'deki matches ile aynı kural
def matches(p, e):
    path = p.get("section") or ""
    if p.get("doc_id") != e["doc"]:
        return False
    if e["section"] in path:
        return True
    m = re.match(r"^(\d+(?:\.\d+)*)\b", e["section"].strip())
    if not m:
        return False
    number = m.group(1)
    for y in path.split(" > "):
        x = y.strip()
        if x == number or x.startswith(number + " ") or x.startswith(number + "."):
            return True
    return False


def findRank(order, expected):
    r = 0
    for i in order:
        r = r + 1
        for e in expected:
            if matches(pieces[i], e):
                return r
    return None


def ranks(m, pv, test):
    out = []
    for s in test:
        if s["type"] == "trap":
            continue
        text = s["question"]
        if s["type"] == "followup":
            for x in test:
                if x["id"] == s["previous"]:
                    text = x["question"] + " " + text
                    break
        q = m.encode(text, normalize_embeddings=True, convert_to_tensor=True)
        order = torch.topk(pv @ q, 30).indices.tolist()
        out.append((s["id"], findRank(order, s["expected"])))
    return out


def summary(rs):
    n = len(rs)
    hit8 = 0
    hit3 = 0
    reciprocals = []
    for _, r in rs:
        if r:
            reciprocals.append(1 / r)
            if r <= 8:
                hit8 = hit8 + 1
            if r <= 3:
                hit3 = hit3 + 1
    return {"n": n, "hit@8": round(hit8 / n, 3),
            "hit@3": round(hit3 / n, 3),
            "mrr@30": round(sum(reciprocals) / n, 3)}


def measure(m, label):
    pv = m.encode(contents, normalize_embeddings=True, batch_size=64, show_progress_bar=True, convert_to_tensor=True)

    devQuestions = []
    finalQuestions = []
    for s in testBig:
        if s["split"] == "dev":
            devQuestions.append(s)
        if s["split"] == "final":
            finalQuestions.append(s)

    result = {"dev": ranks(m, pv, devQuestions),
              "final": ranks(m, pv, finalQuestions),
              "eski33": ranks(m, pv, testOld)}
    for k, rs in result.items():
        s = summary(rs)
        print(f"[{label}] {k:<6} dense Hit@8 %{100*s['hit@8']:.0f} | Hit@3 %{100*s['hit@3']:.0f} | MRR {s['mrr@30']:.3f} ({s['n']} soru)")
    return result, pv


before, pv = measure(model, "ÖNCE")

rng = random.Random(42)
generic = ("abstract", "introduction", "conclusion", "related work", "discussion", "summary")


# makalenin abstract, introduction gibi genel bölümü mü
def isGeneric(p):
    top = (p.get("section") or "").split(" > ")[0].strip().lower()
    top = re.sub(r"^(?:\d+(?:\.\d+)*|[ivx]+)[.)]?\s+", "", top)
    return p["doc_id"].startswith("makale_") and top.startswith(generic)


# 1. negatif: 10.-40. sıradaki farklı bölümden rastgele bir parça
neg1 = []
neg2Candidate = []
for start in range(0, len(pairs), 256):
    sc = cv[start:start + 256] @ pv.T
    best = torch.topk(sc, 40, dim=1).indices.tolist()
    for c, cand in zip(pairs[start:start + 256], best):
        ok = []
        for i in cand[10:]:
            if pieces[i]["section_id"] != c["section_id"]:
                ok.append(i)
        if ok:
            neg1.append(rng.choice(ok))
        else:
            neg1.append(None)

        pos = pieces[c["idx"]]
        if isGeneric(pos):
            neg2Candidate.append(None)
            continue
        neg2Candidate.append(c["doc_id"])
del cv, tv
torch.cuda.empty_cache()

# 2. negatif: aynı makalenin genel bölümlerinden soruya en yakın olanı
genericByDoc = {}
for i in range(len(pieces)):
    p = pieces[i]
    if isGeneric(p):
        if p["doc_id"] not in genericByDoc:
            genericByDoc[p["doc_id"]] = []
        genericByDoc[p["doc_id"]].append(i)

questionTexts = []
for c in pairs:
    questionTexts.append(c["soru"])
qv = model.encode(questionTexts, normalize_embeddings=True, batch_size=128, convert_to_tensor=True)
neg2 = []
for k in range(len(pairs)):
    doc = neg2Candidate[k]
    if doc:
        idx = genericByDoc.get(doc)
    else:
        idx = None
    if not idx:
        neg2.append(None)
        continue
    scores = pv[idx] @ qv[k]
    neg2.append(idx[int(torch.argmax(scores))])
del qv, pv
gc.collect()
torch.cuda.empty_cache()

# genel bölüm soruyu zaten cevaplıyorsa negatif olarak kullanma (reranker kontrolü)
check = []
for k in range(len(neg2)):
    if neg2[k] is not None:
        check.append(k)
print(f"Genel bölüm adayı olan soru: {len(check)}; reranker ile kontrol ediliyor...")
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512, device="cuda",
                        model_kwargs={"torch_dtype": torch.float16})

positivePairs = []
negativePairs = []
for k in check:
    positivePairs.append((pairs[k]["soru"], pieces[pairs[k]["idx"]]["text"]))
    negativePairs.append((pairs[k]["soru"], pieces[neg2[k]]["text"]))
pPos = reranker.predict(positivePairs, batch_size=32, show_progress_bar=True)
pNeg = reranker.predict(negativePairs, batch_size=32, show_progress_bar=True)

rejected = 0
for k, a, b in zip(check, pPos, pNeg):
    # negatifin puanı doğru parçadan en az 0.15 düşük olmalı
    if not (float(b) + margin < float(a)):
        neg2[k] = None
        rejected = rejected + 1
print(f"Genel bölüm negatifi: {len(check) - rejected} kabul, {rejected} reddedildi (soruyu cevaplıyor olabilir)")
del reranker
gc.collect()
torch.cuda.empty_cache()

rows = []
for c, n1, n2 in zip(pairs, neg1, neg2):
    if n1 is None:
        continue
    if n2 is None:
        n2 = n1
    rows.append((c["soru"], pieces[c["idx"]]["text"], pieces[n1]["text"], pieces[n2]["text"]))

genericUsed = 0
for n in neg2:
    if n is not None:
        genericUsed = genericUsed + 1
print(f"Eğitim örneği: {len(rows)} | genel bölüm negatifi olan: {genericUsed}")

for p in model[0].auto_model.embeddings.word_embeddings.parameters():
    p.requires_grad = False
rng.shuffle(rows)

anchors = []
positives = []
negatives1 = []
negatives2 = []
for u in rows:
    anchors.append(u[0])
    positives.append(u[1])
    negatives1.append(u[2])
    negatives2.append(u[3])
data = Dataset.from_dict({"anchor": anchors, "positive": positives,
                          "negative_1": negatives1, "negative_2": negatives2})

lossValue = CachedMultipleNegativesRankingLoss(model, mini_batch_size=8)
args = SentenceTransformerTrainingArguments(
    output_dir="cikti", num_train_epochs=epochs, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    logging_steps=20, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=lossValue).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

after, _ = measure(model, "SONRA")
print("\nDev soruları (önce -> sonra), '-' = ilk 30'da yok. Final soruları bilerek yazdırılmıyor.")
for (i, a), (_, b) in zip(before["dev"], after["dev"]):
    newRank = b or 99
    oldRank = a or 99
    if newRank < oldRank:
        mark = "↑"
    elif newRank > oldRank:
        mark = "↓"
    else:
        mark = " "
    print(f"  {i:>3}: {a or '-':>3} -> {b or '-':>3} {mark}")

model.half()
model.save(outputName)

beforeSummary = {}
for k, v in before.items():
    beforeSummary[k] = summary(v)
afterSummary = {}
for k, v in after.items():
    afterSummary[k] = summary(v)

info = {"temel_model": baseModel, "yer": "kaggle T4",
        "egitim": f"v3: 204 kaynak, 2 zor negatif (10.-40. sıra + aynı makalenin genel bölümü, reranker kontrollü, MARGIN {margin}), 24/24 katman (kelime tablosu donuk), {epochs} tur",
        "egitim_sorusu": len(rows), "genel_bolum_negatifi": genericUsed, "elenen": removed,
        "once": beforeSummary, "sonra": afterSummary,
        "dev_once": before["dev"], "dev_sonra": after["dev"], "tarih": time.strftime("%Y-%m-%d %H:%M")}
json.dump(info, open(f"{outputName}/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)

with zipfile.ZipFile(f"{outputName}.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, paths in os.walk(outputName):
        for d in paths:
            z.write(os.path.join(root, d))
print(f"{outputName}.zip hazır ({os.path.getsize(outputName + '.zip')/1e9:.2f} GB)")
print("Bitti. Sağdaki Output sekmesinden (/kaggle/working) bge-m3-ai-v3-2tur.zip dosyasını indir.")
