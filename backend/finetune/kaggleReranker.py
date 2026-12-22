import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "sentence-transformers", "transformers", "accelerate"], check=True)

import json, random, re, zipfile, time, gc, math
import torch
import torch.nn.functional as F
import glob
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

# reranker fine-tune denemesinin kaggle hali (colab kotası dolunca)
# her soru için 1 doğru parça + 3 zor negatif, 4'ünün içinde doğruyu seçmeyi öğreniyor
assert torch.cuda.is_available(), "GPU yok! Çalışma zamanı türünü T4 GPU yap."
print("GPU:", torch.cuda.get_device_name(0))

nTr, nEn = 7000, 3000
nEval = 300
group = 4
batch = 4
lr = 1e-5
maxLen = 384
epochs = 1
threshold = 0.85
base = "BAAI/bge-reranker-v2-m3"
outputName = "bge-reranker-ai-v1"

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
for c in pairs:
    c["idx"] = c["parca_no"] - 1
    assert pieces[c["idx"]]["section_id"] == c["section_id"], "chunks.json ile eğitim verisi uyuşmuyor"
print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru")

# test sorularına çok benzeyen eğitim sorularını çıkar
emb = SentenceTransformer("BAAI/bge-m3", device="cuda", model_kwargs={"torch_dtype": torch.float16})
emb.max_seq_length = 384

testQuestions = []
for s in testOld + testBig:
    testQuestions.append(s["question"])
pairQuestions = []
for c in pairs:
    pairQuestions.append(c["soru"])

tv = emb.encode(testQuestions, normalize_embeddings=True, batch_size=64, convert_to_tensor=True)
cv = emb.encode(pairQuestions, normalize_embeddings=True, batch_size=128, show_progress_bar=True, convert_to_tensor=True)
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

# türkçe ve ingilizce sorulardan ölçüm ve eğitim için ayır
rng = random.Random(42)
order = list(range(len(pairs)))
rng.shuffle(order)
tr = []
en = []
for i in order:
    if pairs[i].get("dil") == "tr":
        tr.append(i)
    if pairs[i].get("dil") == "en":
        en.append(i)
evalIds = tr[:nEval] + en[:nEval]
trainIds = tr[nEval:nEval + nTr] + en[nEval:nEval + nEn]
print(f"Eğitim: {len(trainIds)} soru | ölçüm: {len(evalIds)} soru")

contents = []
for p in pieces:
    contents.append(p["text"])
pv = emb.encode(contents, normalize_embeddings=True, batch_size=64, show_progress_bar=True, convert_to_tensor=True)


def head(p):
    return (p.get("section") or "").split(" > ")[0].strip().lower()


# aynı bölüm ya da aynı makalenin aynı ana başlığı ise negatif olarak kullanma
def related(pos, neg):
    if neg["section_id"] == pos["section_id"]:
        return True
    return neg["doc_id"] == pos["doc_id"] and head(neg) == head(pos)


# her soru için hazır bge-m3'ün bulduğu ilk 30 parçadan ilgisiz olanlar
def candidates(ids, k=30):
    out = {}
    for s in range(0, len(ids), 256):
        chunk = ids[s:s + 256]
        top = torch.topk(cv[chunk] @ pv.T, k, dim=1).indices.tolist()
        for i, cand in zip(chunk, top):
            pos = pieces[pairs[i]["idx"]]
            out[i] = []
            for j in cand:
                if not related(pos, pieces[j]):
                    out[i].append(j)
    return out


candEval = candidates(evalIds)
candTrain = candidates(trainIds)

rows = []
for i in trainIds:
    pool = candTrain[i][:15]
    if len(pool) >= group - 1:
        negs = []
        for j in rng.sample(pool, group - 1):
            negs.append(contents[j])
        rows.append((pairs[i]["soru"], contents[pairs[i]["idx"]], negs))

evals = []
for i in evalIds:
    negs = []
    for j in candEval[i][:15]:
        negs.append(contents[j])
    evals.append((pairs[i]["dil"], pairs[i]["soru"], contents[pairs[i]["idx"]], negs))
print(f"Eğitim örneği: {len(rows)}")
del emb, pv, cv, tv
gc.collect()
torch.cuda.empty_cache()

tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForSequenceClassification.from_pretrained(base).cuda()


# soru ile her metnin reranker puanı
def scores(question, texts, bs=32):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for s in range(0, len(texts), bs):
            part = texts[s:s + bs]
            enc = tok([question] * len(part), part, truncation="only_second", max_length=maxLen,
                      padding=True, return_tensors="pt").to("cuda")
            out += model(**enc).logits.view(-1).float().tolist()
    return out


# doğru parça 16 aday arasında kaçıncı sırada
def measure(label):
    res = {}
    for lang in ("tr", "en"):
        ranks = []
        for l, q, pos, negs in evals:
            if l != lang:
                continue
            s = scores(q, [pos] + negs)
            higher = 0
            for x in s[1:]:
                if x > s[0]:
                    higher = higher + 1
            ranks.append(1 + higher)

        n = len(ranks)
        top1 = 0
        top3 = 0
        reciprocals = []
        for r in ranks:
            if r == 1:
                top1 = top1 + 1
            if r <= 3:
                top3 = top3 + 1
            reciprocals.append(1 / r)
        res[lang] = {"n": n, "top1": round(top1 / n, 3),
                     "hit@3": round(top3 / n, 3), "mrr": round(sum(reciprocals) / n, 3)}
        print(f"[{label}] {lang}: 1. sıra %{100*res[lang]['top1']:.0f} | ilk 3 %{100*res[lang]['hit@3']:.0f} | MRR {res[lang]['mrr']:.3f} ({n} soru, 16 aday)")
    return res


before = measure("ÖNCE")

for p in model.roberta.embeddings.word_embeddings.parameters():
    p.requires_grad = False
model.gradient_checkpointing_enable()
params = []
for p in model.parameters():
    if p.requires_grad:
        params.append(p)
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
steps = math.ceil(len(rows) / batch) * epochs
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
scaler = torch.amp.GradScaler("cuda")

# eğitim döngüsü: her grupta ilk metin doğru, softmax ile doğruyu seçmeyi öğren
losses = []
t0 = time.time()
step = 0
for epoch in range(epochs):
    rng.shuffle(rows)
    for s in range(0, len(rows), batch):
        model.train()
        part = rows[s:s + batch]
        qs = []
        ts = []
        for q, pos, negs in part:
            for _ in range(group):
                qs.append(q)
            for t in [pos] + negs:
                ts.append(t)
        enc = tok(qs, ts, truncation="only_second", max_length=maxLen, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**enc).logits.view(-1, group)
        loss = F.cross_entropy(logits.float(), torch.zeros(len(part), dtype=torch.long, device="cuda"))
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()
        losses.append(loss.item())
        step = step + 1
        if step % 100 == 0:
            done = step / steps
            eta = (time.time() - t0) / done * (1 - done) / 60
            print(f"adım {step}/{steps} | loss {sum(losses[-100:])/100:.4f} | kalan ~{eta:.0f} dk")
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")
model.gradient_checkpointing_disable()

after = measure("SONRA")

model.half()
model.save_pretrained(outputName)
tok.save_pretrained(outputName)

# her 100 adımın ortalama loss'u
lossPer100 = []
for i in range(0, len(losses), 100):
    part = losses[i:i+100]
    lossPer100.append(round(sum(part)/len(part), 4))

info = {"temel_model": base, "yer": "kaggle T4",
        "egitim": f"reranker v1: {nTr} tr + {nEn} en üretilmiş soru, 1 doğru + {group-1} zor negatif (hazır bge-m3 ilk 15), grup içi softmax, lr {lr}, {epochs} tur, kelime tablosu donuk",
        "egitim_sorusu": len(rows), "elenen": removed, "once": before, "sonra": after,
        "loss_her_100_adim": lossPer100,
        "tarih": time.strftime("%Y-%m-%d %H:%M")}
json.dump(info, open(f"{outputName}/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)

with zipfile.ZipFile(f"{outputName}.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, paths in os.walk(outputName):
        for d in paths:
            z.write(os.path.join(root, d))
print(f"{outputName}.zip hazır ({os.path.getsize(outputName + '.zip')/1e9:.2f} GB)")
print("Bitti. Sağdaki Output sekmesinden (/kaggle/working) bge-reranker-ai-v1.zip dosyasını indir.")
