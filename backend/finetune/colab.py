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
    uploaded = files.upload()
    zipfile.ZipFile(next(iter(uploaded))).extractall("paket")
pieces = json.load(open("paket/chunks.json", encoding="utf-8"))
test = json.load(open("paket/questions.json", encoding="utf-8"))["questions"]
pairs = [json.loads(l) for l in open("paket/egitim_ciftleri.jsonl", encoding="utf-8") if '"soru"' in l]
print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru | {len(test)} test sorusu")

BASE_MODEL = "BAAI/bge-m3"
model = SentenceTransformer(BASE_MODEL, device="cuda")
model.max_seq_length = 384   # Mac'teki ölçümle aynı; bellek için de daha uygun

# ---------- 2) sızıntı önlemi ----------
test_questions = [s["question"] for s in test]
tv = model.encode(test_questions, normalize_embeddings=True, batch_size=64)
cv = model.encode([c["soru"] for c in pairs], normalize_embeddings=True, batch_size=128, show_progress_bar=True)
similarity = (cv @ tv.T).max(axis=1)
THRESHOLD = 0.85
removed = [(c["soru"], test_questions[int((cv[i:i+1] @ tv.T).argmax())]) for i, c in enumerate(pairs) if similarity[i] >= THRESHOLD]
pairs = [c for i, c in enumerate(pairs) if similarity[i] < THRESHOLD]
print(f"Test sorularına çok benzeyen {len(removed)} soru elendi. Kalan: {len(pairs)}")
for a, b in removed[:5]:
    print("   elenen:", a, " ~ ", b)

# ---------- 3) ölçüm fonksiyonu (sadece dense arama, reranker yok) ----------
contents = [p["text"] for p in pieces]

def measure(m, label):
    pv = m.encode(contents, normalize_embeddings=True, batch_size=64, show_progress_bar=True, convert_to_tensor=True)
    outcome = []
    for s in test:
        if s["type"] == "trap":
            continue
        question_text = s["question"]
        if s["type"] == "followup":   # takip sorusunu önceki soruyla birleştir (basit bağlam)
            previous = next(x for x in test if x["id"] == s["previous"])
            question_text = previous["question"] + " " + question_text
        q = m.encode(question_text, normalize_embeddings=True, convert_to_tensor=True)
        order_idx = torch.topk(pv @ q, 30).indices.tolist()
        order = next((r for r, i in enumerate(order_idx, start=1)
                     if any(pieces[i]["doc_id"] == b["doc"] and b["section"] in (pieces[i]["section"] or "")
                            for b in s["expected"])), None)
        outcome.append(order)
    n = len(outcome)
    summary = {"hit@8": sum(1 for r in outcome if r and r <= 8) / n, "hit@30": sum(1 for r in outcome if r) / n,
            "mrr@30": sum(1 / r for r in outcome if r) / n}
    print(f"[{label}] dense Hit@8 %{100*summary['hit@8']:.0f} | Hit@30 %{100*summary['hit@30']:.0f} | MRR {summary['mrr@30']:.3f}")
    return summary, outcome

before, ranks_before = measure(model, "ÖNCE")

# ---------- 4) eğitim ----------
# Bellek: 250 bin kelimelik gömme tablosu modelin yarısı (256M parametre). Onu dondurunca
# gradyan + optimizer belleği ~3 GB azalır; 24 transformer katmanının hepsi yine eğitilir.
for p in model[0].auto_model.embeddings.word_embeddings.parameters():
    p.requires_grad = False
trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Eğitilen: {trained/1e6:.0f}M parametre (24/24 katman, kelime tablosu hariç)")
del cv, tv
torch.cuda.empty_cache()
random.Random(42).shuffle(pairs)
data = Dataset.from_dict({"anchor": [c["soru"] for c in pairs], "positive": [c["metin"] for c in pairs]})
loss_value = CachedMultipleNegativesRankingLoss(model, mini_batch_size=8)
args = SentenceTransformerTrainingArguments(
    output_dir="cikti", num_train_epochs=1, per_device_train_batch_size=64,
    learning_rate=1e-5, warmup_steps=0.1, fp16=True,
    batch_sampler=BatchSamplers.NO_DUPLICATES,   # aynı parça bir batch'te iki kez olmasın
    logging_steps=10, save_strategy="no", report_to="none", seed=42)
t0 = time.time()
SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=loss_value).train()
print(f"Eğitim bitti: {(time.time()-t0)/60:.1f} dk")

# ---------- 5) sonra ----------
after, ranks_after = measure(model, "SONRA")
print("\nSoru bazında sıra (önce -> sonra):")
id_list = [s["id"] for s in test if s["type"] != "trap"]
for i, a, b in zip(id_list, ranks_before, ranks_after):
    print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3}")

# ---------- 6) kaydet + indir ----------
model.half()
model.save("bge-m3-ai")
json.dump({"temel_model": BASE_MODEL, "yer": "colab T4", "egitim": "24/24 katman (kelime tablosu donuk), 1 tur",
           "egitim_sorusu": len(pairs), "elenen": len(removed), "once_sira": ranks_before, "sonra_sira": ranks_after,
           "once": before, "sonra": after, "tarih": time.strftime("%Y-%m-%d %H:%M")},
          open("bge-m3-ai/egitim_bilgisi.json", "w"), ensure_ascii=False, indent=2)
with zipfile.ZipFile("bge-m3-ai.zip", "w", zipfile.ZIP_STORED) as z:
    for root, _, paths in os.walk("bge-m3-ai"):
        for d in paths:
            z.write(os.path.join(root, d))
print(f"bge-m3-ai.zip hazır ({os.path.getsize('bge-m3-ai.zip')/1e9:.2f} GB), indiriliyor...")
files.download("bge-m3-ai.zip")
