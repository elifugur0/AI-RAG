import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

# colab'a geçmeden önce mac'te denenen eğitim (sadece son birkaç katman eğitiliyor)
rootDir = Path(__file__).resolve().parents[2]
pairsFile = rootDir / "data" / "finetune" / "egitim_ciftleri.jsonl"
chunksFile = rootDir / "data" / "chunks" / "chunks.json"
testPath = rootDir / "tests" / "questions.json"
outputFile = rootDir / "models" / "bge-m3-ai"
resultFile = rootDir / "data" / "finetune" / "egitim_sonucu.json"
beforeFile = rootDir / "data" / "finetune" / "once_olcum.json"

baseModel = "BAAI/bge-m3"
threshold = 0.85


def deviceName():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# doğru parça ilk 30'da kaçıncı sırada
def findRank(pieces, nearest, expected):
    r = 0
    for i in nearest:
        r = r + 1
        for b in expected:
            section = pieces[i]["section"] or ""
            if pieces[i]["doc_id"] == b["doc"] and b["section"] in section:
                return r
    return None


def measure(model, pieces, test, label):
    texts = []
    for p in pieces:
        texts.append(p["text"])
    pv = model.encode(texts, normalize_embeddings=True, batch_size=32,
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
        q = model.encode(questionText, normalize_embeddings=True, convert_to_tensor=True)
        nearest = torch.topk(pv @ q, 30).indices.tolist()
        ranks.append(findRank(pieces, nearest, s["expected"]))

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
    print(f"\n[{label}] sadece-arama  Hit@8 %{100 * summary['hit@8']:.0f} | Hit@30 %{100 * summary['hit@30']:.0f} "
          f"| MRR {summary['mrr@30']:.3f}\n")
    return summary, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16, help="bir adımda kaç soru (küçültmek belleği azaltır)")
    ap.add_argument("--katman", dest="layersN", type=int, default=4, help="eğitilecek üst katman sayısı (24'ten)")
    ap.add_argument("--max-len", dest="maxLen", type=int, default=384, help="ölçümde metin uzunluğu (ÖNCE ile aynı kalmalı)")
    ap.add_argument("--egitim-len", dest="trainLen", type=int, default=256, help="eğitimde metin uzunluğu (bellek/hız için)")
    args = ap.parse_args()

    tStart = time.time()
    dev = deviceName()
    if dev == "mps":
        print(f"Cihaz: {dev}  (Apple GPU)")
    else:
        print(f"Cihaz: {dev}")
    if dev == "cpu":
        print("UYARI: GPU bulunamadı, eğitim çok uzun sürecek.")

    pieces = json.loads(chunksFile.read_text(encoding="utf-8"))
    test = json.loads(testPath.read_text(encoding="utf-8"))["questions"]
    pairs = []
    for line in pairsFile.read_text(encoding="utf-8").splitlines():
        if '"soru"' in line:
            pairs.append(json.loads(line))
    print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru | {len(test)} test sorusu")

    model = SentenceTransformer(baseModel, device=dev, model_kwargs={"attn_implementation": "eager"})
    model.max_seq_length = args.maxLen

    # test sorularına çok benzeyen eğitim sorularını çıkar
    testQuestions = []
    for s in test:
        testQuestions.append(s["question"])
    pairQuestions = []
    for c in pairs:
        pairQuestions.append(c["soru"])

    tv = model.encode(testQuestions, normalize_embeddings=True, convert_to_tensor=True)
    cv = model.encode(pairQuestions, normalize_embeddings=True, batch_size=64,
                      show_progress_bar=True, convert_to_tensor=True)
    sim = (cv @ tv.T)
    largest, which = sim.max(dim=1)

    removed = []
    kept = []
    for i in range(len(pairs)):
        c = pairs[i]
        if float(largest[i]) >= threshold:
            removed.append((c["soru"], testQuestions[int(which[i])]))
        else:
            kept.append(c)
    pairs = kept
    print(f"Test sorularına çok benzeyen {len(removed)} soru elendi. Eğitimde kalan: {len(pairs)}")
    for a, b in removed[:5]:
        print(f"   elenen: {a}\n        ~ {b}")

    # önce ölçümü uzun sürdüğü için bir kere yapılıp dosyaya kaydediliyor
    if beforeFile.exists():
        record = json.loads(beforeFile.read_text(encoding="utf-8"))
        before = record["ozet"]
        rankBefore = record["siralar"]
        print(f"\n[ÖNCE] (kayıttan) sadece-arama  Hit@8 %{100 * before['hit@8']:.0f} | "
              f"Hit@30 %{100 * before['hit@30']:.0f} | MRR {before['mrr@30']:.3f}\n")
    else:
        before, rankBefore = measure(model, pieces, test, "ÖNCE")
        beforeFile.write_text(json.dumps({"ozet": before, "siralar": rankBefore}), encoding="utf-8")

    if dev == "mps":
        torch.mps.empty_cache()

    # sadece son birkaç katmanı eğit, gerisi donuk (mac belleği yetmiyor)
    auto = model[0].auto_model
    for p in auto.parameters():
        p.requires_grad = False
    layerList = auto.encoder.layer
    for layersN in layerList[-args.layersN:]:
        for p in layersN.parameters():
            p.requires_grad = True

    trained = 0
    total = 0
    for p in model.parameters():
        total = total + p.numel()
        if p.requires_grad:
            trained = trained + p.numel()
    print(f"Eğitilen: son {args.layersN}/{len(layerList)} katman = {trained / 1e6:.0f}M parametre "
          f"(toplam {total / 1e6:.0f}M)")

    model.max_seq_length = args.trainLen
    random.Random(42).shuffle(pairs)
    anchors = []
    positives = []
    for c in pairs:
        anchors.append(c["soru"])
        positives.append(c["metin"])
    data = Dataset.from_dict({"anchor": anchors, "positive": positives})

    lossValue = MultipleNegativesRankingLoss(model)
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(rootDir / "data" / "finetune" / "egitim_tmp"),
        num_train_epochs=1, per_device_train_batch_size=args.batch,
        learning_rate=2e-5, warmup_steps=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=20, save_strategy="no", report_to="none", seed=42,
        dataloader_pin_memory=False)
    t0 = time.time()
    SentenceTransformerTrainer(model=model, args=targs, train_dataset=data, loss=lossValue).train()
    print(f"\nEğitim bitti: {(time.time() - t0) / 60:.1f} dk")
    if dev == "mps":
        torch.mps.empty_cache()
    model.max_seq_length = args.maxLen

    after, rankAfter = measure(model, pieces, test, "SONRA")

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

    outputFile.parent.mkdir(parents=True, exist_ok=True)
    model.half()
    model.save(str(outputFile))
    info = {"temel_model": baseModel, "cihaz": dev, "egitim_sorusu": len(pairs), "elenen": len(removed),
            "batch": args.batch, "katman": args.layersN, "egitim_len": args.trainLen, "max_len": args.maxLen,
            "once": before, "sonra": after,
            "toplam_dk": round((time.time() - tStart) / 60, 1), "tarih": time.strftime("%Y-%m-%d %H:%M")}
    resultFile.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModel kaydedildi: {outputFile.relative_to(rootDir)}")
    print(f"Özet: {resultFile.relative_to(rootDir)}  | toplam {info['toplam_dk']} dk")


if __name__ == "__main__":
    main()
