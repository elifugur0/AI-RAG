"""
bge-m3 FINE-TUNING – Mac'te (Apple çipinin GPU'su, "MPS")
==========================================================

Colab'da boş GPU bulunamadığı için aynı eğitimi Mac'te yapıyoruz.

Çalıştırma (proje klasöründe, venv açıkken):
    python backend/finetune/mac.py

Ne yapar?
  1) data/finetune/egitim_ciftleri.jsonl'daki ~6400 "soru -> doğru parça" örneğini okur
  2) Test setindeki sorulara çok benzeyen üretilmiş soruları eler (sınav soruları sızmasın)
  3) ÖNCE: hazır bge-m3 ile test sorularında sadece-arama ölçümü
  4) Eğitim (1 tur) – KISMİ FINE-TUNING: bge-m3'ün 24 katmanından sadece son
     --katman tanesi (varsayılan 4) eğitilir, gerisi dondurulur. Tüm modeli eğitmek
     Mac'in belleğine sığmadı (adım başı 3.5 dk + bellek hatası). Alt katmanlar dilin
     genel yapısını zaten biliyor; "soru hangi metinle eşleşir" kararını veren üst
     katmanları kendi kaynaklarımıza uyarlıyoruz.
  5) SONRA: aynı ölçüm, eğitilmiş modelle + soru soru karşılaştırma
  6) Model models/bge-m3-ai klasörüne kaydedilir

Süre: ÖNCE ölçümü kayıtlıysa ~45-60 dk. Kapağı kapatma, uyku moduna alma.
Bellek hatası olursa:  --batch 8
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # MPS'te olmayan işlem CPU'da yapılsın
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,  # noqa: E402
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import MultipleNegativesRankingLoss  # noqa: E402
from sentence_transformers.training_args import BatchSamplers  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PAIRS_FILE = ROOT / "data" / "finetune" / "egitim_ciftleri.jsonl"
CHUNKS_FILE = ROOT / "data" / "chunks" / "chunks.json"
TEST = ROOT / "tests" / "questions.json"
OUTPUT_FILE = ROOT / "models" / "bge-m3-ai"
RESULT_FILE = ROOT / "data" / "finetune" / "egitim_sonucu.json"
BEFORE_FILE = ROOT / "data" / "finetune" / "once_olcum.json"   # ÖNCE ölçümü bir kez yapılır

BASE_MODEL = "BAAI/bge-m3"
THRESHOLD = 0.85          # test sorusuna bu kadar benzeyen üretilmiş soru elenir


def device_name():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def measure(model, pieces, test, label):
    """Sadece dense arama (reranker yok): doğru kaynak ilk 30 içinde kaçıncı sırada?"""
    pv = model.encode([p["text"] for p in pieces], normalize_embeddings=True, batch_size=32,
                      show_progress_bar=True, convert_to_tensor=True)
    ranks = []
    for s in test:
        if s["type"] == "trap":
            continue
        question_text = s["question"]
        if s["type"] == "followup":   # takip sorusunu önceki soruyla birleştir (basit bağlam)
            previous = next(x for x in test if x["id"] == s["previous"])
            question_text = previous["question"] + " " + question_text
        q = model.encode(question_text, normalize_embeddings=True, convert_to_tensor=True)
        nearest = torch.topk(pv @ q, 30).indices.tolist()
        order = next((r for r, i in enumerate(nearest, start=1)
                     if any(pieces[i]["doc_id"] == b["doc"] and b["section"] in (pieces[i]["section"] or "")
                            for b in s["expected"])), None)
        ranks.append(order)
    n = len(ranks)
    summary = {"hit@8": round(sum(1 for r in ranks if r and r <= 8) / n, 3),
            "hit@30": round(sum(1 for r in ranks if r) / n, 3),
            "mrr@30": round(sum(1 / r for r in ranks if r) / n, 3)}
    print(f"\n[{label}] sadece-arama  Hit@8 %{100 * summary['hit@8']:.0f} | Hit@30 %{100 * summary['hit@30']:.0f} "
          f"| MRR {summary['mrr@30']:.3f}\n")
    return summary, ranks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16, help="bir adımda kaç soru (küçültmek belleği azaltır)")
    ap.add_argument("--katman", type=int, default=4, help="eğitilecek üst katman sayısı (24'ten)")
    ap.add_argument("--max-len", type=int, default=384, help="ölçümde metin uzunluğu (ÖNCE ile aynı kalmalı)")
    ap.add_argument("--egitim-len", type=int, default=256, help="eğitimde metin uzunluğu (bellek/hız için)")
    args = ap.parse_args()

    t_start = time.time()
    dev = device_name()
    print(f"Cihaz: {dev}" + ("  (Apple GPU)" if dev == "mps" else ""))
    if dev == "cpu":
        print("UYARI: GPU bulunamadı, eğitim çok uzun sürecek.")

    pieces = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    test = json.loads(TEST.read_text(encoding="utf-8"))["questions"]
    pairs = [json.loads(l) for l in PAIRS_FILE.read_text(encoding="utf-8").splitlines() if '"soru"' in l]
    print(f"{len(pieces)} parça | {len(pairs)} üretilmiş soru | {len(test)} test sorusu")

    # MPS'te hızlı attention yolu (SDPA) eğitimdeki dropout'u desteklemiyor ->
    # standart (eager) attention kullan. Sonuç aynı, sadece biraz daha yavaş.
    model = SentenceTransformer(BASE_MODEL, device=dev, model_kwargs={"attn_implementation": "eager"})
    model.max_seq_length = args.max_len

    # ---- sızıntı önlemi ----
    test_questions = [s["question"] for s in test]
    tv = model.encode(test_questions, normalize_embeddings=True, convert_to_tensor=True)
    cv = model.encode([c["soru"] for c in pairs], normalize_embeddings=True, batch_size=64,
                      show_progress_bar=True, convert_to_tensor=True)
    sim = (cv @ tv.T)
    largest, which = sim.max(dim=1)
    removed = [(c["soru"], test_questions[int(which[i])]) for i, c in enumerate(pairs) if float(largest[i]) >= THRESHOLD]
    pairs = [c for i, c in enumerate(pairs) if float(largest[i]) < THRESHOLD]
    print(f"Test sorularına çok benzeyen {len(removed)} soru elendi. Eğitimde kalan: {len(pairs)}")
    for a, b in removed[:5]:
        print(f"   elenen: {a}\n        ~ {b}")

    if BEFORE_FILE.exists():   # hazır bge-m3 değişmediği için ölçümü tekrar yapmaya gerek yok
        record = json.loads(BEFORE_FILE.read_text(encoding="utf-8"))
        before, rank_before = record["ozet"], record["siralar"]
        print(f"\n[ÖNCE] (kayıttan) sadece-arama  Hit@8 %{100 * before['hit@8']:.0f} | "
              f"Hit@30 %{100 * before['hit@30']:.0f} | MRR {before['mrr@30']:.3f}\n")
    else:
        before, rank_before = measure(model, pieces, test, "ÖNCE")
        BEFORE_FILE.write_text(json.dumps({"ozet": before, "siralar": rank_before}), encoding="utf-8")

    # ---- eğitim: sadece son --katman katman ----
    if dev == "mps":
        torch.mps.empty_cache()
    auto = model[0].auto_model
    for p in auto.parameters():
        p.requires_grad = False
    layer_list = auto.encoder.layer
    for layers_n in layer_list[-args.layers_n:]:
        for p in layers_n.parameters():
            p.requires_grad = True
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Eğitilen: son {args.layers_n}/{len(layer_list)} katman = {trained / 1e6:.0f}M parametre "
          f"(toplam {total / 1e6:.0f}M)")

    model.max_seq_length = args.train_len
    random.Random(42).shuffle(pairs)
    data = Dataset.from_dict({"anchor": [c["soru"] for c in pairs], "positive": [c["metin"] for c in pairs]})
    loss_value = MultipleNegativesRankingLoss(model)
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(ROOT / "data" / "finetune" / "egitim_tmp"),
        num_train_epochs=1, per_device_train_batch_size=args.batch,
        learning_rate=2e-5, warmup_steps=0.1,   # ilk %10 adımda öğrenme hızı yavaşça artar
        batch_sampler=BatchSamplers.NO_DUPLICATES,   # aynı parça bir adımda iki kez olmasın
        logging_steps=20, save_strategy="no", report_to="none", seed=42,
        dataloader_pin_memory=False)
    t0 = time.time()
    SentenceTransformerTrainer(model=model, args=targs, train_dataset=data, loss=loss_value).train()
    print(f"\nEğitim bitti: {(time.time() - t0) / 60:.1f} dk")
    if dev == "mps":
        torch.mps.empty_cache()
    model.max_seq_length = args.max_len   # ölçüm ÖNCE ile aynı ayarla yapılsın

    after, rank_after = measure(model, pieces, test, "SONRA")

    print("Soru bazında doğru kaynağın sırası (önce -> sonra), '-' = ilk 30'da yok:")
    id_list = [s["id"] for s in test if s["type"] != "trap"]
    for i, a, b in zip(id_list, rank_before, rank_after):
        mark = "↑" if (b or 99) < (a or 99) else ("↓" if (b or 99) > (a or 99) else " ")
        print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3} {mark}")

    # ---- kaydet ----
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    model.half()
    model.save(str(OUTPUT_FILE))
    info = {"temel_model": BASE_MODEL, "cihaz": dev, "egitim_sorusu": len(pairs), "elenen": len(removed),
             "batch": args.batch, "katman": args.layers_n, "egitim_len": args.train_len, "max_len": args.max_len, "once": before, "sonra": after,
             "toplam_dk": round((time.time() - t_start) / 60, 1), "tarih": time.strftime("%Y-%m-%d %H:%M")}
    RESULT_FILE.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModel kaydedildi: {OUTPUT_FILE.relative_to(ROOT)}")
    print(f"Özet: {RESULT_FILE.relative_to(ROOT)}  | toplam {info['toplam_dk']} dk")


if __name__ == "__main__":
    main()
