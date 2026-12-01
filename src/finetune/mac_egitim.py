"""
bge-m3 FINE-TUNING – Mac'te (Apple çipinin GPU'su, "MPS")
==========================================================

Colab'da boş GPU bulunamadığı için aynı eğitimi Mac'te yapıyoruz.

Çalıştırma (proje klasöründe, venv açıkken):
    python src/finetune/mac_egitim.py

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CIFTLER = PROJECT_ROOT / "data" / "finetune" / "egitim_ciftleri.jsonl"
PARCALAR = PROJECT_ROOT / "data" / "chunks" / "kaynak_chunks.json"
TEST = PROJECT_ROOT / "tests" / "ai_test_seti.json"
CIKTI = PROJECT_ROOT / "models" / "bge-m3-ai"
SONUC = PROJECT_ROOT / "data" / "finetune" / "egitim_sonucu.json"
ONCE_DOSYA = PROJECT_ROOT / "data" / "finetune" / "once_olcum.json"   # ÖNCE ölçümü bir kez yapılır

TEMEL = "BAAI/bge-m3"
ESIK = 0.85          # test sorusuna bu kadar benzeyen üretilmiş soru elenir


def cihaz():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def olc(model, parcalar, test, etiket):
    """Sadece dense arama (reranker yok): doğru kaynak ilk 30 içinde kaçıncı sırada?"""
    pv = model.encode([p["text"] for p in parcalar], normalize_embeddings=True, batch_size=32,
                      show_progress_bar=True, convert_to_tensor=True)
    siralar = []
    for s in test:
        if s["tur"] == "tuzak":
            continue
        soru = s["soru"]
        if s["tur"] == "takip":   # takip sorusunu önceki soruyla birleştir (basit bağlam)
            onceki = next(x for x in test if x["id"] == s["onceki"])
            soru = onceki["soru"] + " " + soru
        q = model.encode(soru, normalize_embeddings=True, convert_to_tensor=True)
        enyakin = torch.topk(pv @ q, 30).indices.tolist()
        sira = next((r for r, i in enumerate(enyakin, start=1)
                     if any(parcalar[i]["doc_id"] == b["doc"] and b["bolum"] in (parcalar[i]["section"] or "")
                            for b in s["beklenen"])), None)
        siralar.append(sira)
    n = len(siralar)
    ozet = {"hit@8": round(sum(1 for r in siralar if r and r <= 8) / n, 3),
            "hit@30": round(sum(1 for r in siralar if r) / n, 3),
            "mrr@30": round(sum(1 / r for r in siralar if r) / n, 3)}
    print(f"\n[{etiket}] sadece-arama  Hit@8 %{100 * ozet['hit@8']:.0f} | Hit@30 %{100 * ozet['hit@30']:.0f} "
          f"| MRR {ozet['mrr@30']:.3f}\n")
    return ozet, siralar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=16, help="bir adımda kaç soru (küçültmek belleği azaltır)")
    ap.add_argument("--katman", type=int, default=4, help="eğitilecek üst katman sayısı (24'ten)")
    ap.add_argument("--max-len", type=int, default=384, help="ölçümde metin uzunluğu (ÖNCE ile aynı kalmalı)")
    ap.add_argument("--egitim-len", type=int, default=256, help="eğitimde metin uzunluğu (bellek/hız için)")
    args = ap.parse_args()

    t_bas = time.time()
    dev = cihaz()
    print(f"Cihaz: {dev}" + ("  (Apple GPU)" if dev == "mps" else ""))
    if dev == "cpu":
        print("UYARI: GPU bulunamadı, eğitim çok uzun sürecek.")

    parcalar = json.loads(PARCALAR.read_text(encoding="utf-8"))
    test = json.loads(TEST.read_text(encoding="utf-8"))["sorular"]
    ciftler = [json.loads(l) for l in CIFTLER.read_text(encoding="utf-8").splitlines() if '"soru"' in l]
    print(f"{len(parcalar)} parça | {len(ciftler)} üretilmiş soru | {len(test)} test sorusu")

    # MPS'te hızlı attention yolu (SDPA) eğitimdeki dropout'u desteklemiyor ->
    # standart (eager) attention kullan. Sonuç aynı, sadece biraz daha yavaş.
    model = SentenceTransformer(TEMEL, device=dev, model_kwargs={"attn_implementation": "eager"})
    model.max_seq_length = args.max_len

    # ---- sızıntı önlemi ----
    test_sorular = [s["soru"] for s in test]
    tv = model.encode(test_sorular, normalize_embeddings=True, convert_to_tensor=True)
    cv = model.encode([c["soru"] for c in ciftler], normalize_embeddings=True, batch_size=64,
                      show_progress_bar=True, convert_to_tensor=True)
    benz = (cv @ tv.T)
    enbuyuk, hangi = benz.max(dim=1)
    elenen = [(c["soru"], test_sorular[int(hangi[i])]) for i, c in enumerate(ciftler) if float(enbuyuk[i]) >= ESIK]
    ciftler = [c for i, c in enumerate(ciftler) if float(enbuyuk[i]) < ESIK]
    print(f"Test sorularına çok benzeyen {len(elenen)} soru elendi. Eğitimde kalan: {len(ciftler)}")
    for a, b in elenen[:5]:
        print(f"   elenen: {a}\n        ~ {b}")

    if ONCE_DOSYA.exists():   # hazır bge-m3 değişmediği için ölçümü tekrar yapmaya gerek yok
        kayit = json.loads(ONCE_DOSYA.read_text(encoding="utf-8"))
        once, once_sira = kayit["ozet"], kayit["siralar"]
        print(f"\n[ÖNCE] (kayıttan) sadece-arama  Hit@8 %{100 * once['hit@8']:.0f} | "
              f"Hit@30 %{100 * once['hit@30']:.0f} | MRR {once['mrr@30']:.3f}\n")
    else:
        once, once_sira = olc(model, parcalar, test, "ÖNCE")
        ONCE_DOSYA.write_text(json.dumps({"ozet": once, "siralar": once_sira}), encoding="utf-8")

    # ---- eğitim: sadece son --katman katman ----
    if dev == "mps":
        torch.mps.empty_cache()
    auto = model[0].auto_model
    for p in auto.parameters():
        p.requires_grad = False
    katmanlar = auto.encoder.layer
    for katman in katmanlar[-args.katman:]:
        for p in katman.parameters():
            p.requires_grad = True
    egitilen = sum(p.numel() for p in model.parameters() if p.requires_grad)
    toplam = sum(p.numel() for p in model.parameters())
    print(f"Eğitilen: son {args.katman}/{len(katmanlar)} katman = {egitilen / 1e6:.0f}M parametre "
          f"(toplam {toplam / 1e6:.0f}M)")

    model.max_seq_length = args.egitim_len
    random.Random(42).shuffle(ciftler)
    veri = Dataset.from_dict({"anchor": [c["soru"] for c in ciftler], "positive": [c["metin"] for c in ciftler]})
    kayip = MultipleNegativesRankingLoss(model)
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(PROJECT_ROOT / "data" / "finetune" / "egitim_tmp"),
        num_train_epochs=1, per_device_train_batch_size=args.batch,
        learning_rate=2e-5, warmup_steps=0.1,   # ilk %10 adımda öğrenme hızı yavaşça artar
        batch_sampler=BatchSamplers.NO_DUPLICATES,   # aynı parça bir adımda iki kez olmasın
        logging_steps=20, save_strategy="no", report_to="none", seed=42,
        dataloader_pin_memory=False)
    t0 = time.time()
    SentenceTransformerTrainer(model=model, args=targs, train_dataset=veri, loss=kayip).train()
    print(f"\nEğitim bitti: {(time.time() - t0) / 60:.1f} dk")
    if dev == "mps":
        torch.mps.empty_cache()
    model.max_seq_length = args.max_len   # ölçüm ÖNCE ile aynı ayarla yapılsın

    sonra, sonra_sira = olc(model, parcalar, test, "SONRA")

    print("Soru bazında doğru kaynağın sırası (önce -> sonra), '-' = ilk 30'da yok:")
    idler = [s["id"] for s in test if s["tur"] != "tuzak"]
    for i, a, b in zip(idler, once_sira, sonra_sira):
        isaret = "↑" if (b or 99) < (a or 99) else ("↓" if (b or 99) > (a or 99) else " ")
        print(f"  {i:>2}: {a or '-':>3} -> {b or '-':>3} {isaret}")

    # ---- kaydet ----
    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    model.half()
    model.save(str(CIKTI))
    bilgi = {"temel_model": TEMEL, "cihaz": dev, "egitim_sorusu": len(ciftler), "elenen": len(elenen),
             "batch": args.batch, "katman": args.katman, "egitim_len": args.egitim_len, "max_len": args.max_len, "once": once, "sonra": sonra,
             "toplam_dk": round((time.time() - t_bas) / 60, 1), "tarih": time.strftime("%Y-%m-%d %H:%M")}
    SONUC.write_text(json.dumps(bilgi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModel kaydedildi: {CIKTI.relative_to(PROJECT_ROOT)}")
    print(f"Özet: {SONUC.relative_to(PROJECT_ROOT)}  | toplam {bilgi['toplam_dk']} dk")


if __name__ == "__main__":
    main()
