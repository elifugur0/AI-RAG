"""
Fine-tuning için eğitim verisi üretimi
======================================

Arama modelini (bge-m3) kendi kaynaklarımıza alıştırmak için binlerce
"soru -> doğru parça" örneğine ihtiyaç var. Bunları elle yazmak yerine GPT'ye
her parça için "bu paragrafın cevapladığı sorular" yazdırıyoruz:
  - 1 Türkçe soru (kullanıcılarımızın çoğu Türkçe soruyor)
  - 1 İngilizce soru (kaynaklar İngilizce, İngilizce soru da gelebiliyor)

Çalıştırma (proje klasöründe, venv açıkken):
    python src/finetune/veri_uret.py --deneme 50   # önce 50 parçayla dene, maliyeti gör
    python src/finetune/veri_uret.py               # tüm parçalar

Çıktı: data/finetune/egitim_ciftleri.jsonl (her satır: soru + parça metni)
Yarıda kesilirse tekrar çalıştır: biten parçaları atlar, kaldığı yerden devam eder.

ÖNEMLİ: Test setindeki 33 soruya çok benzeyen üretilmiş sorular, eğitimden
önce Colab notebook'unda otomatik olarak elenir (sınav soruları sızmasın).
"""
import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=True)

PARCA_DOSYASI = PROJECT_ROOT / "data" / "chunks" / "kaynak_chunks.json"
CIKTI = PROJECT_ROOT / "data" / "finetune" / "egitim_ciftleri.jsonl"

MODEL_NAME = "gpt-5.6"
GRUP = 5            # bir istekte kaç parça (maliyet ve hız için gruplanıyor)
ESZAMANLI = 6       # aynı anda kaç istek
EN_KISA = 300       # bundan kısa parçalar atlanır (başlık/artık metin)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=90, max_retries=3)

PROMPT = """Below are passages from machine learning / deep learning / LLM textbooks and papers.
For EACH passage write exactly 2 questions that a student might ask and that THIS passage answers:
  - "tr": one question in natural Turkish (how a Turkish student would really ask it; technical
    terms may stay in English, e.g. "LoRA", "attention", "fine-tuning")
  - "en": one question in natural English, on a DIFFERENT aspect of the passage if possible

Rules:
- The passage must contain the answer. Do not ask about things it only mentions in passing.
- Write like a real user: do NOT say "according to the passage/text/section", do not mention
  section numbers, figure/table numbers, page numbers or "the authors".
- Mention the model/method name when the question would be ambiguous without it
  (e.g. "BERT'te ...", "In LoRA, ...").
- Vary the style: definitions, how/why questions, comparisons, practical consequences.
- If a passage is only references, a table of numbers, broken formulas or has no explainable
  content, return an empty list for it.

Return ONLY JSON in this form:
{{"items": [{{"id": <passage id>, "questions": [{{"lang": "tr", "q": "..."}}, {{"lang": "en", "q": "..."}}]}}]}}

PASSAGES:
{parcalar}"""

_kilit = threading.Lock()
_token = {"girdi": 0, "cikti": 0}


def yap(grup):
    metin = "\n\n".join(
        f'[id={i}] ({c.get("source_name")} | {c.get("section")})\n{c["raw_text"]}' for i, c in grup)
    cevap = client.responses.create(model=MODEL_NAME, input=PROMPT.format(parcalar=metin))
    u = getattr(cevap, "usage", None)
    if u:
        with _kilit:
            _token["girdi"] += getattr(u, "input_tokens", 0) or 0
            _token["cikti"] += getattr(u, "output_tokens", 0) or 0
    yazi = (cevap.output_text or "").strip()
    if yazi.startswith("```"):
        yazi = yazi.strip("`").removeprefix("json").strip()
    veri = json.loads(yazi)
    sozluk = dict(grup)
    satirlar = []
    for item in veri.get("items", []):
        c = sozluk.get(item.get("id"))
        if c is None:
            continue
        for s in item.get("questions", []):
            q = (s.get("q") or "").strip()
            if len(q) < 8:
                continue
            satirlar.append({"parca_no": item["id"], "doc_id": c["doc_id"], "section_id": c["section_id"],
                             "dil": s.get("lang"), "soru": q, "metin": c["text"]})
    # GPT'nin boş döndürdüğü parçalar da "bitti" sayılsın diye işaret satırı
    for i, _ in grup:
        satirlar.append({"parca_no": i, "bitti": True})
    return satirlar


def main():
    global MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--deneme", type=int, default=0, help="sadece N parça (rastgele) ile dene")
    ap.add_argument("--model", default=MODEL_NAME, help="ör. gpt-5.6-luna (çok daha ucuz)")
    args = ap.parse_args()
    MODEL_NAME = args.model
    print(f"Model: {MODEL_NAME}")

    parcalar = json.loads(PARCA_DOSYASI.read_text(encoding="utf-8"))
    adaylar = [(i, c) for i, c in enumerate(parcalar, start=1) if len(c.get("raw_text", "")) >= EN_KISA]

    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    biten = set()
    if CIKTI.exists():
        for satir in CIKTI.read_text(encoding="utf-8").splitlines():
            if satir.strip():
                biten.add(json.loads(satir)["parca_no"])
    kalan = [x for x in adaylar if x[0] not in biten]
    if args.deneme:
        random.Random(42).shuffle(kalan)
        kalan = kalan[: args.deneme]

    gruplar = [kalan[i:i + GRUP] for i in range(0, len(kalan), GRUP)]
    print(f"Toplam uygun parça: {len(adaylar)} | biten: {len(biten)} | bu çalıştırmada: {len(kalan)} "
          f"({len(gruplar)} istek)")
    if not gruplar:
        print("Yapılacak parça kalmadı.")
        return

    t0, soru_sayisi, hata = time.time(), 0, 0
    with CIKTI.open("a", encoding="utf-8") as f, ThreadPoolExecutor(ESZAMANLI) as havuz:
        isler = {havuz.submit(yap, g): g for g in gruplar}
        for n, is_ in enumerate(as_completed(isler), start=1):
            try:
                satirlar = is_.result()
            except Exception as e:
                hata += 1
                print(f"  ! bir grup atlandı ({type(e).__name__}); tekrar çalıştırınca yeniden denenecek")
                continue
            with _kilit:
                for s in satirlar:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
                f.flush()
            soru_sayisi += sum(1 for s in satirlar if "soru" in s)
            if n % 20 == 0 or n == len(gruplar):
                print(f"  {n}/{len(gruplar)} istek | {soru_sayisi} soru | {time.time() - t0:.0f} sn")

    print(f"\nBitti: {soru_sayisi} soru üretildi, {hata} grup hatalı. Süre: {time.time() - t0:.0f} sn")
    print(f"Token kullanımı: girdi {_token['girdi']:,} | çıktı {_token['cikti']:,}")
    if args.deneme:
        oran = len(adaylar) / max(len(kalan), 1)
        print(f"Tüm {len(adaylar)} parça için tahmin: girdi ~{int(_token['girdi'] * oran):,} | "
              f"çıktı ~{int(_token['cikti'] * oran):,} token")
        print("Örnek sorular:")
        ornek = [json.loads(l) for l in CIKTI.read_text(encoding="utf-8").splitlines() if '"soru"' in l]
        for s in ornek[-6:]:
            print(f"  [{s['dil']}] {s['soru']}   <- {s['doc_id']}")
    print(f"Dosya: {CIKTI.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
