"""
Fine-tuning için eğitim verisi üretimi
======================================

Arama modelini (bge-m3) kendi kaynaklarımıza alıştırmak için binlerce
"soru -> doğru parça" örneğine ihtiyaç var. Bunları elle yazmak yerine GPT'ye
her parça için "bu paragrafın cevapladığı sorular" yazdırıyoruz:
  - 1 Türkçe soru (kullanıcılarımızın çoğu Türkçe soruyor)
  - 1 İngilizce soru (kaynaklar İngilizce, İngilizce soru da gelebiliyor)

Çalıştırma (proje klasöründe, venv açıkken):
    python backend/finetune/dataset.py --deneme 50   # önce 50 parçayla dene, maliyeti gör
    python backend/finetune/dataset.py               # tüm parçalar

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

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env", override=True)

CHUNKS_FILE = ROOT / "data" / "chunks" / "chunks.json"
OUTPUT_FILE = ROOT / "data" / "finetune" / "egitim_ciftleri.jsonl"

MODEL_NAME = "gpt-5.6"
BATCH_SIZE = 5            # bir istekte kaç parça (maliyet ve hız için gruplanıyor)
CONCURRENCY = 6       # aynı anda kaç istek
MIN_CHARS = 300       # bundan kısa parçalar atlanır (başlık/artık metin)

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

_lock = threading.Lock()
_token = {"girdi": 0, "cikti": 0}


def build(group):
    content = "\n\n".join(
        f'[id={i}] ({c.get("source_name")} | {c.get("section")})\n{c["raw_text"]}' for i, c in group)
    answer_text = client.responses.create(model=MODEL_NAME, input=PROMPT.format(pieces=content))
    u = getattr(answer_text, "usage", None)
    if u:
        with _lock:
            _token["girdi"] += getattr(u, "input_tokens", 0) or 0
            _token["cikti"] += getattr(u, "output_tokens", 0) or 0
    text_ = (answer_text.output_text or "").strip()
    if text_.startswith("```"):
        text_ = text_.strip("`").removeprefix("json").strip()
    data = json.loads(text_)
    vocab = dict(group)
    lines = []
    for item in data.get("items", []):
        c = vocab.get(item.get("id"))
        if c is None:
            continue
        for s in item.get("questions", []):
            q = (s.get("q") or "").strip()
            if len(q) < 8:
                continue
            lines.append({"parca_no": item["id"], "doc_id": c["doc_id"], "section_id": c["section_id"],
                             "dil": s.get("lang"), "soru": q, "metin": c["text"]})
    # GPT'nin boş döndürdüğü parçalar da "bitti" sayılsın diye işaret satırı
    for i, _ in group:
        lines.append({"parca_no": i, "bitti": True})
    return lines


def main():
    global MODEL_NAME
    ap = argparse.ArgumentParser()
    ap.add_argument("--deneme", type=int, default=0, help="sadece N parça (rastgele) ile dene")
    ap.add_argument("--model", default=MODEL_NAME, help="ör. gpt-5.6-luna (çok daha ucuz)")
    args = ap.parse_args()
    MODEL_NAME = args.model
    print(f"Model: {MODEL_NAME}")

    pieces = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    candidates = [(i, c) for i, c in enumerate(pieces, start=1) if len(c.get("raw_text", "")) >= MIN_CHARS]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    done_count = set()
    if OUTPUT_FILE.exists():
        for line in OUTPUT_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_count.add(json.loads(line)["parca_no"])
    rest = [x for x in candidates if x[0] not in done_count]
    if args.tries:
        random.Random(42).shuffle(rest)
        rest = rest[: args.tries]

    groups = [rest[i:i + BATCH_SIZE] for i in range(0, len(rest), BATCH_SIZE)]
    print(f"Toplam uygun parça: {len(candidates)} | biten: {len(done_count)} | bu çalıştırmada: {len(rest)} "
          f"({len(groups)} istek)")
    if not groups:
        print("Yapılacak parça kalmadı.")
        return

    t0, question_count, err = time.time(), 0, 0
    with OUTPUT_FILE.open("a", encoding="utf-8") as f, ThreadPoolExecutor(CONCURRENCY) as pool:
        jobs = {pool.submit(build, g): g for g in groups}
        for n, is_ in enumerate(as_completed(jobs), start=1):
            try:
                lines = is_.result()
            except Exception as e:
                err += 1
                print(f"  ! bir grup atlandı ({type(e).__name__}); tekrar çalıştırınca yeniden denenecek")
                continue
            with _lock:
                for s in lines:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
                f.flush()
            question_count += sum(1 for s in lines if "soru" in s)
            if n % 20 == 0 or n == len(groups):
                print(f"  {n}/{len(groups)} istek | {question_count} soru | {time.time() - t0:.0f} sn")

    print(f"\nBitti: {question_count} soru üretildi, {err} grup hatalı. Süre: {time.time() - t0:.0f} sn")
    print(f"Token kullanımı: girdi {_token['girdi']:,} | çıktı {_token['cikti']:,}")
    if args.tries:
        rate = len(candidates) / max(len(rest), 1)
        print(f"Tüm {len(candidates)} parça için tahmin: girdi ~{int(_token['girdi'] * rate):,} | "
              f"çıktı ~{int(_token['cikti'] * rate):,} token")
        print("Örnek sorular:")
        sample = [json.loads(l) for l in OUTPUT_FILE.read_text(encoding="utf-8").splitlines() if '"soru"' in l]
        for s in sample[-6:]:
            print(f"  [{s['dil']}] {s['soru']}   <- {s['doc_id']}")
    print(f"Dosya: {OUTPUT_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    sys.exit(main())
