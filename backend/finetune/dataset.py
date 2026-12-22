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

rootDir = Path(__file__).resolve().parents[2]
load_dotenv(rootDir / ".env", override=True)

chunksFile = rootDir / "data" / "chunks" / "chunks.json"
outputFile = rootDir / "data" / "finetune" / "egitim_ciftleri.jsonl"

modelName = "gpt-5.6"
batchSize = 5
concurrency = 6
minChars = 300

# fine-tune için eğitim verisi: gpt'ye her parça için 1 türkçe 1 ingilizce soru yazdır
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=90, max_retries=3)

prompt = """Below are passages from machine learning / deep learning / LLM textbooks and papers.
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

lock = threading.Lock()
token = {"girdi": 0, "cikti": 0}


# 5 parçayı tek istekte gönder, gelen soruları satır satır döndür
def build(group):
    blocks = []
    for i, c in group:
        blocks.append(f'[id={i}] ({c.get("source_name")} | {c.get("section")})\n{c["raw_text"]}')
    content = "\n\n".join(blocks)
    answerText = client.responses.create(model=modelName, input=prompt.format(parcalar=content))

    # token kullanımını topla (maliyet tahmini için)
    u = getattr(answerText, "usage", None)
    if u:
        with lock:
            token["girdi"] += getattr(u, "input_tokens", 0) or 0
            token["cikti"] += getattr(u, "output_tokens", 0) or 0
    text_ = answerText.output_text or ""
    text_ = text_.strip()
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
    # yarıda kalırsa kaldığı yerden devam edebilmek için biten parçaları işaretle
    for i, _ in group:
        lines.append({"parca_no": i, "bitti": True})
    return lines


def main():
    global modelName, outputFile
    ap = argparse.ArgumentParser()
    ap.add_argument("--deneme", dest="tries", type=int, default=0, help="sadece N parça (rastgele) ile dene")
    ap.add_argument("--model", default=modelName, help="ör. gpt-5.6-luna (çok daha ucuz)")
    ap.add_argument("--cikti", default=None,
                    help="çıktı dosyası (varsayılan data/finetune/egitim_ciftleri.jsonl); v3 için egitim_ciftleri_v3.jsonl")
    args = ap.parse_args()
    modelName = args.model
    if args.cikti:
        outputFile = rootDir / "data" / "finetune" / args.cikti
    print(f"Çıktı: {outputFile.relative_to(rootDir)}")
    print(f"Model: {modelName}")

    pieces = json.loads(chunksFile.read_text(encoding="utf-8"))

    # 300 karakterden kısa parçalar için soru üretme
    candidates = []
    number = 0
    for c in pieces:
        number = number + 1
        if len(c.get("raw_text", "")) >= minChars:
            candidates.append((number, c))

    outputFile.parent.mkdir(parents=True, exist_ok=True)
    doneCount = set()
    if outputFile.exists():
        for line in outputFile.read_text(encoding="utf-8").splitlines():
            if line.strip():
                doneCount.add(json.loads(line)["parca_no"])
    rest = []
    for x in candidates:
        if x[0] not in doneCount:
            rest.append(x)
    if args.tries:
        random.Random(42).shuffle(rest)
        rest = rest[: args.tries]

    groups = []
    for i in range(0, len(rest), batchSize):
        groups.append(rest[i:i + batchSize])
    print(f"Toplam uygun parça: {len(candidates)} | biten: {len(doneCount)} | bu çalıştırmada: {len(rest)} "
          f"({len(groups)} istek)")
    if not groups:
        print("Yapılacak parça kalmadı.")
        return

    t0 = time.time()
    questionCount = 0
    err = 0
    # 6 istek aynı anda gidiyor, biten sonuç dosyaya hemen yazılıyor
    with outputFile.open("a", encoding="utf-8") as f, ThreadPoolExecutor(concurrency) as pool:
        jobs = {}
        for g in groups:
            jobs[pool.submit(build, g)] = g

        n = 0
        for is_ in as_completed(jobs):
            n = n + 1
            try:
                lines = is_.result()
            except Exception as e:
                err += 1
                print(f"  ! bir grup atlandı ({type(e).__name__}); tekrar çalıştırınca yeniden denenecek")
                continue
            with lock:
                for s in lines:
                    f.write(json.dumps(s, ensure_ascii=False) + "\n")
                f.flush()
            for s in lines:
                if "soru" in s:
                    questionCount = questionCount + 1
            if n % 20 == 0 or n == len(groups):
                print(f"  {n}/{len(groups)} istek | {questionCount} soru | {time.time() - t0:.0f} sn")

    print(f"\nBitti: {questionCount} soru üretildi, {err} grup hatalı. Süre: {time.time() - t0:.0f} sn")
    print(f"Token kullanımı: girdi {token['girdi']:,} | çıktı {token['cikti']:,}")
    if args.tries:
        rate = len(candidates) / max(len(rest), 1)
        print(f"Tüm {len(candidates)} parça için tahmin: girdi ~{int(token['girdi'] * rate):,} | "
              f"çıktı ~{int(token['cikti'] * rate):,} token")
        print("Örnek sorular:")
        sample = []
        for line in outputFile.read_text(encoding="utf-8").splitlines():
            if '"soru"' in line:
                sample.append(json.loads(line))
        for s in sample[-6:]:
            print(f"  [{s['dil']}] {s['soru']}   <- {s['doc_id']}")
    print(f"Dosya: {outputFile.relative_to(rootDir)}")


if __name__ == "__main__":
    sys.exit(main())
