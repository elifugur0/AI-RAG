import difflib
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ElementTree
from pathlib import Path

rootDir = Path(__file__).resolve().parents[2]
paperList = rootDir / "data" / "papers.json"
pdfDir = rootDir / "data" / "pdfs"
reportFile = rootDir / "data" / "download_report.txt"
arxivApi = "https://export.arxiv.org/api/query?max_results=50&id_list="
waitSeconds = 3.0
httpHeaders = {"User-Agent": "AI-RAG bitirme projesi (download script)"}
atom = "{http://www.w3.org/2005/Atom}"

try:
    import ssl
    import certifi
    sslContext = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    sslContext = None


# hata olursa biraz bekleyip tekrar dene
def httpGet(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=httpHeaders)
            with urllib.request.urlopen(req, timeout=60, context=sslContext) as r:
                return r.read()
        except Exception as err:
            if i == tries - 1:
                raise
            print(f"   tekrar deneniyor ({err})", flush=True)
            time.sleep(waitSeconds * (i + 2))


def simplify(content):
    content = content.lower()
    content = re.sub(r"[^a-z0-9]+", " ", content)
    return content.strip()


# arxiv numaralarının gerçek başlıklarını al (20'şer 20'şer)
def arxivTitles(numbers):
    outcome = {}
    for i in range(0, len(numbers), 20):
        group = numbers[i:i + 20]
        root = ElementTree.fromstring(httpGet(arxivApi + ",".join(group)))
        for e in root.findall(atom + "entry"):
            num = e.findtext(atom + "id", "").rsplit("/abs/", 1)[-1]
            num = re.sub(r"v\d+$", "", num)
            title = e.findtext(atom + "title", "")
            outcome[num] = " ".join(title.split())
        time.sleep(waitSeconds)
    return outcome


# listedeki başlık ile arxiv'deki başlık aynı makale mi
def sameTitle(expected, actual):
    a = simplify(expected)
    b = simplify(actual)
    if not b:
        return False
    if a == b or a in b or b in a:
        return True
    ratio = difflib.SequenceMatcher(None, a, b).ratio()
    return ratio >= 0.8


def main():
    papers = json.loads(paperList.read_text(encoding="utf-8"))
    pdfDir.mkdir(parents=True, exist_ok=True)

    missing = []
    for m in papers:
        if not (pdfDir / (m["file"] + ".pdf")).exists():
            missing.append(m)
    print(f"Listede {len(papers)} makale, indirilecek {len(missing)}.")
    if not missing:
        return

    print("arXiv'den başlıklar kontrol ediliyor...", flush=True)
    numbers = []
    for m in missing:
        numbers.append(m["arxiv"])
    actual = arxivTitles(numbers)

    downloaded = []
    skipped = []
    failed = []
    n = 0
    for m in missing:
        n = n + 1
        g = actual.get(m["arxiv"], "")

        # başlık tutmazsa yanlış makaleyi indirmemek için atla
        if not sameTitle(m["title"], g):
            skipped.append(f'{m["arxiv"]}  {m["file"]}\n    beklenen: {m["title"]}\n    arXiv   : {g or "(bulunamadı)"}')
            print(f"[{n}/{len(missing)}] ATLANDI (başlık tutmadı): {m['file']}", flush=True)
            continue

        target = pdfDir / (m["file"] + ".pdf")
        try:
            data = httpGet(f"https://arxiv.org/pdf/{m['arxiv']}")
            if not data.startswith(b"%PDF"):
                raise ValueError("gelen dosya PDF değil")

            # önce .part olarak yaz, bitince adını değiştir
            tmpPath = target.with_suffix(".part")
            tmpPath.write_bytes(data)
            tmpPath.rename(target)
            downloaded.append(m["file"])
            print(f"[{n}/{len(missing)}] {m['file']}.pdf ({len(data) / 1e6:.1f} MB)", flush=True)
        except Exception as err:
            failed.append(f'{m["arxiv"]}  {m["file"]}: {err}')
            print(f"[{n}/{len(missing)}] HATA: {m['file']} ({err})", flush=True)
        time.sleep(waitSeconds)

    pdfCount = len(list(pdfDir.glob("*.pdf")))
    report = []
    report.append(f"İndirilen: {len(downloaded)}")
    report.append(f"Başlığı tutmadığı için atlanan: {len(skipped)}")
    report.extend(skipped)
    report.append(f"Hata veren: {len(failed)}")
    report.extend(failed)
    report.append(f"data/pdfs içindeki toplam PDF: {pdfCount}")

    reportFile.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report))
    print(f"\nRapor: {reportFile}")
    if failed:
        print("Hata verenler için betiği tekrar çalıştırmak yeterli (inenler atlanır).")


if __name__ == "__main__":
    sys.exit(main())
