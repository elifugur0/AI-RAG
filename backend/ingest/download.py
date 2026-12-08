"""
Step 1 of ingest: download the arXiv papers listed in data/papers.json into data/pdfs.

Each entry has the arXiv number, file name, title, institution and year. Before downloading,
the real title is fetched from the arXiv API and compared with the title in the list; if they
do not match (wrong number) the paper is skipped and shown in the report, so a wrong PDF never
slips into the system quietly.

Files already downloaded are skipped; if it stops halfway, just run it again. arXiv asks for
3 seconds between requests (~10 minutes in total). Only the Python standard library is used.

    python backend/ingest/download.py
"""
import difflib
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER_LIST = ROOT / "data" / "papers.json"
PDF_DIR = ROOT / "data" / "pdfs"
REPORT_FILE = ROOT / "data" / "download_report.txt"
API = "https://export.arxiv.org/api/query?max_results=50&id_list="
WAIT_SECONDS = 3.0
HTTP_HEADERS = {"User-Agent": "AI-RAG bitirme projesi (download script)"}
ATOM = "{http://www.w3.org/2005/Atom}"

# Mac'te python.org'dan kurulan Python sistemin sertifikalarını görmüyor
# (CERTIFICATE_VERIFY_FAILED). venv'de zaten olan certifi paketinin sertifikaları kullanılır.
try:
    import ssl
    import certifi
    SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_CONTEXT = None


def http_get(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HTTP_HEADERS), timeout=60, context=SSL_CONTEXT) as r:
                return r.read()
        except Exception as err:  # ağ hatası: biraz bekleyip yeniden dene
            if i == tries - 1:
                raise
            print(f"   tekrar deneniyor ({err})", flush=True)
            time.sleep(WAIT_SECONDS * (i + 2))


def simplify(content):
    return re.sub(r"[^a-z0-9]+", " ", content.lower()).strip()


def arxiv_titles(numbers):
    """arXiv numarası -> gerçek başlık (20'şerli gruplar hâlinde)."""
    outcome = {}
    for i in range(0, len(numbers), 20):
        group = numbers[i:i + 20]
        root = ET.fromstring(http_get(API + ",".join(group)))
        for e in root.findall(ATOM + "entry"):
            num = e.findtext(ATOM + "id", "").rsplit("/abs/", 1)[-1]
            num = re.sub(r"v\d+$", "", num)
            outcome[num] = " ".join(e.findtext(ATOM + "title", "").split())
        time.sleep(WAIT_SECONDS)
    return outcome


def same_title(expected, actual):
    a, b = simplify(expected), simplify(actual)
    return bool(b) and (a == b or a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)


def main():
    papers = json.loads(PAPER_LIST.read_text(encoding="utf-8"))
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    missing = [m for m in papers if not (PDF_DIR / (m["file"] + ".pdf")).exists()]
    print(f"Listede {len(papers)} makale, indirilecek {len(missing)}.")
    if not missing:
        return

    print("arXiv'den başlıklar kontrol ediliyor...", flush=True)
    actual = arxiv_titles([m["arxiv"] for m in missing])

    downloaded, skipped, failed = [], [], []
    for n, m in enumerate(missing, 1):
        g = actual.get(m["arxiv"], "")
        if not same_title(m["title"], g):
            skipped.append(f'{m["arxiv"]}  {m["file"]}\n    beklenen: {m["title"]}\n    arXiv   : {g or "(bulunamadı)"}')
            print(f"[{n}/{len(missing)}] ATLANDI (başlık tutmadı): {m['file']}", flush=True)
            continue
        target = PDF_DIR / (m["file"] + ".pdf")
        try:
            data = http_get(f"https://arxiv.org/pdf/{m['arxiv']}")
            if not data.startswith(b"%PDF"):
                raise ValueError("gelen dosya PDF değil")
            tmp_path = target.with_suffix(".part")
            tmp_path.write_bytes(data)
            tmp_path.rename(target)
            downloaded.append(m["file"])
            print(f"[{n}/{len(missing)}] {m['file']}.pdf ({len(data) / 1e6:.1f} MB)", flush=True)
        except Exception as err:
            failed.append(f'{m["arxiv"]}  {m["file"]}: {err}')
            print(f"[{n}/{len(missing)}] HATA: {m['file']} ({err})", flush=True)
        time.sleep(WAIT_SECONDS)

    report = [f"İndirilen: {len(downloaded)}", f"Başlığı tutmadığı için atlanan: {len(skipped)}",
             *skipped, f"Hata veren: {len(failed)}", *failed,
             f"data/pdfs içindeki toplam PDF: {len(list(PDF_DIR.glob('*.pdf')))}"]
    REPORT_FILE.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report))
    print(f"\nRapor: {REPORT_FILE}")
    if failed:
        print("Hata verenler için betiği tekrar çalıştırmak yeterli (inenler atlanır).")


if __name__ == "__main__":
    sys.exit(main())
