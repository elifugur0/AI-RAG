"""
Kaynak indirme: data/makale_listesi.json'daki arXiv makalelerini data/pdfs'e indirir
===================================================================================

Her makale için listede arXiv numarası, dosya adı, başlık, kurum ve yıl var.
İndirmeden önce arXiv API'sinden makalenin gerçek başlığı alınır ve listedeki
başlıkla karşılaştırılır. Tutmazsa (yanlış numara) o makale indirilmez, raporda
gösterilir. Böylece yanlış PDF sessizce sisteme girmez.

Zaten indirilmiş dosyalar atlanır; yarıda kalırsa tekrar çalıştırmak yeterli.
arXiv'in isteği üzerine istekler arasında 3 sn beklenir (~10 dk sürer).

Sadece Python'un kendi kütüphaneleri kullanılır.

Çalıştırma (proje klasöründe):
    python src/kaynak_indir.py
"""
import difflib
import json
import re
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LISTE = PROJECT_ROOT / "data" / "makale_listesi.json"
PDF_DIR = PROJECT_ROOT / "data" / "pdfs"
RAPOR = PROJECT_ROOT / "data" / "indirme_raporu.txt"
API = "https://export.arxiv.org/api/query?max_results=50&id_list="
BEKLEME = 3.0
BASLIK = {"User-Agent": "AI-RAG bitirme projesi (kaynak indirme betigi)"}
ATOM = "{http://www.w3.org/2005/Atom}"

# Mac'te python.org'dan kurulan Python sistemin sertifikalarını görmüyor
# (CERTIFICATE_VERIFY_FAILED). venv'de zaten olan certifi paketinin sertifikaları kullanılır.
try:
    import ssl
    import certifi
    SSL_BAGLAMI = ssl.create_default_context(cafile=certifi.where())
except ImportError:
    SSL_BAGLAMI = None


def getir(url, deneme=3):
    for i in range(deneme):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=BASLIK), timeout=60, context=SSL_BAGLAMI) as r:
                return r.read()
        except Exception as hata:  # ağ hatası: biraz bekleyip yeniden dene
            if i == deneme - 1:
                raise
            print(f"   tekrar deneniyor ({hata})", flush=True)
            time.sleep(BEKLEME * (i + 2))


def sade(metin):
    return re.sub(r"[^a-z0-9]+", " ", metin.lower()).strip()


def basliklar(numaralar):
    """arXiv numarası -> gerçek başlık (20'şerli gruplar hâlinde)."""
    sonuc = {}
    for i in range(0, len(numaralar), 20):
        grup = numaralar[i:i + 20]
        kok = ET.fromstring(getir(API + ",".join(grup)))
        for e in kok.findall(ATOM + "entry"):
            no = e.findtext(ATOM + "id", "").rsplit("/abs/", 1)[-1]
            no = re.sub(r"v\d+$", "", no)
            sonuc[no] = " ".join(e.findtext(ATOM + "title", "").split())
        time.sleep(BEKLEME)
    return sonuc


def ayni_baslik(beklenen, gercek):
    a, b = sade(beklenen), sade(gercek)
    return bool(b) and (a == b or a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.8)


def main():
    liste = json.loads(LISTE.read_text(encoding="utf-8"))
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    eksik = [m for m in liste if not (PDF_DIR / (m["dosya"] + ".pdf")).exists()]
    print(f"Listede {len(liste)} makale, indirilecek {len(eksik)}.")
    if not eksik:
        return

    print("arXiv'den başlıklar kontrol ediliyor...", flush=True)
    gercek = basliklar([m["arxiv"] for m in eksik])

    indirilen, atlanan, hatali = [], [], []
    for n, m in enumerate(eksik, 1):
        g = gercek.get(m["arxiv"], "")
        if not ayni_baslik(m["ad"], g):
            atlanan.append(f'{m["arxiv"]}  {m["dosya"]}\n    beklenen: {m["ad"]}\n    arXiv   : {g or "(bulunamadı)"}')
            print(f"[{n}/{len(eksik)}] ATLANDI (başlık tutmadı): {m['dosya']}", flush=True)
            continue
        hedef = PDF_DIR / (m["dosya"] + ".pdf")
        try:
            veri = getir(f"https://arxiv.org/pdf/{m['arxiv']}")
            if not veri.startswith(b"%PDF"):
                raise ValueError("gelen dosya PDF değil")
            gecici = hedef.with_suffix(".indiriliyor")
            gecici.write_bytes(veri)
            gecici.rename(hedef)
            indirilen.append(m["dosya"])
            print(f"[{n}/{len(eksik)}] {m['dosya']}.pdf ({len(veri) / 1e6:.1f} MB)", flush=True)
        except Exception as hata:
            hatali.append(f'{m["arxiv"]}  {m["dosya"]}: {hata}')
            print(f"[{n}/{len(eksik)}] HATA: {m['dosya']} ({hata})", flush=True)
        time.sleep(BEKLEME)

    rapor = [f"İndirilen: {len(indirilen)}", f"Başlığı tutmadığı için atlanan: {len(atlanan)}",
             *atlanan, f"Hata veren: {len(hatali)}", *hatali,
             f"data/pdfs içindeki toplam PDF: {len(list(PDF_DIR.glob('*.pdf')))}"]
    RAPOR.write_text("\n".join(rapor) + "\n", encoding="utf-8")
    print("\n" + "\n".join(rapor))
    print(f"\nRapor: {RAPOR}")
    if hatali:
        print("Hata verenler için betiği tekrar çalıştırmak yeterli (inenler atlanır).")


if __name__ == "__main__":
    sys.exit(main())
