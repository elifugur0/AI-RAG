"""
Parçalara bağlam ekler (Adım 1).

Sorun: Semantic chunker uzun maddeleri ortasından bölüyor. Mesela Madde 12'de
"b) Ödeme kesintisi ... şunlardır:" başlığı bir parçada, altındaki
"3) ... dört gün katılmamak" satırı başka parçada kalıyor. GPT cezanın adını göremiyor.

Çözüm: Her parçanın başına bir bağlam satırı yazıyoruz:
    [Öğretmenlik Mesleği Kanunu (7528) | Madde 12 – Disiplin cezaları ... | (1) ... > b) Ödeme kesintisi]
Bağlam satırı, parçanın içinde bulunduğu fıkra ve bent başlığını önceki parçalardan taşır.

Girdi : data/chunks/ogretmenlikKanunu_semantic_chunks.json
Çıktı : data/chunks/ogretmenlikKanunu_semantic_ctx_chunks.json

- "text"        : bağlam satırı + orijinal metin (arama ve GPT bunu görür)
- "raw_text"    : orijinal metin
- "context_header": sadece bağlam satırı
- "article_label" : "Madde 12" ya da "Geçici Madde 3" (karışmasın diye)

Çalıştırma (proje klasöründe):
    python src/chunking/add_context.py
"""
import json
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GIRDI = PROJECT_ROOT / "data" / "chunks" / "ogretmenlikKanunu_semantic_chunks.json"
CIKTI = PROJECT_ROOT / "data" / "chunks" / "ogretmenlikKanunu_semantic_ctx_chunks.json"

KANUN_ADLARI = {
    "ogretmenlikKanunu.pdf": "Öğretmenlik Mesleği Kanunu (7528)",
}

# "(2) " -> fıkra,  "b) " / "ç) " -> bent,  "3) " -> alt bent
FIKRA = re.compile(r"\((\d+)\)\s")
BENT = re.compile(r"(?:(?<=\s)|^)([a-zçğıöşü])\)\s")
ALT_BENT = re.compile(r"(?:(?<=\s)|^)(\d+)\)\s")

BASLIK_MAX = 110  # bundan uzun başlıkları kısaltıyoruz


def kisalt(metin, n=BASLIK_MAX):
    metin = " ".join(metin.split())
    return metin if len(metin) <= n else metin[: n - 1].rstrip() + "…"


def baslik_al(metin, bas):
    """bas konumundan itibaren ilk ';', ':' veya '.' işaretine kadar olan kısmı alır."""
    parca = metin[bas:]
    m = re.search(r"[;:.]", parca)
    return kisalt(parca[: m.start()] if m else parca)


def madde_etiketi(c):
    if c.get("article_type") == "gecici_madde":
        return f"Geçici Madde {c['article_number']}"
    return f"Madde {c['article_number']}"


def acik_basliklar(onceki_metin):
    """
    Önceki parçaların metnine bakıp, sonda hâlâ "açık" olan fıkra ve bent başlığını bulur.
    Döner: (fikra_basligi | None, bent_basligi | None)
    """
    fikralar = list(FIKRA.finditer(onceki_metin))
    if not fikralar:
        return None, None
    son_fikra = fikralar[-1]
    fikra_baslik = f"({son_fikra.group(1)}) " + baslik_al(onceki_metin, son_fikra.end())

    fikra_sonrasi = onceki_metin[son_fikra.start():]
    bentler = list(BENT.finditer(fikra_sonrasi))
    bent_baslik = None
    if bentler:
        b = bentler[-1]
        bent_baslik = f"{b.group(1)}) " + baslik_al(fikra_sonrasi, b.end())
    return fikra_baslik, bent_baslik


def main():
    chunks = json.loads(GIRDI.read_text(encoding="utf-8"))

    # aynı maddenin önceki parçalarının metnini biriktiriyoruz
    onceki = {}
    yeni = []

    for c in chunks:
        anahtar = (c.get("law_name"), c.get("article_type"), c.get("article_number"))
        metin = c.get("text", "").strip()
        etiket = madde_etiketi(c)

        kanun = KANUN_ADLARI.get(c.get("law_name"), c.get("law_name") or "")
        baslik = f"{etiket}"
        if c.get("article_title"):
            baslik += f" – {kisalt(c['article_title'], 90)}"
        parcalar = [kanun, baslik]

        onceki_metin = onceki.get(anahtar, "")
        if onceki_metin:
            fikra_b, bent_b = acik_basliklar(onceki_metin)
            # parça yeni bir fıkrayla başlıyorsa önceki fıkra/bent taşınmaz
            if FIKRA.match(metin):
                pass
            # yeni bir bentle başlıyorsa sadece fıkra başlığı taşınır
            elif BENT.match(metin):
                if fikra_b:
                    parcalar.append(fikra_b)
            # alt bentle ya da cümle ortasından başlıyorsa ikisi de taşınır
            else:
                yol = " > ".join(x for x in (fikra_b, bent_b) if x)
                if yol:
                    parcalar.append(yol)

        header = "[" + " | ".join(p for p in parcalar if p) + "]"

        y = dict(c)
        y["raw_text"] = metin
        y["context_header"] = header
        y["article_label"] = etiket
        y["text"] = header + "\n" + metin
        y["chunking_method"] = "semantic_ctx"
        yeni.append(y)

        onceki[anahtar] = (onceki_metin + " " + metin).strip()

    CIKTI.write_text(json.dumps(yeni, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(yeni)} parça yazıldı: {CIKTI}")


if __name__ == "__main__":
    main()
