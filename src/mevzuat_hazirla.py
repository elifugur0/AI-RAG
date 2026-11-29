"""
Mevzuat hazırlama (yeni, düzeltilmiş parçalayıcı)
==================================================

data/pdfs içindeki tüm PDF'leri (kanunlar + Y_ ile başlayan yönetmelikler)
okur, maddelere ayırır, uzun maddeleri böler ve her parçanın başına bağlam yazar.

Eski chunker.py'deki 4 hatanın düzeltmesi:
  1) Geçici Madde etiketi: "Geçici" / "GEÇİCİ" ikisi de doğru tanınır.
  2) Dipnotlar: belgedeki en yaygın yazı boyutu (gövde) bulunur, ondan küçük
     yazılar (dipnot, üst simge numarası, sayfa altbilgisi) atılır.
  3) Sondaki listeler: "ANA KANUNA İŞLENEMEYEN HÜKÜMLER" ve
     "EK VE DEĞİŞİKLİK YAPAN/GETİREN MEVZUAT" başlıklarında metin kesilir.
     "I SAYILI CETVEL" gibi tablolar ayrı parça olur.
  4) Uzun maddeler fıkra/bent sınırından ~1.200 karakterlik parçalara bölünür.

Ek olarak: Y_ ile başlayan dosyalar yönetmelik sayılır; adı, Resmî Gazete
tarihi ve sayısı PDF'in ilk sayfasından okunur.

Eski chunker.py ve eski parçalar olduğu gibi bırakıldı (eski sistem bozulmasın).

Gerekli paket: pdfplumber  (pip install pdfplumber)

Çalıştırma (proje klasöründe):
    python src/mevzuat_hazirla.py

Çıktılar:
    data/chunks/mevzuat_chunks.json      -> Qdrant'a yüklenecek parçalar
    data/chunks/mevzuat_maddeler.json    -> madde düzeyinde (kontrol için)
    data/chunks/mevzuat_rapor.txt        -> belge başına özet
"""
import collections
import json
import re
import sys
from pathlib import Path

import pdfplumber

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = PROJECT_ROOT / "data" / "pdfs"
OUT_DIR = PROJECT_ROOT / "data" / "chunks"

HEDEF_UZUNLUK = 1200   # bir parçanın hedef karakter sayısı
AZAMI_UZUNLUK = 1800   # BGE-M3 (512 token) için güvenli üst sınır
BASLIK_MAX = 110

# ---------------------------------------------------------------------------
# Kalıplar
# ---------------------------------------------------------------------------
MADDE_RE = re.compile(
    r"^(?P<on>(?:GEÇİCİ|Geçici|GEÇICI|EK|Ek|MÜKERRER|Mükerrer)\s+)?"
    r"(?:MADDE|Madde)\s+(?P<no>\d+(?:/[A-ZÇĞİÖŞÜ])?)\s*[-–—]"
)
BOLUM_RE = re.compile(
    r"^(?:(?:ON\s*)?(?:BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|"
    r"SEKİZİNCİ|DOKUZUNCU)|ONUNCU|YİRMİNCİ)\s+(?:BÖLÜM|KISIM)\s*$"
)
CETVEL_RE = re.compile(r"^\(?[IVXL]+\)?\s+SAYILI\b.*CETVEL", re.IGNORECASE)
KUYRUK_RE = re.compile(
    r"ANA KANUNA İŞLENEMEYEN|EK VE DEĞİŞİKLİK (?:YAPAN|GETİREN)|"
    r"YÜRÜRLÜĞE GİRİŞ TARİHİNİ GÖSTERİR"
)
FIKRA_RE = re.compile(r"^\((\d+)\)\s")
BENT_RE = re.compile(r"^([a-zçğıöşü]|[A-ZÇĞİÖŞÜ])\s?[)\-–]\s")
ALT_BENT_RE = re.compile(r"^(\d+)\s?[)\-–.]\s")
GURULTU_RE = re.compile(
    r"^(?:\d{1,3}|Sayfa \d+ / \d+|\d{1,2}\.\d{1,2}\.\d{4} \d{1,2}:\d{2}.*|https?://\S+|Ekleri? için tıklayınız)$"
)


# ---------------------------------------------------------------------------
# Türkçe yardımcılar
# ---------------------------------------------------------------------------
def tr_kucuk(s):
    return s.replace("I", "ı").replace("İ", "i").lower()


def tr_baslik(s):
    """'DEVLET MEMURLARI KANUNU' -> 'Devlet Memurları Kanunu'"""
    kucuk_kalsin = {"ve", "ile", "veya", "ya", "da", "de", "ki", "için", "dair", "hakkında", "ilişkin"}
    kelimeler = []
    for i, (k, orj) in enumerate(zip(tr_kucuk(s).split(), s.split())):
        if re.fullmatch(r"\(?[IVXL]+\)?:?", orj):   # Roma rakamı: II, (IV)
            kelimeler.append(orj)
        elif i > 0 and k in kucuk_kalsin:
            kelimeler.append(k)
        else:
            bas = k[0]
            bas = {"i": "İ", "ı": "I"}.get(bas, bas.upper())
            kelimeler.append(bas + k[1:])
    return " ".join(kelimeler)


def kisalt(s, n=BASLIK_MAX):
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# 1) PDF okuma: gövde metni + ham ilk sayfa
# ---------------------------------------------------------------------------
def pdf_oku(yol):
    pdf = pdfplumber.open(yol)
    boyut = collections.Counter()
    for p in pdf.pages:
        for ch in p.chars:
            boyut[round(ch["size"], 1)] += 1
    govde = boyut.most_common(1)[0][0]
    esik = govde - 0.5

    ham_ilk = pdf.pages[0].extract_text() or ""
    sayfalar = []
    for p in pdf.pages:
        filtreli = p.filter(lambda o: o.get("object_type") != "char" or o["size"] >= esik)
        # Bazı PDF'lerde (ör. Kariyer Basamakları Yönetmeliği) küçük "i" harfi bozuk
        # tanımlanmış ve \x00 olarak çıkıyor; geri "i" yapıyoruz.
        sayfalar.append((filtreli.extract_text() or "").replace("\x00", "i"))

    # birçok sayfada tekrar eden satırları (sayfa başlığı vb.) at
    sayac = collections.Counter()
    for s in sayfalar:
        for satir in set(x.strip() for x in s.split("\n")):
            sayac[satir] += 1
    tekrar = {s for s, n in sayac.items() if len(sayfalar) >= 4 and n >= max(3, len(sayfalar) * 0.4)}

    satirlar = []  # (sayfa_no, satir)
    for i, s in enumerate(sayfalar, start=1):
        for satir in s.split("\n"):
            satir = satir.strip()
            if not satir or satir in tekrar or GURULTU_RE.match(satir):
                continue
            satirlar.append((i, satir))
    return {"govde_punto": govde, "ham_ilk": ham_ilk, "satirlar": satirlar, "sayfa": len(pdf.pages)}


# ---------------------------------------------------------------------------
# 2) Belge bilgisi (kanun / yönetmelik)
# ---------------------------------------------------------------------------
AYLAR = "Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık"


def belge_bilgisi(dosya, ham_ilk):
    stem = dosya.stem
    satirlar = [s.strip() for s in ham_ilk.split("\n") if s.strip()]

    if not stem.upper().startswith("Y_"):
        baslik = []
        for s in satirlar:
            if s.upper().startswith("KANUN NUMARASI"):
                break
            baslik.append(s)
        ad = re.sub(r"(KANUNU?)\s*\d+$", r"\1", " ".join(baslik)).strip() or f"{stem} Sayılı Kanun"
        metin = " ".join(satirlar)
        rg = re.search(r"R\.\s*Gazete\s*:?\s*Tarih\s*:?\s*([\d/.]+)\s*Sayı\s*:?\s*(\d+)", metin)
        kabul = re.search(r"Kabul Tarihi\s*:?\s*([\d/.]+)", metin)
        return {
            "doc_id": stem,
            "doc_type": "kanun",
            "law_number": stem,
            "law_name": tr_baslik(ad),
            "kisa_ref": f"{stem} sayılı Kanun",
            "kabul_tarihi": kabul.group(1) if kabul else None,
            "rg_tarih": rg.group(1) if rg else None,
            "rg_sayi": rg.group(2) if rg else None,
            "kaynak": "mevzuat.gov.tr (güncel metin)",
        }

    metin = " ".join(satirlar)
    tarih = re.search(rf"(\d{{1,2}} (?:{AYLAR}) \d{{4}})", metin)
    sayi = re.search(r"Sayı\s*:\s*(\d+)", metin)
    # ad: "...Bakanlığından:" satırından sonra BÖLÜM/KISIM/MADDE'ye kadar
    ad_satir, basladi = [], False
    for s in satirlar:
        if basladi:
            if BOLUM_RE.match(s) or MADDE_RE.match(s) or s.startswith("BİRİNCİ") or s.startswith("Not:"):
                break
            if s.upper() == s:
                ad_satir.append(s)
        elif s.endswith("Bakanlığından:"):
            basladi = True
    ad = " ".join(ad_satir) or stem
    tur = "toplu_sozlesme" if "TOPLU SÖZLEŞME" in ad else "yonetmelik"
    return {
        "doc_id": stem,
        "doc_type": tur,
        "law_number": None,
        "law_name": tr_baslik(ad),
        "kisa_ref": f"RG {tarih.group(1) if tarih else '?'}, Sayı {sayi.group(1) if sayi else '?'}",
        "kabul_tarihi": None,
        "rg_tarih": tarih.group(1) if tarih else None,
        "rg_sayi": sayi.group(1) if sayi else None,
        "kaynak": "Resmî Gazete (ilk yayımlandığı hâli)",
    }


# ---------------------------------------------------------------------------
# 3) Maddelere ayırma
# ---------------------------------------------------------------------------
def madde_turu(on_ek):
    if not on_ek:
        return "madde"
    k = tr_kucuk(on_ek.strip())
    if k.startswith("geç"):
        return "gecici_madde"
    if k.startswith("ek"):
        return "ek_madde"
    if k.startswith("mük"):
        return "mukerrer_madde"
    return "madde"


ETIKET = {"madde": "Madde", "gecici_madde": "Geçici Madde", "ek_madde": "Ek Madde",
          "mukerrer_madde": "Mükerrer Madde", "cetvel": ""}


def kuyruk_mu(s):
    """Kanun metninin bittiği, ek listelerin başladığı başlık satırı mı?"""
    k = tr_kucuk(s)
    if "kanuna işlenemeyen" in k or k.startswith("işlenemeyen hükümler"):
        return len(s) < 120 and not MADDE_RE.match(s)
    return bool(KUYRUK_RE.search(s)) and s.upper() == s


def baslik_mi(s, iki_nokta=False):
    """Kısa, cümle olmayan satır. 657 gibi eski kanunlarda başlıklar ':' ile biter
    (iki_nokta=True ise bu da kabul edilir; sadece hemen altında madde başlıyorsa kullanılır)."""
    yasak = (".", ";", ",") if iki_nokta else (".", ":", ";", ",")
    if not s or not (s[0].isupper() or s[0].isdigit()) or (s.upper() == s and len(s) > 3) or s.endswith(")"):
        return False
    return (len(s) <= 120 and not s.endswith(yasak) and not MADDE_RE.match(s)
            and not BOLUM_RE.match(s) and not FIKRA_RE.match(s) and not CETVEL_RE.match(s)
            and not BENT_RE.match(s) and not ALT_BENT_RE.match(s))


def maddelere_ayir(satirlar):
    maddeler, mevcut = [], None
    bolum, bolum_baslik = None, None
    kesildi_sayfa = None
    atla = -1

    for idx, (sayfa, s) in enumerate(satirlar):
        if idx == atla:
            continue
        sonraki_s = satirlar[idx + 1][1] if idx + 1 < len(satirlar) else ""
        if (maddeler or mevcut) and (kuyruk_mu(s) or (s.upper() == s and kuyruk_mu(s + " " + sonraki_s))):
            kesildi_sayfa = sayfa
            break

        if BOLUM_RE.match(s):
            bolum = s
            nxt = satirlar[idx + 1][1] if idx + 1 < len(satirlar) else ""
            bolum_baslik = nxt if (baslik_mi(nxt) and not MADDE_RE.match(nxt)) else None
            if bolum_baslik:
                atla = idx + 1
            continue

        m = MADDE_RE.match(s)
        c = CETVEL_RE.match(s) if (maddeler or mevcut) else None
        if m or c:
            if mevcut:
                maddeler.append(mevcut)
            onceki = satirlar[idx - 1][1] if idx > 0 else ""
            if m:
                tur = madde_turu(m.group("on"))
                no = m.group("no")
                baslik = onceki.rstrip(":").strip() if (baslik_mi(onceki, iki_nokta=True) and onceki != bolum_baslik) else None
                etiket = f"{ETIKET[tur]} {no}"
            else:
                tur, no, baslik = "cetvel", s, None
                etiket = tr_baslik(s.rstrip(":"))
            mevcut = {"article_type": tur, "article_number": no, "article_label": etiket,
                      "article_title": baslik, "section": bolum, "section_title": bolum_baslik,
                      "start_page": sayfa, "end_page": sayfa, "satirlar": [s]}
            continue

        if mevcut:
            # bir sonraki maddenin başlığı olacak satırı bu maddeye ekleme
            sonraki = satirlar[idx + 1][1] if idx + 1 < len(satirlar) else ""
            if baslik_mi(s, iki_nokta=True) and MADDE_RE.match(sonraki):
                continue
            # "EK MADDELER", "GEÇİCİ MADDELER" gibi büyük harfli ara başlıklar (tablolar hariç)
            onceki_s = satirlar[idx - 1][1] if idx > 0 else ""
            if (mevcut["article_type"] != "cetvel" and s.upper() == s and 3 < len(s) < 60
                    and re.search(r"[A-ZÇĞİÖŞÜ]{3}", s) and onceki_s.endswith((".", ":", ")"))
                    and (MADDE_RE.match(sonraki) or baslik_mi(sonraki, iki_nokta=True))):
                continue
            mevcut["satirlar"].append(s)
            mevcut["end_page"] = sayfa

    if mevcut:
        maddeler.append(mevcut)

    for md in maddeler:
        govde = " ".join(md["satirlar"])
        sadece = MADDE_RE.sub("", govde, count=1).strip()
        # "(Mülga: ...)" ya da "22 – (Mülga: ...)" (15-22. maddeler mülga) gibi içeriksiz maddeler
        md["mulga"] = bool(re.match(r"^(?:\d+\s*[-–—]\s*)?\(?\s*Mülga", sadece)) and len(sadece) < 400
    return maddeler, kesildi_sayfa


# ---------------------------------------------------------------------------
# 4) Uzun maddeleri bölme + bağlam başlığı
# ---------------------------------------------------------------------------
def birimlere_ayir(satirlar):
    """Satırları fıkra / bent / alt bent başlangıçlarında birimlere ayırır."""
    birimler, cur = [], []
    for s in satirlar:
        if cur and (FIKRA_RE.match(s) or BENT_RE.match(s) or ALT_BENT_RE.match(s)):
            birimler.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        birimler.append(" ".join(cur))
    # çok uzun birimleri cümle sonlarından böl
    sonuc = []
    for b in birimler:
        while len(b) > AZAMI_UZUNLUK:
            kes = max(b.rfind(". ", 0, HEDEF_UZUNLUK), b.rfind("; ", 0, HEDEF_UZUNLUK))
            if kes < HEDEF_UZUNLUK // 3:
                kes = b.rfind(" ", 0, HEDEF_UZUNLUK)
            sonuc.append(b[: kes + 1].strip())
            b = b[kes + 1:].strip()
        sonuc.append(b)
    return sonuc


def baslik_al(metin):
    m = re.search(r"[;:.]", metin)
    return kisalt(metin[: m.start()] if m else metin)


def acik_yol(onceki):
    """Önceki metinde hâlâ açık olan fıkra ve bent başlığı."""
    fikralar = list(re.finditer(r"(?:^|\s)\((\d+)\)\s", onceki))
    fikra_b, alan = None, onceki
    if fikralar:
        f = fikralar[-1]
        fikra_b = f"({f.group(1)}) " + baslik_al(onceki[f.end():])
        alan = onceki[f.start():]
    bentler = list(re.finditer(r"(?:^|\s)([a-zçğıöşü])\)\s", alan))
    bent_b = None
    if bentler:
        b = bentler[-1]
        bent_b = f"{b.group(1)}) " + baslik_al(alan[b.end():])
    return fikra_b, bent_b


def parcala(madde, belge):
    birimler = birimlere_ayir(madde["satirlar"])
    gruplar, cur = [], []
    for b in birimler:
        uzunluk = len(" ".join(cur))
        if cur and uzunluk + len(b) > HEDEF_UZUNLUK:
            if uzunluk >= 400:
                gruplar.append(cur)
                cur = []
            elif uzunluk + len(b) > AZAMI_UZUNLUK:
                # elimizdeki kısa parça yalnız kalmasın: b'nin başını ona ekle
                bos = HEDEF_UZUNLUK - uzunluk
                kes = max(b.rfind(". ", 0, bos), b.rfind("; ", 0, bos))
                if kes < bos // 3:
                    kes = b.rfind(" ", 0, bos)
                cur.append(b[: kes + 1].strip())
                gruplar.append(cur)
                cur, b = [], b[kes + 1:].strip()
        cur.append(b)
    if cur:
        gruplar.append(cur)

    ref = belge["law_name"] + (f" ({belge['kisa_ref']})" if belge["kisa_ref"] else "")
    bas = madde["article_label"] + (f" – {kisalt(madde['article_title'], 90)}" if madde["article_title"] else "")
    parcalar, onceki = [], ""
    for i, g in enumerate(gruplar, start=1):
        metin = " ".join(g)
        katman = [ref, bas]
        if onceki:
            fb, bb = acik_yol(onceki)
            if FIKRA_RE.match(metin):
                pass
            elif BENT_RE.match(metin):
                if fb:
                    katman.append(fb)
            else:
                yol = " > ".join(x for x in (fb, bb) if x)
                if yol:
                    katman.append(yol)
        header = "[" + " | ".join(katman) + "]"
        parcalar.append({"part": i, "part_count": len(gruplar), "context_header": header,
                         "raw_text": metin, "text": header + "\n" + metin})
        onceki = (onceki + " " + metin).strip()
    return parcalar


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def main():
    dosyalar = sorted(PDF_DIR.glob("*.pdf"), key=lambda p: (p.stem.upper().startswith("Y_"),
                                                            int(p.stem) if p.stem.isdigit() else 0, p.stem))
    tum_parcalar, tum_maddeler, rapor = [], [], []
    for dosya in dosyalar:
        okunan = pdf_oku(dosya)
        belge = belge_bilgisi(dosya, okunan["ham_ilk"])
        maddeler, kesildi = maddelere_ayir(okunan["satirlar"])

        sayac = collections.Counter(m["article_type"] for m in maddeler)
        tekrar = [k for k, v in collections.Counter((m["article_type"], m["article_number"]) for m in maddeler).items() if v > 1]
        mulga = sum(m["mulga"] for m in maddeler)
        parca_say, en_uzun = 0, 0
        for md in maddeler:
            ozet = {k: v for k, v in md.items() if k != "satirlar"}
            ozet.update({"doc_id": belge["doc_id"], "text": " ".join(md["satirlar"])})
            tum_maddeler.append(ozet)
            if md["mulga"]:
                continue
            for p in parcala(md, belge):
                p.update({k: belge[k] for k in ("doc_id", "doc_type", "law_number", "law_name", "rg_tarih", "rg_sayi", "kaynak")})
                p.update({k: md[k] for k in ("article_type", "article_number", "article_label", "article_title",
                                             "section", "section_title", "start_page", "end_page")})
                p["chunking_method"] = "mevzuat_v2"
                tum_parcalar.append(p)
                parca_say += 1
                en_uzun = max(en_uzun, len(p["text"]))

        rapor.append(
            f"{dosya.name:30} | {belge['doc_type']:14} | sayfa {okunan['sayfa']:3} | gövde {okunan['govde_punto']}pt | "
            f"madde {sayac['madde']:3} geçici {sayac['gecici_madde']:3} ek {sayac['ek_madde']:3} cetvel {sayac['cetvel']:2} | "
            f"mülga atlandı {mulga:3} | parça {parca_say:4} | en uzun {en_uzun:5} | "
            f"kesildi s.{kesildi or '-'} | tekrar {tekrar[:5]} | {belge['law_name'][:60]} | {belge['kisa_ref']}"
        )
        print(rapor[-1], flush=True)

    for i, p in enumerate(tum_parcalar, start=1):
        p["chunk_id"] = i

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "mevzuat_chunks.json").write_text(json.dumps(tum_parcalar, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT_DIR / "mevzuat_maddeler.json").write_text(json.dumps(tum_maddeler, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT_DIR / "mevzuat_rapor.txt").write_text("\n".join(rapor) + f"\n\nToplam parça: {len(tum_parcalar)}\n", encoding="utf-8")
    print(f"\nToplam {len(dosyalar)} belge, {len(tum_parcalar)} parça yazıldı: {OUT_DIR / 'mevzuat_chunks.json'}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        PDF_DIR = Path(sys.argv[1])
    if len(sys.argv) > 2:
        OUT_DIR = Path(sys.argv[2])
    main()
