"""
Kaynak hazırlama: yapay zeka kitapları, ders notları ve makaleler
==================================================================

data/pdfs içindeki PDF'leri okur, başlıklara göre bölümlere ayırır, bölümleri
~1.200 karakterlik parçalara böler ve her parçanın başına bağlam yazar:

    [Dive into Deep Learning | 10.2 Attention Scoring and Masking > 10.2.1 Dot-Product Attention | s. 9]

Doğal birim "başlık" (bölüm/alt bölüm). Hazır parçalayıcılar (LangChain, Chonkie) başlıkları bilmediği
için başlık yapısını kendimiz çıkarıyoruz.

PDF okurken çözülen sorunlar:
  1) Kelime boşlukları: pdfplumber'ın varsayılan ayarı bu PDF'lerde boşlukları
     kaçırıyor ("Untilrecently,nearly..."). Boşluk yazı boyutuna göre
     hesaplanıyor (x_tolerance_ratio).
  2) İki sütunlu makaleler: Satır satır okununca iki sütun birbirine
     karışıyor. Sayfadaki sütun boşluğu bulunur, önce sol sütun sonra sağ
     sütun okunur. Tam genişlikteki satırlar (başlık, geniş şekil) olduğu
     gibi kalır.
  3) Çift basılmış harfler ("FFeeeedd") ayıklanır (dedupe_chars).
  4) Sayfa üst/alt bilgileri: Sayfanın üst/alt kenarında 3+ sayfada tekrar
     eden satırlar ve tek başına sayfa numaraları atılır.
  5) Gövde yazısından küçük yazılar atılır: dipnotlar, kod blokları, şekil
     içi etiketler, üst simge atıf numaraları.
  6) Yan yazılar (arXiv damgası gibi dik yazılar) atılır.
  7) "ﬁ", "ﬂ" gibi birleşik harfler normal harfe çevrilir (NFKC).
  8) Satır sonunda tireyle bölünmüş kelimeler birleştirilir ("atten- tion").

Atlanan bölümler: Kaynakça, Teşekkür, Alıştırmalar (cevapsız sorular),
İçindekiler, yazar katkıları. Makalelerde ilk sayfada "Abstract"tan önceki
yazar/kurum/e-posta satırları da atlanır.

Çalıştırma (proje klasöründe):
    python src/kaynak_hazirla.py

Çıktılar:
    data/chunks/kaynak_chunks.json   -> Qdrant'a yüklenecek parçalar
    data/chunks/kaynak_rapor.txt     -> belge başına özet (kontrol için)
    data/chunks/belgeler/            -> belge başına ara kayıt (yarıda kalırsa devam için)
"""
import collections
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

import pdfplumber

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = PROJECT_ROOT / "data" / "pdfs"
OUT_DIR = PROJECT_ROOT / "data" / "chunks"

HEDEF_UZUNLUK = 1200   # parça hedef uzunluğu (karakter)
EN_FAZLA = 1800        # bir parça bundan uzun olmaz
EN_AZ = 300            # bundan kısa bölüm bir sonrakiyle birleştirilir

# ---------------------------------------------------------------------------
# Kaynak bilgileri: dosya adı -> cevapta görünecek okunur ad
# ---------------------------------------------------------------------------
D2L = ("Dive into Deep Learning", "kitap", "Zhang, Lipton, Li, Smola", None)
JURAFSKY = ("Speech and Language Processing (Jurafsky & Martin)", "kitap", "Jurafsky, Martin", None)

KAYNAKLAR = {
    "stanford_cs229_ders_notlari": ("Stanford CS229 Ders Notları", "ders notu", "Ma, Ng", None),
    "makale_2017_transformer_google": ("Attention Is All You Need", "makale", "Google", 2017),
    "makale_2018_bert_google": ("BERT", "makale", "Google", 2018),
    "makale_2018_gpt1_openai": ("Improving Language Understanding by Generative Pre-Training (GPT-1)", "makale", "OpenAI", 2018),
    "makale_2019_gpt2_openai": ("Language Models are Unsupervised Multitask Learners (GPT-2)", "makale", "OpenAI", 2019),
    "makale_2020_gpt3_openai": ("Language Models are Few-Shot Learners (GPT-3)", "makale", "OpenAI", 2020),
    "makale_2020_olcekleme_yasalari_openai": ("Scaling Laws for Neural Language Models", "makale", "OpenAI", 2020),
    "makale_2020_rag_meta": ("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "makale", "Meta (Facebook AI)", 2020),
    "makale_2021_hizalama_asistan_anthropic": ("A General Language Assistant as a Laboratory for Alignment", "makale", "Anthropic", 2021),
    "makale_2021_lora_microsoft": ("LoRA: Low-Rank Adaptation of Large Language Models", "makale", "Microsoft", 2021),
    "makale_2022_chinchilla_deepmind": ("Training Compute-Optimal Large Language Models (Chinchilla)", "makale", "DeepMind", 2022),
    "makale_2022_constitutional_ai_anthropic": ("Constitutional AI: Harmlessness from AI Feedback", "makale", "Anthropic", 2022),
    "makale_2022_instructgpt_openai": ("Training Language Models to Follow Instructions with Human Feedback (InstructGPT)", "makale", "OpenAI", 2022),
    "makale_2022_rlhf_yardimci_zararsiz_anthropic": ("Training a Helpful and Harmless Assistant with RLHF", "makale", "Anthropic", 2022),
    "makale_2023_adim_adim_dogrulama_openai": ("Let's Verify Step by Step", "makale", "OpenAI", 2023),
    "makale_2023_gpt4_openai": ("GPT-4 Technical Report", "makale", "OpenAI", 2023),
}


# Sonradan eklenen arXiv makaleleri (src/kaynak_indir.py ile indirilir).
# Yeni makale eklemek için bu listeye bir satır eklemek yeterli, kod değişmez.
MAKALE_LISTESI = PROJECT_ROOT / "data" / "makale_listesi.json"
if MAKALE_LISTESI.exists():
    for _m in json.loads(MAKALE_LISTESI.read_text(encoding="utf-8")):
        KAYNAKLAR.setdefault(_m["dosya"], (_m["ad"], "makale", _m.get("yazar"), _m.get("yil")))


def kaynak_bilgisi(stem):
    if stem in KAYNAKLAR:
        ad, tur, yazar, yil = KAYNAKLAR[stem]
    elif stem.startswith("d2l_"):
        ad, tur, yazar, yil = D2L
    elif stem.startswith("jurafsky_"):
        ad, tur, yazar, yil = JURAFSKY
    else:  # listede olmayan yeni bir dosya: adından tahmin et
        m = re.match(r"makale_(\d{4})_(.+)", stem)
        tur = "makale" if m else "belge"
        yil = int(m.group(1)) if m else None
        ad = (m.group(2) if m else stem).replace("_", " ")
        yazar = None
    return {"doc_id": stem, "source_name": ad, "source_type": tur, "author": yazar, "year": yil,
            "language": "en", "file": stem + ".pdf"}


# ---------------------------------------------------------------------------
# 1) PDF'i satırlara çevir
# ---------------------------------------------------------------------------
CID_RE = re.compile(r"\(cid:\d+\)")
MONO_RE = re.compile(r"Mono|Inconsolata|Courier|Consol|Code|txtt|cmtt", re.I)
KALIN_RE = re.compile(r"Bold|Medi|Semibold|Black|Heavy|CMBX|\bBd\b|-Bd", re.I)


def temizle(metin):
    return unicodedata.normalize("NFKC", metin).replace("­", "")


def satirlara_ayir(kelimeler):
    """Kelimeleri yüksekliklerine göre satırlara toplar."""
    satirlar = []
    for w in sorted(kelimeler, key=lambda w: (round(w["top"]), w["x0"])):
        if satirlar and abs(satirlar[-1][0]["top"] - w["top"]) <= 2:
            satirlar[-1].append(w)
        else:
            satirlar.append([w])
    for s in satirlar:
        s.sort(key=lambda w: w["x0"])
    satirlar.sort(key=lambda s: min(w["top"] for w in s))
    return satirlar


def sutun_boslugu(satirlar, genislik):
    """İki sütunlu sayfada sütunlar arasındaki boşluğun x konumunu bulur, yoksa None."""
    uzun = [s for s in satirlar if s[-1]["x1"] - s[0]["x0"] > genislik * 0.3]
    if len(uzun) < 15:
        return None
    en_iyi, en_az = None, 1.0
    for x in range(int(genislik * 0.4), int(genislik * 0.6)):
        kesen = sum(any(w["x0"] - 4 < x < w["x1"] + 4 for w in s) for s in uzun)
        oran = kesen / len(uzun)
        if oran < en_az:
            en_iyi, en_az = x, oran
    if en_iyi is None or en_az >= 0.15:
        return None
    # boşluğun iki tarafında da yeterince satır olmalı (tek sütunlu sayfada boşluk olmaz)
    sol = sum(any(w["x1"] <= en_iyi for w in s) for s in uzun)
    sag = sum(any(w["x0"] >= en_iyi for w in s) for s in uzun)
    return en_iyi if min(sol, sag) >= 0.25 * len(uzun) else None


def satir_bilgisi(kelimeler, sayfa_no, yukseklik):
    metin = " ".join(w["text"] for w in kelimeler)
    harf = sum(len(w["text"]) for w in kelimeler)
    kalin = sum(len(w["text"]) for w in kelimeler if KALIN_RE.search(w["fontname"]))
    return {
        "text": temizle(metin).strip(),
        "size": max(w["size"] for w in kelimeler),
        "med_size": statistics.median(w["size"] for w in kelimeler),
        "bold": kalin >= 0.9 * harf,
        "mono": sum(len(w["text"]) for w in kelimeler if MONO_RE.search(w["fontname"])) >= 0.5 * harf,
        "top": min(w["top"] for w in kelimeler),
        "bottom": max(w["bottom"] for w in kelimeler),
        "page": sayfa_no,
        "kenar": min(w["top"] for w in kelimeler) < yukseklik * 0.08
        or max(w["bottom"] for w in kelimeler) > yukseklik * 0.93,
    }


def pdf_oku(yol):
    """PDF'i okuma sırasına konmuş satır listesine çevirir."""
    tum = []
    with pdfplumber.open(yol) as pdf:
        for no, sayfa in enumerate(pdf.pages, start=1):
            sayfa = sayfa.dedupe_chars().filter(
                lambda o: o.get("object_type") != "char" or o.get("upright", True))
            kelimeler = sayfa.extract_words(x_tolerance_ratio=0.15, extra_attrs=["size", "fontname"])
            if not kelimeler:
                continue
            satirlar = satirlara_ayir(kelimeler)
            x = sutun_boslugu(satirlar, sayfa.width)
            sirali = []
            if x is None:
                sirali = satirlar
            else:
                # iki sütunlu blokları önce sol sonra sağ okuyarak sırala
                blok_sol, blok_sag = [], []
                for s in satirlar:
                    tam_genislik = any(w["x0"] < x < w["x1"] for w in s)
                    if tam_genislik:
                        sirali += blok_sol + blok_sag + [s]
                        blok_sol, blok_sag = [], []
                    else:
                        sol = [w for w in s if w["x1"] <= x]
                        sag = [w for w in s if w["x0"] >= x]
                        if sol:
                            blok_sol.append(sol)
                        if sag:
                            blok_sag.append(sag)
                sirali += blok_sol + blok_sag
            for s in sirali:
                b = satir_bilgisi(s, no, sayfa.height)
                # Gömülü şekil fontlarından gelen okunamayan harfler: "(cid:181)(cid:343)..."
                # Bunlar hem çöp metin üretir hem de gövde yazı boyutunu yanıltır.
                if len("".join(CID_RE.findall(b["text"]))) > 0.3 * max(len(b["text"]), 1):
                    continue
                tum.append(b)
    return tum


# ---------------------------------------------------------------------------
# 2) Gürültüyü at
# ---------------------------------------------------------------------------
def kenar_anahtari(metin):
    return re.sub(r"[\d\s•.]+", " ", metin.lower()).strip()


def gurultu_temizle(satirlar):
    # gövde yazı boyutu: en çok kullanılan boyut (kod blokları hariç; kod çoksa yanıltır)
    govde = collections.Counter(round(s["med_size"], 1) for s in satirlar if not s["mono"]
                                for _ in range(len(s["text"]))).most_common(1)[0][0]
    kenar_sayac = collections.Counter()
    for s in satirlar:
        if s["kenar"]:
            kenar_sayac[kenar_anahtari(s["text"])] += 1
    temiz = []
    for s in satirlar:
        t = s["text"]
        if not t:
            continue
        if s["kenar"] and (re.fullmatch(r"[\divxlc\s.\-–]+", t, re.I) or kenar_sayac[kenar_anahtari(t)] >= 3
                           or "•" in t or re.match(r"(chapter|section)\s+\d", t, re.I)):
            continue                       # sayfa üst/alt bilgisi
        if s["size"] < govde * 0.85:
            continue                       # dipnot, kod, şekil etiketi, üst simge
        if re.fullmatch(r"(CHAPTER|Chapter)?\s*\d*", t):
            continue
        # şekil içinden gelen karışık harfler: "eUnsinbgeLerx..."
        bozuk = [w for w in t.split() if len(w) >= 12 and len(re.findall(r"[a-z][A-Z]", w)) >= 3]
        if bozuk and len(bozuk) * 3 >= len(t.split()):
            continue
        temiz.append(s)
    return temiz, govde


# ---------------------------------------------------------------------------
# 3) Başlıkları bul, bölümlere ayır
# ---------------------------------------------------------------------------
NUMARALI_RE = re.compile(r"^((?:\d+|[A-Z])(?:\.\d+)*)\.?\s+([A-Za-z][\w‑\-–'’:,()/&.+?! ]+\S)$")
ADLI_BASLIKLAR = re.compile(
    r"^(Abstract|Introduction|Conclusions?|Discussion|Related Work|Summary|Further Reading|"
    r"Bibliographical and Historical Notes|References|Bibliography|Acknowledge?ments?|Contents|"
    r"Exercises|Appendix|Appendices|Author Contributions|Contributions)\b", re.I)
ATLANACAK = re.compile(r"^(References|Bibliography|Acknowledge?ments?|Contents|Exercises|"
                       r"Author Contributions|Contributions|Authorship)", re.I)


def kucuk_buyuk_harf_duzelt(t):
    """Small caps başlıklar "P ROBLEM S TATEMENT" diye okunuyor -> "PROBLEM STATEMENT"."""
    return re.sub(r"\b([A-Z]) (?=[A-Z]{2,})", r"\1", t).replace(" ’ ", "’")


# Gevşek mod (yalnızca normal yolla neredeyse hiç başlık bulunamayan belgelerde):
# kalın ya da büyük yazılmamış ama numaralı başlıklar. "I. INTRODUCTION", "A. Naive RAG", "3.1 Pretraining data"
ROMEN_RE = re.compile(r"^([IVX]{1,4})\.\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
HARF_RE = re.compile(r"^([A-H])\.\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
SAYI_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
# Satır içi başlık: "2.2.1 Pre-training. Pre-training is widely ..." / "Abstract —Large language models ..."
SATIR_ICI_RE = re.compile(r"^(.{3,70}?[A-Za-z)])(?:\.\s+|\s*[—–:]\s*)(?=[A-Z(])(.{15,})$")


def satir_ici_ayir(t, numarali):
    """Başlık + aynı satırda devam eden gövde metni -> (başlık, kalan). Değilse (t, "")."""
    m = SATIR_ICI_RE.match(t)
    if not m:
        return t, ""
    bas = m.group(1)
    if numarali and not NUMARALI_RE.match(bas):
        return t, ""
    if not numarali and not ADLI_BASLIKLAR.fullmatch(bas.strip()):
        return t, ""
    return bas.strip(), m.group(2).strip()


def baslik_mi(s, govde, ek_izin=True, gevsek=False):
    t = kucuk_buyuk_harf_duzelt(s["text"])
    t = re.sub(r"^(\d+(?:\.\d+)*)\s*\|\s*", r"\1 ", t)   # "2.1 | Practicality" -> "2.1 Practicality"
    if len(t) < 3 or re.search(r"\(\d+(\.\d+)?\)$", t):
        return None
    # "Abstract —Large ..." / "2.2.1 Pre-training. Pre-training is ..." : başlık ile metni ayır
    kalan = ""
    if ADLI_BASLIKLAR.match(t) or re.match(r"^(?:\d+|[A-Z])(?:\.\d+)*\.?\s+[A-Z]", t):
        bas, kalan = satir_ici_ayir(t, not ADLI_BASLIKLAR.match(t))
        if kalan and (s["bold"] or s["size"] >= govde * 1.12 or ADLI_BASLIKLAR.fullmatch(bas)
                      or re.match(r"^\d+(\.\d+)+\s", bas)):
            sonuc = baslik_mi({**s, "text": bas, "bold": True}, govde, ek_izin, gevsek)
            if sonuc:
                sonuc["kalan"] = kalan
                return sonuc
        kalan = ""
    if len(t) > 110:
        return None
    if gevsek and re.match(r"^\d+\.\d+(\.\d+)*\s+[A-Z][^.]{2,70}\.$", t):
        t = t[:-1]    # "2.1.3 Language variation and multilinguality." (nokta ile biten satır başlığı)
    if gevsek and len(t) <= 80 and not t.endswith((".", ",", ";")) and s["med_size"] >= govde * 0.95:
        ad = re.sub(r"^(?:\d+|[IVX]+)\.?\s+", "", t)
        if len(ad) < 40 and ADLI_BASLIKLAR.fullmatch(ad.title() if ad.isupper() else ad):
            return {"level": 1, "number": "", "title": ad.title() if ad.isupper() else ad}
        for desen, seviye in ((ROMEN_RE, 1), (HARF_RE, 2), (SAYI_RE, None)):
            m = desen.match(t)
            if m and re.search(r"[A-Za-z]{3}", m.group(2)):
                no = m.group(1)
                return {"level": seviye or no.count(".") + 1, "number": no if seviye is None else "",
                        "title": m.group(2) if seviye is None else f"{no}. {m.group(2)}"}
    # max boyut: small caps başlıklarda harflerin çoğu küçük yazılıyor
    vurgulu = s["bold"] or s["size"] >= govde * 1.12
    if not vurgulu:
        return None
    if s["med_size"] >= govde * 1.6:
        return {"level": 0, "number": "", "title": t}
    m = NUMARALI_RE.match(t)
    if m and re.search(r"[A-Za-z]{3}", m.group(2)) and not t.endswith("."):
        no = m.group(1)
        # "A Details" gibi harfli başlıklar sadece ekler (appendix) kısmında olur;
        # yoksa "A Harmless but..." gibi kalın paragraf başları başlık sanılır
        if re.fullmatch(r"[A-Z]", no) and not ek_izin:
            return None
        return {"level": no.count(".") + 1, "number": no, "title": m.group(2)}
    if ADLI_BASLIKLAR.match(t) and len(t) < 60:
        return {"level": 1, "number": "", "title": t}
    # numarasız ama belirgin büyük kalın başlık (d2l giriş bölümü gibi)
    if s["bold"] and s["med_size"] >= govde * 1.3 and len(t) < 80 and re.search(r"[A-Za-z]{3}", t):
        return {"level": 1, "number": "", "title": t}
    return None


def bolumlere_ayir(satirlar, govde, tur, gevsek=False):
    # İçindekiler sayfaları: sonu sayfa numarasıyla biten çok sayıda başlık
    sayfa_baslik = collections.Counter(s["page"] for s in satirlar
                                       if baslik_mi(s, govde) and re.search(r"\s\d+$", s["text"]))
    icindekiler = {p for p, n in sayfa_baslik.items() if n >= 5}

    bolumler, yol, mevcut, atla, atlanan = [], [], None, False, collections.Counter()
    abstract_goruldu = tur != "makale"
    ek_izin = False                     # kaynakça/ekler başlayınca harfli başlıklara izin ver
    for s in satirlar:
        if s["page"] in icindekiler:
            atlanan["içindekiler"] += 1
            continue
        b = baslik_mi(s, govde, ek_izin, gevsek)
        if b and re.match(r"(References|Bibliography|Appendix|Appendices)", b["title"], re.I):
            ek_izin = True
        # iki satıra taşan başlık: bir önceki başlığın devamıysa ona ekle
        if (mevcut and not mevcut["satirlar"] and mevcut.get("satir") and not b
                and s["page"] == mevcut["satir"]["page"] and s["bold"] == mevcut["satir"]["bold"]
                and abs(s["med_size"] - mevcut["satir"]["med_size"]) < 0.3
                and 0 < s["top"] - mevcut["satir"]["bottom"] < s["size"] and len(s["text"]) < 80
                and not mevcut.get("kalanli") and len(mevcut["title"]) < 90
                and (s["bold"] or s["med_size"] >= govde * 1.12)):
            mevcut["title"] += " " + s["text"]
            yol[-1] = (yol[-1][0], yol[-1][1] + " " + s["text"], yol[-1][2])
            mevcut["path"] = yol_metni(yol)
            mevcut["satir"] = s
            continue
        if not abstract_goruldu:
            if b and (b["title"].lower().startswith(("abstract", "introduction")) or b.get("number") == "1") \
                    or s["page"] > 1:
                abstract_goruldu = True
            else:
                continue                    # makalenin ilk sayfasında yazar/kurum satırları
        if b:
            if b["level"] == 0:
                # büyük yazılı bölüm adı: "Chapter 10" + "Attention" gibi bölünmüşse birleştir
                if mevcut and mevcut["level"] == 0 and not mevcut["satirlar"]:
                    mevcut["title"] = (mevcut["title"] + " " + b["title"]).strip()
                    yol = [(0, mevcut["title"], "")]
                    mevcut["path"] = yol_metni(yol)
                    continue
                yol = [(0, b["title"], "")]
            else:
                no = b["number"]
                # 18.3.5 başlığı 18.2'nin altına girmesin: üst başlığın numarası ön ek olmalı
                yol = [p for p in yol if p[0] < b["level"] and
                       (p[0] == 0 or not no or not p[2] or no.startswith(p[2] + "."))]
                yol.append((b["level"], f"{no} {b['title']}".strip(), no))
            atla = bool(ATLANACAK.match(b["title"]))
            if atla:
                atlanan[b["title"].split()[0].lower()] += 1
            mevcut = {"level": b["level"], "title": b["title"], "path": yol_metni(yol),
                      "satirlar": [], "atla": atla, "satir": s, "kalanli": bool(b.get("kalan"))}
            if b.get("kalan") and not atla:
                mevcut["satirlar"].append({**s, "text": b["kalan"]})   # başlıkla aynı satırdaki metin
            bolumler.append(mevcut)
            continue
        if atla:
            continue
        if mevcut is None:
            mevcut = {"level": 1, "title": "", "path": "", "satirlar": [], "atla": False}
            bolumler.append(mevcut)
        mevcut["satirlar"].append(s)
    return [b for b in bolumler if not b["atla"] and b["satirlar"]], atlanan, len(icindekiler)


def yol_metni(yol):
    parcalar = [p[1] for p in yol]
    # yol çok uzarsa ilk ve son iki başlığı tut
    if len(parcalar) > 3:
        parcalar = [parcalar[0], "…"] + parcalar[-2:]
    return " > ".join(parcalar)


# ---------------------------------------------------------------------------
# 4) Bölümleri parçalara böl
# ---------------------------------------------------------------------------
def satirlari_birlestir(satirlar):
    metin = ""
    for s in satirlar:
        t = s["text"]
        if metin.endswith("-") and t[:1].islower():
            onceki = metin.rsplit(" ", 1)[-1]
            metin = metin[:-1] + t if onceki.count("-") == 1 else metin + t
        else:
            metin += (" " if metin else "") + t
    return re.sub(r"\s+", " ", metin).strip()


CUMLE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"“])")


def bol(metin):
    """Metni cümle sınırlarından ~HEDEF_UZUNLUK'luk parçalara böler."""
    if len(metin) <= EN_FAZLA:
        return [metin]
    parcalar, cur = [], ""
    for c in CUMLE_RE.split(metin):
        while len(c) > EN_FAZLA:          # çok uzun "cümle" (formül, tablo): boşluktan kes
            kes = c.rfind(" ", 0, HEDEF_UZUNLUK) or HEDEF_UZUNLUK
            if cur:
                parcalar.append(cur)
                cur = ""
            parcalar.append(c[:kes].strip())
            c = c[kes:].strip()
        if cur and len(cur) + len(c) + 1 > HEDEF_UZUNLUK:
            parcalar.append(cur)
            cur = c
        else:
            cur = (cur + " " + c).strip()
    if cur:
        if parcalar and len(cur) < EN_AZ and len(parcalar[-1]) + len(cur) < EN_FAZLA:
            parcalar[-1] += " " + cur
        else:
            parcalar.append(cur)
    return parcalar


def parcala(belge, bolumler):
    # kısa bölümleri bir sonrakine kat (aynı ana bölüm içindeyse)
    birimler, bekleyen = [], None
    for b in bolumler:
        metin = satirlari_birlestir(b["satirlar"])
        birim = {"path": b["path"], "page_start": b["satirlar"][0]["page"],
                 "page_end": b["satirlar"][-1]["page"], "text": metin}
        if bekleyen and bekleyen["path"].split(" > ")[0] == birim["path"].split(" > ")[0]:
            baslik = bekleyen["path"].split(" > ")[-1]
            birim["text"] = f"{baslik}: {bekleyen['text']} {birim['text']}" if baslik else bekleyen["text"] + " " + birim["text"]
            birim["page_start"] = bekleyen["page_start"]
        elif bekleyen:
            birimler.append(bekleyen)
        bekleyen = None
        if len(birim["text"]) < EN_AZ:
            bekleyen = birim
        else:
            birimler.append(birim)
    if bekleyen:
        birimler.append(bekleyen)

    parcalar = []
    for bolum_no, birim in enumerate(birimler):
        gruplar = bol(birim["text"])
        for i, g in enumerate(gruplar, start=1):
            sayfa = (f"s. {birim['page_start']}" if birim["page_start"] == birim["page_end"]
                     else f"s. {birim['page_start']}-{birim['page_end']}")
            katman = [belge["source_name"]] + ([birim["path"]] if birim["path"] else []) + [sayfa]
            header = "[" + " | ".join(katman) + "]"
            parcalar.append({**belge, "section": birim["path"], "section_id": f"{belge['doc_id']}#{bolum_no}",
                             "page_start": birim["page_start"], "page_end": birim["page_end"],
                             "part": i, "part_count": len(gruplar), "context_header": header,
                             "raw_text": g, "text": header + "\n" + g,
                             "chunking_method": "kaynak_v1"})
    return parcalar


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def belge_isle(dosya):
    belge = kaynak_bilgisi(dosya.stem)
    satirlar = pdf_oku(dosya)
    temiz, govde = gurultu_temizle(satirlar)
    bolumler, atlanan, toc = bolumlere_ayir(temiz, govde, belge["source_type"])
    # Başlıkları kalın/büyük yazılmamış belgeler (IEEE, ACM bazı şablonlar) tek bölüm çıkıyor:
    # numaralı başlıkları yazı stiline bakmadan da tanıyarak bir kez daha dene.
    sayfa_sayisi = len({s["page"] for s in temiz})
    if sayfa_sayisi >= 5 and len(bolumler) <= max(3, sayfa_sayisi // 8):
        yeni = bolumlere_ayir(temiz, govde, belge["source_type"], gevsek=True)
        if len(yeni[0]) > len(bolumler):
            bolumler, atlanan, toc = yeni
    parcalar = parcala(belge, bolumler)
    uz = [len(p["raw_text"]) for p in parcalar] or [0]
    ozet = (f"{dosya.name}: {len(parcalar)} parça, {len(bolumler)} bölüm, "
            f"ort {int(statistics.mean(uz))} / en uzun {max(uz)} kr, gövde yazı {govde}, "
            f"atılan satır {len(satirlar) - len(temiz)}/{len(satirlar)}, "
            f"atlanan bölümler {dict(atlanan) or '-'}")
    return {"parcalar": parcalar, "rapor": [ozet] + ["    " + b["path"] for b in bolumler]}


def main(secili=None):
    """Her belge ayrı işlenip data/chunks/belgeler/ altına kaydedilir. PDF ve bu
    dosya değişmediyse belge tekrar işlenmez (uzun işlem yarıda kalırsa kaldığı
    yerden devam eder). Sonunda hepsi kaynak_chunks.json'da birleştirilir."""
    ara = OUT_DIR / "belgeler"
    ara.mkdir(parents=True, exist_ok=True)
    kod_zamani = Path(__file__).stat().st_mtime
    dosyalar = sorted(PDF_DIR.glob("*.pdf"))
    if secili:
        dosyalar = [d for d in dosyalar if any(s in d.stem for s in secili)]
    tum, rapor = [], []
    for dosya in dosyalar:
        kayit = ara / (dosya.stem + ".json")
        if kayit.exists() and kayit.stat().st_mtime > max(dosya.stat().st_mtime, kod_zamani):
            sonuc = json.loads(kayit.read_text(encoding="utf-8"))
        else:
            sonuc = belge_isle(dosya)
            kayit.write_text(json.dumps(sonuc, ensure_ascii=False), encoding="utf-8")
        print(sonuc["rapor"][0], flush=True)
        tum += sonuc["parcalar"]
        rapor += sonuc["rapor"]
    for i, p in enumerate(tum):
        p["chunk_id"] = i
    ad = "kaynak_chunks.json" if not secili else "kaynak_chunks_deneme.json"
    (OUT_DIR / ad).write_text(json.dumps(tum, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT_DIR / ad.replace("chunks", "rapor").replace(".json", ".txt")).write_text("\n".join(rapor), encoding="utf-8")
    print(f"\nToplam {len(dosyalar)} belge, {len(tum)} parça yazıldı: {OUT_DIR / ad}")
    if not secili:
        kitaplik_yaz(tum)


def kitaplik_yaz(parcalar):
    """Sitedeki kaynak kitaplığının okuduğu static/kaynaklar.json'u parçalardan üretir
    (app.py'deki kaynak_listesi() ile aynı biçim). Yeni PDF eklenince kitaplık da güncellenir."""
    belgeler = {}
    for c in parcalar:
        b = belgeler.setdefault(c["doc_id"], {
            "doc_id": c["doc_id"], "ad": c.get("source_name"), "tur": c.get("source_type"),
            "yazar": c.get("author"), "yil": c.get("year"), "dosya": c.get("file"),
            "sayfa": 0, "bolum": None})
        b["sayfa"] = max(b["sayfa"], c.get("page_end") or c.get("page_start") or 0)
        ust = str(c.get("section") or "").split(" > ")[0].strip()
        if ust and b["bolum"] is None and b["tur"] != "makale":
            b["bolum"] = ust   # kitap bölümlerinde belgenin ilk başlığı = bölüm adı
    sira = {"kitap": 0, "ders notu": 1, "makale": 2}
    liste = sorted(belgeler.values(), key=lambda b: (sira.get(b["tur"], 3), b["yil"] or 0, b["doc_id"]))
    hedef = PROJECT_ROOT / "static" / "kaynaklar.json"
    hedef.write_text(json.dumps(liste, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Site kitaplığı güncellendi: {hedef} ({len(liste)} kaynak)")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
