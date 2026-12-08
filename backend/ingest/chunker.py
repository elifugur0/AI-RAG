"""
Step 2 of ingest (chunker): yapay zeka kitapları, ders notları ve makaleler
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
    python backend/ingest/chunker.py

Çıktılar:
    data/chunks/chunks.json     -> Qdrant'a ve BM25'e giden parçalar
    data/chunks/report.txt      -> belge başına özet (kontrol için)
    data/chunks/parsed/         -> belge başına ara kayıt (yarıda kalırsa devam için)
    frontend/static/sources.json -> sitedeki kaynak kitaplığının listesi
"""
import collections
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parents[2]
PDF_DIR = ROOT / "data" / "pdfs"
OUT_DIR = ROOT / "data" / "chunks"
LIBRARY_FILE = ROOT / "frontend" / "static" / "sources.json"

TARGET_LENGTH = 1200   # parça hedef uzunluğu (karakter)
MAX_LENGTH = 1800        # bir parça bundan uzun olmaz
MIN_LENGTH = 300            # bundan kısa bölüm bir sonrakiyle birleştirilir

# ---------------------------------------------------------------------------
# Kaynak bilgileri: dosya adı -> cevapta görünecek okunur ad
# ---------------------------------------------------------------------------
D2L = ("Dive into Deep Learning", "kitap", "Zhang, Lipton, Li, Smola", None)
JURAFSKY = ("Speech and Language Processing (Jurafsky & Martin)", "kitap", "Jurafsky, Martin", None)

SOURCES = {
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


# Sonradan eklenen arXiv makaleleri (backend/ingest/download.py ile indirilir).
# Yeni makale eklemek için data/papers.json'a bir satır eklemek yeterli, kod değişmez.
PAPER_LIST = ROOT / "data" / "papers.json"
if PAPER_LIST.exists():
    for _p in json.loads(PAPER_LIST.read_text(encoding="utf-8")):
        SOURCES.setdefault(_p["file"], (_p["title"], "makale", _p.get("author"), _p.get("year")))


def source_info(stem):
    if stem in SOURCES:
        doc_name, kind, author, year = SOURCES[stem]
    elif stem.startswith("d2l_"):
        doc_name, kind, author, year = D2L
    elif stem.startswith("jurafsky_"):
        doc_name, kind, author, year = JURAFSKY
    else:  # listede olmayan yeni bir dosya: adından tahmin et
        m = re.match(r"makale_(\d{4})_(.+)", stem)
        kind = "makale" if m else "belge"
        year = int(m.group(1)) if m else None
        doc_name = (m.group(2) if m else stem).replace("_", " ")
        author = None
    return {"doc_id": stem, "source_name": doc_name, "source_type": kind, "author": author, "year": year,
            "language": "en", "file": stem + ".pdf"}


# ---------------------------------------------------------------------------
# 1) PDF'i satırlara çevir
# ---------------------------------------------------------------------------
CID_RE = re.compile(r"\(cid:\d+\)")
MONO_RE = re.compile(r"Mono|Inconsolata|Courier|Consol|Code|txtt|cmtt", re.I)
BOLD_RE = re.compile(r"Bold|Medi|Semibold|Black|Heavy|CMBX|\bBd\b|-Bd", re.I)


def clean_text(content):
    return unicodedata.normalize("NFKC", content).replace("­", "")


def group_lines(words):
    """Kelimeleri yüksekliklerine göre satırlara toplar."""
    lines = []
    for w in sorted(words, key=lambda w: (round(w["top"]), w["x0"])):
        if lines and abs(lines[-1][0]["top"] - w["top"]) <= 2:
            lines[-1].append(w)
        else:
            lines.append([w])
    for s in lines:
        s.sort(key=lambda w: w["x0"])
    lines.sort(key=lambda s: min(w["top"] for w in s))
    return lines


def column_gap(lines, page_width):
    """İki sütunlu sayfada sütunlar arasındaki boşluğun x konumunu bulur, yoksa None."""
    long_lines = [s for s in lines if s[-1]["x1"] - s[0]["x0"] > page_width * 0.3]
    if len(long_lines) < 15:
        return None
    best, at_least = None, 1.0
    for x in range(int(page_width * 0.4), int(page_width * 0.6)):
        crossing = sum(any(w["x0"] - 4 < x < w["x1"] + 4 for w in s) for s in long_lines)
        rate = crossing / len(long_lines)
        if rate < at_least:
            best, at_least = x, rate
    if best is None or at_least >= 0.15:
        return None
    # boşluğun iki tarafında da yeterince satır olmalı (tek sütunlu sayfada boşluk olmaz)
    left = sum(any(w["x1"] <= best for w in s) for s in long_lines)
    right = sum(any(w["x0"] >= best for w in s) for s in long_lines)
    return best if min(left, right) >= 0.25 * len(long_lines) else None


def line_info(words, page_no, page_height):
    content = " ".join(w["text"] for w in words)
    chars = sum(len(w["text"]) for w in words)
    bold = sum(len(w["text"]) for w in words if BOLD_RE.search(w["fontname"]))
    return {
        "text": clean_text(content).strip(),
        "size": max(w["size"] for w in words),
        "med_size": statistics.median(w["size"] for w in words),
        "bold": bold >= 0.9 * chars,
        "mono": sum(len(w["text"]) for w in words if MONO_RE.search(w["fontname"])) >= 0.5 * chars,
        "top": min(w["top"] for w in words),
        "bottom": max(w["bottom"] for w in words),
        "page": page_no,
        "kenar": min(w["top"] for w in words) < page_height * 0.08
        or max(w["bottom"] for w in words) > page_height * 0.93,
    }


def read_pdf(heading_path):
    """PDF'i okuma sırasına konmuş satır listesine çevirir."""
    all_items = []
    with pdfplumber.open(heading_path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            page = page.dedupe_chars().filter(
                lambda o: o.get("object_type") != "char" or o.get("upright", True))
            words = page.extract_words(x_tolerance_ratio=0.15, extra_attrs=["size", "fontname"])
            if not words:
                continue
            lines = group_lines(words)
            x = column_gap(lines, page.width)
            ordered = []
            if x is None:
                ordered = lines
            else:
                # iki sütunlu blokları önce sol sonra sağ okuyarak sırala
                left_block, right_block = [], []
                for s in lines:
                    full_width = any(w["x0"] < x < w["x1"] for w in s)
                    if full_width:
                        ordered += left_block + right_block + [s]
                        left_block, right_block = [], []
                    else:
                        left = [w for w in s if w["x1"] <= x]
                        right = [w for w in s if w["x0"] >= x]
                        if left:
                            left_block.append(left)
                        if right:
                            right_block.append(right)
                ordered += left_block + right_block
            for s in ordered:
                b = line_info(s, number, page.height)
                # Gömülü şekil fontlarından gelen okunamayan harfler: "(cid:181)(cid:343)..."
                # Bunlar hem çöp metin üretir hem de gövde yazı boyutunu yanıltır.
                if len("".join(CID_RE.findall(b["text"]))) > 0.3 * max(len(b["text"]), 1):
                    continue
                all_items.append(b)
    return all_items


# ---------------------------------------------------------------------------
# 2) Gürültüyü at
# ---------------------------------------------------------------------------
def margin_key(content):
    return re.sub(r"[\d\s•.]+", " ", content.lower()).strip()


def remove_noise(lines):
    # gövde yazı boyutu: en çok kullanılan boyut (kod blokları hariç; kod çoksa yanıltır)
    body_size = collections.Counter(round(s["med_size"], 1) for s in lines if not s["mono"]
                                for _ in range(len(s["text"]))).most_common(1)[0][0]
    margin_counts = collections.Counter()
    for s in lines:
        if s["kenar"]:
            margin_counts[margin_key(s["text"])] += 1
    clean_lines = []
    for s in lines:
        t = s["text"]
        if not t:
            continue
        if s["kenar"] and (re.fullmatch(r"[\divxlc\s.\-–]+", t, re.I) or margin_counts[margin_key(t)] >= 3
                           or "•" in t or re.match(r"(chapter|section)\s+\d", t, re.I)):
            continue                       # sayfa üst/alt bilgisi
        if s["size"] < body_size * 0.85:
            continue                       # dipnot, kod, şekil etiketi, üst simge
        if re.fullmatch(r"(CHAPTER|Chapter)?\s*\d*", t):
            continue
        # şekil içinden gelen karışık harfler: "eUnsinbgeLerx..."
        broken = [w for w in t.split() if len(w) >= 12 and len(re.findall(r"[a-z][A-Z]", w)) >= 3]
        if broken and len(broken) * 3 >= len(t.split()):
            continue
        clean_lines.append(s)
    return clean_lines, body_size


# ---------------------------------------------------------------------------
# 3) Başlıkları bul, bölümlere ayır
# ---------------------------------------------------------------------------
NUMBERED_RE = re.compile(r"^((?:\d+|[A-Z])(?:\.\d+)*)\.?\s+([A-Za-z][\w‑\-–'’:,()/&.+?! ]+\S)$")
NAMED_HEADINGS = re.compile(
    r"^(Abstract|Introduction|Conclusions?|Discussion|Related Work|Summary|Further Reading|"
    r"Bibliographical and Historical Notes|References|Bibliography|Acknowledge?ments?|Contents|"
    r"Exercises|Appendix|Appendices|Author Contributions|Contributions)\b", re.I)
SKIPPED_SECTIONS = re.compile(r"^(References|Bibliography|Acknowledge?ments?|Contents|Exercises|"
                       r"Author Contributions|Contributions|Authorship)", re.I)


def fix_small_caps(t):
    """Small caps başlıklar "P ROBLEM S TATEMENT" diye okunuyor -> "PROBLEM STATEMENT"."""
    return re.sub(r"\b([A-Z]) (?=[A-Z]{2,})", r"\1", t).replace(" ’ ", "’")


# Gevşek mod (yalnızca normal yolla neredeyse hiç başlık bulunamayan belgelerde):
# kalın ya da büyük yazılmamış ama numaralı başlıklar. "I. INTRODUCTION", "A. Naive RAG", "3.1 Pretraining data"
ROMAN_RE = re.compile(r"^([IVX]{1,4})\.\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
LETTER_RE = re.compile(r"^([A-H])\.\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
NUMBER_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
# Satır içi başlık: "2.2.1 Pre-training. Pre-training is widely ..." / "Abstract —Large language models ..."
RUN_IN_RE = re.compile(r"^(.{3,70}?[A-Za-z)])(?:\.\s+|\s*[—–:]\s*)(?=[A-Z(])(.{15,})$")


def split_run_in(t, numbered):
    """Başlık + aynı satırda devam eden gövde metni -> (başlık, kalan). Değilse (t, "")."""
    m = RUN_IN_RE.match(t)
    if not m:
        return t, ""
    first = m.group(1)
    if numbered and not NUMBERED_RE.match(first):
        return t, ""
    if not numbered and not NAMED_HEADINGS.fullmatch(first.strip()):
        return t, ""
    return first.strip(), m.group(2).strip()


def heading_info(s, body_size, allow_appendix=True, relaxed=False):
    t = fix_small_caps(s["text"])
    t = re.sub(r"^(\d+(?:\.\d+)*)\s*\|\s*", r"\1 ", t)   # "2.1 | Practicality" -> "2.1 Practicality"
    if len(t) < 3 or re.search(r"\(\d+(\.\d+)?\)$", t):
        return None
    # "Abstract —Large ..." / "2.2.1 Pre-training. Pre-training is ..." : başlık ile metni ayır
    rest = ""
    if NAMED_HEADINGS.match(t) or re.match(r"^(?:\d+|[A-Z])(?:\.\d+)*\.?\s+[A-Z]", t):
        first, rest = split_run_in(t, not NAMED_HEADINGS.match(t))
        if rest and (s["bold"] or s["size"] >= body_size * 1.12 or NAMED_HEADINGS.fullmatch(first)
                      or re.match(r"^\d+(\.\d+)+\s", first)):
            parsed = heading_info({**s, "text": first, "bold": True}, body_size, allow_appendix, relaxed)
            if parsed:
                parsed["kalan"] = rest
                return parsed
        rest = ""
    if len(t) > 110:
        return None
    if relaxed and re.match(r"^\d+\.\d+(\.\d+)*\s+[A-Z][^.]{2,70}\.$", t):
        t = t[:-1]    # "2.1.3 Language variation and multilinguality." (nokta ile biten satır başlığı)
    if relaxed and len(t) <= 80 and not t.endswith((".", ",", ";")) and s["med_size"] >= body_size * 0.95:
        doc_name = re.sub(r"^(?:\d+|[IVX]+)\.?\s+", "", t)
        if len(doc_name) < 40 and NAMED_HEADINGS.fullmatch(doc_name.title() if doc_name.isupper() else doc_name):
            return {"level": 1, "number": "", "title": doc_name.title() if doc_name.isupper() else doc_name}
        for pattern, level in ((ROMAN_RE, 1), (LETTER_RE, 2), (NUMBER_RE, None)):
            m = pattern.match(t)
            if m and re.search(r"[A-Za-z]{3}", m.group(2)):
                number = m.group(1)
                return {"level": level or number.count(".") + 1, "number": number if level is None else "",
                        "title": m.group(2) if level is None else f"{number}. {m.group(2)}"}
    # max boyut: small caps başlıklarda harflerin çoğu küçük yazılıyor
    highlighted = s["bold"] or s["size"] >= body_size * 1.12
    if not highlighted:
        return None
    if s["med_size"] >= body_size * 1.6:
        return {"level": 0, "number": "", "title": t}
    m = NUMBERED_RE.match(t)
    if m and re.search(r"[A-Za-z]{3}", m.group(2)) and not t.endswith("."):
        number = m.group(1)
        # "A Details" gibi harfli başlıklar sadece ekler (appendix) kısmında olur;
        # yoksa "A Harmless but..." gibi kalın paragraf başları başlık sanılır
        if re.fullmatch(r"[A-Z]", number) and not allow_appendix:
            return None
        return {"level": number.count(".") + 1, "number": number, "title": m.group(2)}
    if NAMED_HEADINGS.match(t) and len(t) < 60:
        return {"level": 1, "number": "", "title": t}
    # numarasız ama belirgin büyük kalın başlık (d2l giriş bölümü gibi)
    if s["bold"] and s["med_size"] >= body_size * 1.3 and len(t) < 80 and re.search(r"[A-Za-z]{3}", t):
        return {"level": 1, "number": "", "title": t}
    return None


def split_sections(lines, body_size, kind, relaxed=False):
    # İçindekiler sayfaları: sonu sayfa numarasıyla biten çok sayıda başlık
    page_heading_counts = collections.Counter(s["page"] for s in lines
                                       if heading_info(s, body_size) and re.search(r"\s\d+$", s["text"]))
    toc_pages = {p for p, n in page_heading_counts.items() if n >= 5}

    sections, heading_path, current, skip, skipped = [], [], None, False, collections.Counter()
    abstract_seen = kind != "makale"
    allow_appendix = False                     # kaynakça/ekler başlayınca harfli başlıklara izin ver
    for s in lines:
        if s["page"] in toc_pages:
            skipped["içindekiler"] += 1
            continue
        b = heading_info(s, body_size, allow_appendix, relaxed)
        if b and re.match(r"(References|Bibliography|Appendix|Appendices)", b["title"], re.I):
            allow_appendix = True
        # iki satıra taşan başlık: bir önceki başlığın devamıysa ona ekle
        if (current and not current["satirlar"] and current.get("satir") and not b
                and s["page"] == current["satir"]["page"] and s["bold"] == current["satir"]["bold"]
                and abs(s["med_size"] - current["satir"]["med_size"]) < 0.3
                and 0 < s["top"] - current["satir"]["bottom"] < s["size"] and len(s["text"]) < 80
                and not current.get("kalanli") and len(current["title"]) < 90
                and (s["bold"] or s["med_size"] >= body_size * 1.12)):
            current["title"] += " " + s["text"]
            heading_path[-1] = (heading_path[-1][0], heading_path[-1][1] + " " + s["text"], heading_path[-1][2])
            current["path"] = path_text(heading_path)
            current["satir"] = s
            continue
        if not abstract_seen:
            if b and (b["title"].lower().startswith(("abstract", "introduction")) or b.get("number") == "1") \
                    or s["page"] > 1:
                abstract_seen = True
            else:
                continue                    # makalenin ilk sayfasında yazar/kurum satırları
        if b:
            if b["level"] == 0:
                # büyük yazılı bölüm adı: "Chapter 10" + "Attention" gibi bölünmüşse birleştir
                if current and current["level"] == 0 and not current["satirlar"]:
                    current["title"] = (current["title"] + " " + b["title"]).strip()
                    heading_path = [(0, current["title"], "")]
                    current["path"] = path_text(heading_path)
                    continue
                heading_path = [(0, b["title"], "")]
            else:
                number = b["number"]
                # 18.3.5 başlığı 18.2'nin altına girmesin: üst başlığın numarası ön ek olmalı
                heading_path = [p for p in heading_path if p[0] < b["level"] and
                       (p[0] == 0 or not number or not p[2] or number.startswith(p[2] + "."))]
                heading_path.append((b["level"], f"{number} {b['title']}".strip(), number))
            skip = bool(SKIPPED_SECTIONS.match(b["title"]))
            if skip:
                skipped[b["title"].split()[0].lower()] += 1
            current = {"level": b["level"], "title": b["title"], "path": path_text(heading_path),
                      "satirlar": [], "atla": skip, "satir": s, "kalanli": bool(b.get("kalan"))}
            if b.get("kalan") and not skip:
                current["satirlar"].append({**s, "text": b["kalan"]})   # başlıkla aynı satırdaki metin
            sections.append(current)
            continue
        if skip:
            continue
        if current is None:
            current = {"level": 1, "title": "", "path": "", "satirlar": [], "atla": False}
            sections.append(current)
        current["satirlar"].append(s)
    return [b for b in sections if not b["atla"] and b["satirlar"]], skipped, len(toc_pages)


def path_text(heading_path):
    pieces = [p[1] for p in heading_path]
    # yol çok uzarsa ilk ve son iki başlığı tut
    if len(pieces) > 3:
        pieces = [pieces[0], "…"] + pieces[-2:]
    return " > ".join(pieces)


# ---------------------------------------------------------------------------
# 4) Bölümleri parçalara böl
# ---------------------------------------------------------------------------
def join_lines(lines):
    content = ""
    for s in lines:
        t = s["text"]
        if content.endswith("-") and t[:1].islower():
            previous = content.rsplit(" ", 1)[-1]
            content = content[:-1] + t if previous.count("-") == 1 else content + t
        else:
            content += (" " if content else "") + t
    return re.sub(r"\s+", " ", content).strip()


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"“])")


def split_text(content):
    """Metni cümle sınırlarından ~HEDEF_UZUNLUK'luk parçalara böler."""
    if len(content) <= MAX_LENGTH:
        return [content]
    pieces, cur = [], ""
    for c in SENTENCE_RE.split(content):
        while len(c) > MAX_LENGTH:          # çok uzun "cümle" (formül, tablo): boşluktan kes
            cut = c.rfind(" ", 0, TARGET_LENGTH) or TARGET_LENGTH
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(c[:cut].strip())
            c = c[cut:].strip()
        if cur and len(cur) + len(c) + 1 > TARGET_LENGTH:
            pieces.append(cur)
            cur = c
        else:
            cur = (cur + " " + c).strip()
    if cur:
        if pieces and len(cur) < MIN_LENGTH and len(pieces[-1]) + len(cur) < MAX_LENGTH:
            pieces[-1] += " " + cur
        else:
            pieces.append(cur)
    return pieces


def make_chunks(doc, sections):
    # kısa bölümleri bir sonrakine kat (aynı ana bölüm içindeyse)
    units, pending = [], None
    for b in sections:
        content = join_lines(b["satirlar"])
        unit = {"path": b["path"], "page_start": b["satirlar"][0]["page"],
                 "page_end": b["satirlar"][-1]["page"], "text": content}
        if pending and pending["path"].split(" > ")[0] == unit["path"].split(" > ")[0]:
            heading = pending["path"].split(" > ")[-1]
            unit["text"] = f"{heading}: {pending['text']} {unit['text']}" if heading else pending["text"] + " " + unit["text"]
            unit["page_start"] = pending["page_start"]
        elif pending:
            units.append(pending)
        pending = None
        if len(unit["text"]) < MIN_LENGTH:
            pending = unit
        else:
            units.append(unit)
    if pending:
        units.append(pending)

    pieces = []
    for section_no, unit in enumerate(units):
        groups = split_text(unit["text"])
        for i, g in enumerate(groups, start=1):
            page = (f"s. {unit['page_start']}" if unit["page_start"] == unit["page_end"]
                     else f"s. {unit['page_start']}-{unit['page_end']}")
            header_parts = [doc["source_name"]] + ([unit["path"]] if unit["path"] else []) + [page]
            header = "[" + " | ".join(header_parts) + "]"
            pieces.append({**doc, "section": unit["path"], "section_id": f"{doc['doc_id']}#{section_no}",
                             "page_start": unit["page_start"], "page_end": unit["page_end"],
                             "part": i, "part_count": len(groups), "context_header": header,
                             "raw_text": g, "text": header + "\n" + g,
                             "chunking_method": "kaynak_v1"})
    return pieces


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def process_document(filename):
    doc = source_info(filename.stem)
    lines = read_pdf(filename)
    clean_lines, body_size = remove_noise(lines)
    sections, skipped, toc = split_sections(clean_lines, body_size, doc["source_type"])
    # Başlıkları kalın/büyük yazılmamış belgeler (IEEE, ACM bazı şablonlar) tek bölüm çıkıyor:
    # numaralı başlıkları yazı stiline bakmadan da tanıyarak bir kez daha dene.
    page_count = len({s["page"] for s in clean_lines})
    if page_count >= 5 and len(sections) <= max(3, page_count // 8):
        retry = split_sections(clean_lines, body_size, doc["source_type"], relaxed=True)
        if len(retry[0]) > len(sections):
            sections, skipped, toc = retry
    pieces = make_chunks(doc, sections)
    lengths = [len(p["raw_text"]) for p in pieces] or [0]
    summary = (f"{filename.name}: {len(pieces)} parça, {len(sections)} bölüm, "
            f"ort {int(statistics.mean(lengths))} / en uzun {max(lengths)} kr, gövde yazı {body_size}, "
            f"atılan satır {len(lines) - len(clean_lines)}/{len(lines)}, "
            f"atlanan bölümler {dict(skipped) or '-'}")
    return {"chunks": pieces, "report": [summary] + ["    " + b["path"] for b in sections]}


def main(selected=None):
    """Her belge ayrı işlenip data/chunks/parsed/ altına kaydedilir. PDF ve bu dosya
    değişmediyse belge tekrar işlenmez (uzun işlem yarıda kalırsa kaldığı yerden devam
    eder). Sonunda hepsi chunks.json'da birleştirilir."""
    parsed_dir = OUT_DIR / "parsed"
    parsed_dir.mkdir(parents=True, exist_ok=True)
    code_mtime = Path(__file__).stat().st_mtime
    paths = sorted(PDF_DIR.glob("*.pdf"))
    if selected:
        paths = [d for d in paths if any(s in d.stem for s in selected)]
    all_chunks, report = [], []
    for filename in paths:
        record = parsed_dir / (filename.stem + ".json")
        if record.exists() and record.stat().st_mtime > max(filename.stat().st_mtime, code_mtime):
            parsed = json.loads(record.read_text(encoding="utf-8"))
        else:
            parsed = process_document(filename)
            record.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        print(parsed["report"][0], flush=True)
        all_chunks += parsed["chunks"]
        report += parsed["report"]
    for i, p in enumerate(all_chunks):
        p["chunk_id"] = i
    name = "chunks.json" if not selected else "chunks_test.json"
    target = OUT_DIR / name
    content = json.dumps(all_chunks, ensure_ascii=False, indent=1)
    # Sadece içerik değiştiyse yaz: dosyanın tarihi cevap önbelleğinin sürümü (aynı parçalar
    # yeniden yazılınca eski cevaplar boşuna geçersiz olmasın).
    if not target.exists() or target.read_text(encoding="utf-8") != content:
        target.write_text(content, encoding="utf-8")
    (OUT_DIR / name.replace("chunks", "report").replace(".json", ".txt")).write_text("\n".join(report), encoding="utf-8")
    print(f"\nToplam {len(paths)} belge, {len(all_chunks)} parça: {target}")
    if not selected:
        write_library(all_chunks)


def write_library(chunks):
    """Sitedeki kaynak kitaplığının okuduğu frontend/static/sources.json'u parçalardan üretir
    (app.py'deki source_list() ile aynı biçim). Yeni PDF eklenince kitaplık da güncellenir."""
    documents = {}
    for c in chunks:
        d = documents.setdefault(c["doc_id"], {
            "doc_id": c["doc_id"], "title": c.get("source_name"), "type": c.get("source_type"),
            "author": c.get("author"), "year": c.get("year"), "file": c.get("file"),
            "pages": 0, "chapter": None})
        d["pages"] = max(d["pages"], c.get("page_end") or c.get("page_start") or 0)
        top_heading = str(c.get("section") or "").split(" > ")[0].strip()
        if top_heading and d["chapter"] is None and d["type"] != "makale":
            d["chapter"] = top_heading   # kitap bölümlerinde belgenin ilk başlığı = bölüm adı
    order = {"kitap": 0, "ders notu": 1, "makale": 2}
    items = sorted(documents.values(), key=lambda d: (order.get(d["type"], 3), d["year"] or 0, d["doc_id"]))
    LIBRARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    LIBRARY_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Site kitaplığı güncellendi: {LIBRARY_FILE} ({len(items)} kaynak)")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
