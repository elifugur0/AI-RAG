import collections
import json
import re
import statistics
import sys
import unicodedata
from pathlib import Path

import pdfplumber

rootDir = Path(__file__).resolve().parents[2]
pdfDir = rootDir / "data" / "pdfs"
outDir = rootDir / "data" / "chunks"
libraryFile = rootDir / "frontend" / "static" / "sources.json"

# parça uzunlukları (karakter)
targetLength = 1200
maxLength = 1800
minLength = 300

d2l = ("Dive into Deep Learning", "kitap", "Zhang, Lipton, Li, Smola", None)
jurafsky = ("Speech and Language Processing (Jurafsky & Martin)", "kitap", "Jurafsky, Martin", None)
irBook = ("Introduction to Information Retrieval (Manning, Raghavan & Schütze)", "kitap", "Manning, Raghavan, Schütze", 2008)

sources = {
    "stanford_cs229_ders_notlari": ("Stanford CS229 Ders Notları", "ders notu", "Ma, Ng", None),
    "makale_2009_bm25": ("The Probabilistic Relevance Framework: BM25 and Beyond", "makale", "Robertson, Zaragoza", 2009),
    "makale_2009_rrf": ("Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods", "makale", "Cormack, Clarke, Büttcher", 2009),
    "makale_2021_milvus": ("Milvus: A Purpose-Built Vector Data Management System", "makale", "Zilliz (Wang vd.)", 2021),
    # resmi dokümantasyonlar (github'daki kaynak dosyalardan pdf'e çevrildi)
    "dokuman_semchunk": ("semchunk Documentation", "dokümantasyon", "semchunk", None),
    "dokuman_langchain_metin_bolme": ("LangChain Documentation: Text Splitters and Chunking", "dokümantasyon", "LangChain", None),
    "dokuman_langchain_rag": ("LangChain Documentation: Retrieval, Embeddings, Vector Stores and RAG", "dokümantasyon", "LangChain", None),
    "dokuman_flask": ("Flask Documentation", "dokümantasyon", "Pallets", None),
    "dokuman_qdrant_temel_kavramlar": ("Qdrant: Embeddings, Vector Databases, Vector Search and RAG", "dokümantasyon", "Qdrant", None),
    "dokuman_qdrant": ("Qdrant Documentation: Collections, Indexing, Search, Hybrid Search and Reranking", "dokümantasyon", "Qdrant", None),
    "dokuman_milvus": ("Milvus Documentation: Embeddings, Indexes, Full-Text and Hybrid Search", "dokümantasyon", "Milvus", None),
    "dokuman_pymupdf": ("PyMuPDF Documentation: Text Extraction and Annotations", "dokümantasyon", "Artifex", None),
    "dokuman_genai_baslangic_kullanim": ("Generative AI for Beginners: Introduction, Choosing LLMs, Responsible Use and Prompt Engineering", "dokümantasyon", "Microsoft", None),
    "dokuman_genai_baslangic_uygulama": ("Generative AI for Beginners: Function Calling, Security, Lifecycle, Open Models, Agents and Fine-Tuning", "dokümantasyon", "Microsoft", None),
    "dokuman_prompt_engineering_guide": ("Prompt Engineering Guide", "dokümantasyon", "DAIR.AI", None),
    "dokuman_anthropic_prompt_egitimi": ("Prompt Engineering Interactive Tutorial", "dokümantasyon", "Anthropic", None),
    "dokuman_openai_llm_ile_calisma": ("OpenAI Cookbook: Working with LLMs and Improving Reliability", "dokümantasyon", "OpenAI", None),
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

# papers.json'daki makaleleri de listeye ekle
paperList = rootDir / "data" / "papers.json"
if paperList.exists():
    for paper in json.loads(paperList.read_text(encoding="utf-8")):
        if paper["file"] not in sources:
            sources[paper["file"]] = (paper["title"], "makale", paper.get("author"), paper.get("year"))


def sourceInfo(stem):
    if stem in sources:
        docName, kind, author, year = sources[stem]
    elif stem.startswith("d2l_"):
        docName, kind, author, year = d2l
    elif stem.startswith("jurafsky_"):
        docName, kind, author, year = jurafsky
    elif stem.startswith("irbook_"):
        docName, kind, author, year = irBook
    else:
        m = re.match(r"makale_(\d{4})_(.+)", stem)
        if m:
            kind = "makale"
            year = int(m.group(1))
            docName = m.group(2).replace("_", " ")
        else:
            kind = "belge"
            year = None
            docName = stem.replace("_", " ")
        author = None

    return {"doc_id": stem, "source_name": docName, "source_type": kind, "author": author, "year": year,
            "language": "en", "file": stem + ".pdf"}


cidRe = re.compile(r"\(cid:\d+\)")
monoRe = re.compile(r"Mono|Inconsolata|Courier|Consol|Code|txtt|cmtt", re.I)
boldRe = re.compile(r"Bold|Medi|Semibold|Black|Heavy|CMBX|\bBd\b|-Bd", re.I)


def cleanText(content):
    content = unicodedata.normalize("NFKC", content)
    return content.replace("­", "")


def wordOrder(w):
    return (round(w["top"]), w["x0"])


def wordX(w):
    return w["x0"]


def lineTop(line):
    top = None
    for w in line:
        if top is None or w["top"] < top:
            top = w["top"]
    return top


# kelimeleri satırlara grupla (yüksekliği 2 birimden az farklı olanlar aynı satır)
def groupLines(words):
    lines = []
    for w in sorted(words, key=wordOrder):
        if lines and abs(lines[-1][0]["top"] - w["top"]) <= 2:
            lines[-1].append(w)
        else:
            lines.append([w])

    for s in lines:
        s.sort(key=wordX)
    lines.sort(key=lineTop)
    return lines


# sayfa iki sütunluysa aradaki boşluğun x konumunu bul
def columnGap(lines, pageWidth):
    longLines = []
    for s in lines:
        if s[-1]["x1"] - s[0]["x0"] > pageWidth * 0.3:
            longLines.append(s)
    if len(longLines) < 15:
        return None

    # sayfanın ortasında en az satırın geçtiği x'i ara
    best = None
    atLeast = 1.0
    for x in range(int(pageWidth * 0.4), int(pageWidth * 0.6)):
        crossing = 0
        for s in longLines:
            for w in s:
                if w["x0"] - 4 < x < w["x1"] + 4:
                    crossing = crossing + 1
                    break
        rate = crossing / len(longLines)
        if rate < atLeast:
            best = x
            atLeast = rate

    if best is None or atLeast >= 0.15:
        return None

    left = 0
    right = 0
    for s in longLines:
        for w in s:
            if w["x1"] <= best:
                left = left + 1
                break
        for w in s:
            if w["x0"] >= best:
                right = right + 1
                break

    # iki tarafta da yeterince satır olmalı
    if min(left, right) >= 0.25 * len(longLines):
        return best
    return None


def lineInfo(words, pageNo, pageHeight):
    texts = []
    chars = 0
    bold = 0
    mono = 0
    sizes = []
    top = None
    bottom = None
    for w in words:
        texts.append(w["text"])
        chars = chars + len(w["text"])
        if boldRe.search(w["fontname"]):
            bold = bold + len(w["text"])
        if monoRe.search(w["fontname"]):
            mono = mono + len(w["text"])
        sizes.append(w["size"])
        if top is None or w["top"] < top:
            top = w["top"]
        if bottom is None or w["bottom"] > bottom:
            bottom = w["bottom"]

    content = " ".join(texts)

    # sayfanın en üstünde ya da en altındaysa kenar satırı (sayfa no, başlık tekrarı vs.)
    isMargin = top < pageHeight * 0.08 or bottom > pageHeight * 0.93

    return {
        "text": cleanText(content).strip(),
        "size": max(sizes),
        "med_size": statistics.median(sizes),
        "bold": bold >= 0.9 * chars,
        "mono": mono >= 0.5 * chars,
        "top": top,
        "bottom": bottom,
        "page": pageNo,
        "kenar": isMargin,
    }


def isUpright(o):
    return o.get("object_type") != "char" or o.get("upright", True)


# pdf'i satır satır oku, iki sütunlu sayfalarda önce sol sonra sağ sütun
def readPdf(headingPath):
    allItems = []
    with pdfplumber.open(headingPath) as pdf:
        number = 0
        for page in pdf.pages:
            number = number + 1
            page = page.dedupe_chars().filter(isUpright)
            words = page.extract_words(x_tolerance_ratio=0.15, extra_attrs=["size", "fontname"])
            if not words:
                continue

            lines = groupLines(words)
            x = columnGap(lines, page.width)

            ordered = []
            if x is None:
                ordered = lines
            else:
                leftBlock = []
                rightBlock = []
                for s in lines:
                    fullWidth = False
                    for w in s:
                        if w["x0"] < x < w["x1"]:
                            fullWidth = True
                            break

                    if fullWidth:
                        # iki sütunu kesen satır (başlık, şekil): önce biriken sütunları yaz
                        ordered.extend(leftBlock)
                        ordered.extend(rightBlock)
                        ordered.append(s)
                        leftBlock = []
                        rightBlock = []
                    else:
                        left = []
                        right = []
                        for w in s:
                            if w["x1"] <= x:
                                left.append(w)
                            if w["x0"] >= x:
                                right.append(w)
                        if left:
                            leftBlock.append(left)
                        if right:
                            rightBlock.append(right)
                ordered.extend(leftBlock)
                ordered.extend(rightBlock)

            for s in ordered:
                b = lineInfo(s, number, page.height)

                # bozuk karakterli (cid) satırları at
                cidLength = len("".join(cidRe.findall(b["text"])))
                if cidLength > 0.3 * max(len(b["text"]), 1):
                    continue
                allItems.append(b)
    return allItems


def marginKey(content):
    content = content.lower()
    content = re.sub(r"[\d\s•.]+", " ", content)
    return content.strip()


# sayfa numarası, tekrarlanan üst bilgi, dipnot gibi satırları temizle
def removeNoise(lines):
    # gövde yazısının boyutu: en çok karakterin yazıldığı boyut
    sizeCounts = collections.Counter()
    for s in lines:
        if not s["mono"] and len(s["text"]) > 0:
            sizeCounts[round(s["med_size"], 1)] += len(s["text"])
    bodySize = sizeCounts.most_common(1)[0][0]

    marginCounts = collections.Counter()
    for s in lines:
        if s["kenar"]:
            marginCounts[marginKey(s["text"])] += 1

    cleanLines = []
    for s in lines:
        t = s["text"]
        if not t:
            continue

        if s["kenar"]:
            if re.fullmatch(r"[\divxlc\s.\-–]+", t, re.I):
                continue
            if marginCounts[marginKey(t)] >= 3:
                continue
            if "•" in t:
                continue
            if re.match(r"(chapter|section)\s+\d", t, re.I):
                continue

        # dipnotlar gövde yazısından küçük
        if s["size"] < bodySize * 0.85:
            continue
        if re.fullmatch(r"(CHAPTER|Chapter)?\s*\d*", t):
            continue

        # kelimeleri birbirine yapışmış satırlar (ör. "TheModelArchitecture")
        words = t.split()
        broken = []
        for w in words:
            if len(w) >= 12 and len(re.findall(r"[a-z][A-Z]", w)) >= 3:
                broken.append(w)
        if broken and len(broken) * 3 >= len(words):
            continue

        cleanLines.append(s)
    return cleanLines, bodySize


numberedRe = re.compile(r"^((?:\d{1,2}|[A-Z])(?:\.\d+)*)\.?\s+([A-Za-z][\w‑\-–'’:,()/&.+?! ]+\S)$")
namedHeadings = re.compile(
    r"^(Abstract|Introduction|Conclusions?|Discussion|Related Work|Summary|Further Reading|"
    r"Bibliographical and Historical Notes|References|Bibliography|Acknowledge?ments?|Contents|"
    r"Exercises|Appendix|Appendices|Author Contributions|Contributions)\b", re.I)
skippedSections = re.compile(r"^(References|Bibliography|Acknowledge?ments?|Contents|Exercises|"
                             r"Author Contributions|Contributions|Authorship)", re.I)

romanRe = re.compile(r"^([IVX]{1,4})\.\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
letterRe = re.compile(r"^([A-H])\.\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
numberRe = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")
runInRe = re.compile(r"^(.{3,70}?[A-Za-z)])(?:\.\s+|\s*[—–:]\s*)(?=[A-Z(])(.{15,})$")

# başlık olamayacak satırlar: yazar kurumu, e-posta, tarih
affiliationRe = re.compile(r"@|\b(University|Department|Institute|College)\b", re.I)
monthRe = re.compile(r"^(January|February|March|April|May|June|July|August|September|October|November|December)\b")


# "I NTRODUCTION" gibi küçük büyük harfli başlıkları düzelt
def fixSmallCaps(t):
    t = re.sub(r"\b([A-Z]) (?=[A-Z]{2,})", r"\1", t)
    return t.replace(" ’ ", "’")


# "3.1 Attention. Metin devam ediyor..." gibi başlık ve metin aynı satırdaysa ayır
def splitRunIn(t, numbered):
    m = runInRe.match(t)
    if not m:
        return t, ""

    first = m.group(1)
    if numbered and not numberedRe.match(first):
        return t, ""
    if not numbered and not namedHeadings.fullmatch(first.strip()):
        return t, ""
    return first.strip(), m.group(2).strip()


def hasThreeLetters(text):
    return re.search(r"[A-Za-z]{3}", text) is not None


# başlık gibi görünse de başlık olmayan adlar
def badTitle(title):
    if affiliationRe.search(title) or monthRe.match(title):
        return True
    # "S0AQZRJ0" gibi şekil içindeki kodlar
    if re.fullmatch(r"(?=.*\d)(?=.*[A-Z])[A-Z0-9]{6,}", title):
        return True
    # tablo satırı: "2 Helpfulness of the answer How helpful is this answer...?"
    if "?" in title and len(title) > 60:
        return True
    return False


# satır bir başlık mı; başlıksa seviyesini, numarasını ve adını döndür
# paper: makalede kitap bölümü gibi büyük başlık olmaz, büyük yazı genelde şekil içindeki yazıdır
def headingInfo(s, bodySize, allowAppendix=True, relaxed=False, paper=False):
    info = findHeading(s, bodySize, allowAppendix, relaxed, paper)
    if info and badTitle(info["title"]):
        return None
    return info


def findHeading(s, bodySize, allowAppendix, relaxed, paper):
    t = fixSmallCaps(s["text"])
    t = re.sub(r"^(\d+(?:\.\d+)*)\s*\|\s*", r"\1 ", t)
    if len(t) < 3 or re.search(r"\(\d+(\.\d+)?\)$", t):
        return None

    rest = ""
    if namedHeadings.match(t) or re.match(r"^(?:\d+|[A-Z])(?:\.\d+)*\.?\s+[A-Z]", t):
        isNamed = namedHeadings.match(t) is not None
        first, rest = splitRunIn(t, not isNamed)
        if rest:
            looksLikeHeading = False
            if s["bold"] or s["size"] >= bodySize * 1.12:
                looksLikeHeading = True
            elif namedHeadings.fullmatch(first):
                looksLikeHeading = True
            elif re.match(r"^\d+(\.\d+)+\s", first):
                looksLikeHeading = True

            if looksLikeHeading:
                headingLine = dict(s)
                headingLine["text"] = first
                headingLine["bold"] = True
                parsed = headingInfo(headingLine, bodySize, allowAppendix, relaxed, paper)
                if parsed:
                    parsed["kalan"] = rest
                    return parsed
        rest = ""

    if len(t) > 110:
        return None

    # gevşek mod: kalın olmayan başlıkları da yakalamaya çalış
    if relaxed and re.match(r"^\d+\.\d+(\.\d+)*\s+[A-Z][^.]{2,70}\.$", t):
        t = t[:-1]
    if relaxed and len(t) <= 80 and not t.endswith((".", ",", ";")) and s["med_size"] >= bodySize * 0.95:
        docName = re.sub(r"^(?:\d+|[IVX]+)\.?\s+", "", t)
        if docName.isupper():
            niceName = docName.title()
        else:
            niceName = docName
        if len(docName) < 40 and namedHeadings.fullmatch(niceName):
            return {"level": 1, "number": "", "title": niceName}

        for pattern, level in ((romanRe, 1), (letterRe, 2), (numberRe, None)):
            m = pattern.match(t)
            if m and hasThreeLetters(m.group(2)):
                number = m.group(1)
                if level is None:
                    return {"level": number.count(".") + 1, "number": number, "title": m.group(2)}
                return {"level": level, "number": "", "title": f"{number}. {m.group(2)}"}

    highlighted = s["bold"] or s["size"] >= bodySize * 1.12
    if not highlighted:
        return None

    # çok büyük yazı: bölüm başlığı (kitap bölümü gibi)
    if s["med_size"] >= bodySize * 1.6 and not paper:
        return {"level": 0, "number": "", "title": t}

    m = numberedRe.match(t)
    if m and hasThreeLetters(m.group(2)) and not t.endswith("."):
        number = m.group(1)
        if re.fullmatch(r"[A-Z]", number) and not allowAppendix:
            return None
        return {"level": number.count(".") + 1, "number": number, "title": m.group(2)}

    if namedHeadings.match(t) and len(t) < 60:
        return {"level": 1, "number": "", "title": t}
    if s["bold"] and s["med_size"] >= bodySize * 1.3 and len(t) < 80 and hasThreeLetters(t):
        return {"level": 1, "number": "", "title": t}
    return None


# başlık iki satıra bölünmüşse ikinci satır da başlığa eklenmeli mi
def continuesTitle(current, s, b, bodySize):
    if not current or current["satirlar"] or not current.get("satir") or b:
        return False

    last = current["satir"]
    if s["page"] != last["page"] or s["bold"] != last["bold"]:
        return False
    if abs(s["med_size"] - last["med_size"]) >= 0.3:
        return False
    if not (0 < s["top"] - last["bottom"] < s["size"]):
        return False
    if len(s["text"]) >= 80:
        return False
    if current.get("kalanli") or len(current["title"]) >= 90:
        return False
    if s["bold"] or s["med_size"] >= bodySize * 1.12:
        return True
    return False


# satırları başlıklara göre bölümlere ayır
def splitSections(lines, bodySize, kind, relaxed=False):
    paper = kind == "makale"
    # içindekiler sayfası: sonu sayfa numarasıyla biten çok başlık var
    pageHeadingCounts = collections.Counter()
    for s in lines:
        if headingInfo(s, bodySize, paper=paper) and re.search(r"\s\d+$", s["text"]):
            pageHeadingCounts[s["page"]] += 1
    tocPages = set()
    for p, n in pageHeadingCounts.items():
        if n >= 5:
            tocPages.add(p)

    sections = []
    headingPath = []
    current = None
    skip = False
    skipped = collections.Counter()

    # makalelerde abstract'tan önceki yazar, kurum satırları atlanıyor
    abstractSeen = kind != "makale"
    allowAppendix = False

    for s in lines:
        if s["page"] in tocPages:
            skipped["içindekiler"] += 1
            continue

        b = headingInfo(s, bodySize, allowAppendix, relaxed, paper)
        if b and re.match(r"(References|Bibliography|Appendix|Appendices)", b["title"], re.I):
            allowAppendix = True

        if continuesTitle(current, s, b, bodySize):
            current["title"] += " " + s["text"]
            lastHeading = headingPath[-1]
            headingPath[-1] = (lastHeading[0], lastHeading[1] + " " + s["text"], lastHeading[2])
            current["path"] = pathText(headingPath)
            current["satir"] = s
            continue

        if not abstractSeen:
            startsBody = False
            if b:
                if b["title"].lower().startswith(("abstract", "introduction")) or b.get("number") == "1":
                    startsBody = True
            if s["page"] > 1:
                startsBody = True
            if startsBody:
                abstractSeen = True
            else:
                continue

        if b:
            if b["level"] == 0:
                if current and current["level"] == 0 and not current["satirlar"]:
                    current["title"] = (current["title"] + " " + b["title"]).strip()
                    headingPath = [(0, current["title"], "")]
                    current["path"] = pathText(headingPath)
                    continue
                headingPath = [(0, b["title"], "")]
            else:
                # bu başlığın üstündeki başlıkları tut (ör. 3.2 için 3 kalsın)
                number = b["number"]
                newPath = []
                for p in headingPath:
                    if p[0] >= b["level"]:
                        continue
                    if p[0] == 0 or not number or not p[2] or number.startswith(p[2] + "."):
                        newPath.append(p)
                headingPath = newPath
                headingPath.append((b["level"], f"{number} {b['title']}".strip(), number))

            skip = bool(skippedSections.match(b["title"]))
            if skip:
                skipped[b["title"].split()[0].lower()] += 1

            current = {"level": b["level"], "title": b["title"], "path": pathText(headingPath),
                       "satirlar": [], "atla": skip, "satir": s, "kalanli": bool(b.get("kalan"))}
            if b.get("kalan") and not skip:
                restLine = dict(s)
                restLine["text"] = b["kalan"]
                current["satirlar"].append(restLine)
            sections.append(current)
            continue

        if skip:
            continue
        if current is None:
            current = {"level": 1, "title": "", "path": "", "satirlar": [], "atla": False}
            sections.append(current)
        current["satirlar"].append(s)

    result = []
    for b in sections:
        if not b["atla"] and b["satirlar"]:
            result.append(b)
    return result, skipped, len(tocPages)


def pathText(headingPath):
    pieces = []
    for p in headingPath:
        pieces.append(p[1])
    if len(pieces) > 3:
        pieces = [pieces[0], "…"] + pieces[-2:]
    return " > ".join(pieces)


# satırları birleştir, satır sonunda tireyle bölünmüş kelimeleri düzelt
def joinLines(lines):
    content = ""
    for s in lines:
        t = s["text"]
        if content.endswith("-") and t[:1].islower():
            previous = content.rsplit(" ", 1)[-1]
            if previous.count("-") == 1:
                content = content[:-1] + t
            else:
                content = content + t
        else:
            if content:
                content = content + " " + t
            else:
                content = content + t
    content = re.sub(r"\s+", " ", content)
    return content.strip()


sentenceRe = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[\"“])")


# uzun bölümü cümle sınırlarından yaklaşık 1200 karakterlik parçalara böl
def splitText(content):
    if len(content) <= maxLength:
        return [content]

    pieces = []
    cur = ""
    for c in sentenceRe.split(content):
        # tek cümle bile çok uzunsa boşluktan kes
        while len(c) > maxLength:
            cut = c.rfind(" ", 0, targetLength)
            if cut == 0:
                cut = targetLength
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(c[:cut].strip())
            c = c[cut:].strip()

        if cur and len(cur) + len(c) + 1 > targetLength:
            pieces.append(cur)
            cur = c
        else:
            cur = (cur + " " + c).strip()

    # son parça çok kısaysa bir öncekine ekle
    if cur:
        if pieces and len(cur) < minLength and len(pieces[-1]) + len(cur) < maxLength:
            pieces[-1] += " " + cur
        else:
            pieces.append(cur)
    return pieces


def makeChunks(doc, sections):
    # çok kısa bölümleri aynı ana başlıktaki bir sonraki bölümle birleştir
    units = []
    pending = None
    for b in sections:
        content = joinLines(b["satirlar"])
        unit = {"path": b["path"], "page_start": b["satirlar"][0]["page"],
                "page_end": b["satirlar"][-1]["page"], "text": content}

        if pending and pending["path"].split(" > ")[0] == unit["path"].split(" > ")[0]:
            heading = pending["path"].split(" > ")[-1]
            if heading:
                unit["text"] = f"{heading}: {pending['text']} {unit['text']}"
            else:
                unit["text"] = pending["text"] + " " + unit["text"]
            unit["page_start"] = pending["page_start"]
        elif pending:
            units.append(pending)

        pending = None
        if len(unit["text"]) < minLength:
            pending = unit
        else:
            units.append(unit)
    if pending:
        units.append(pending)

    pieces = []
    sectionNo = 0
    for unit in units:
        groups = splitText(unit["text"])

        i = 0
        for g in groups:
            i = i + 1
            if unit["page_start"] == unit["page_end"]:
                page = f"s. {unit['page_start']}"
            else:
                page = f"s. {unit['page_start']}-{unit['page_end']}"

            # her parçanın başına [kaynak | bölüm | sayfa] ekleniyor
            headerParts = [doc["source_name"]]
            if unit["path"]:
                headerParts.append(unit["path"])
            headerParts.append(page)
            header = "[" + " | ".join(headerParts) + "]"

            piece = dict(doc)
            piece["section"] = unit["path"]
            piece["section_id"] = f"{doc['doc_id']}#{sectionNo}"
            piece["page_start"] = unit["page_start"]
            piece["page_end"] = unit["page_end"]
            piece["part"] = i
            piece["part_count"] = len(groups)
            piece["context_header"] = header
            piece["raw_text"] = g
            piece["text"] = header + "\n" + g
            piece["chunking_method"] = "kaynak_v1"
            pieces.append(piece)
        sectionNo = sectionNo + 1
    return pieces


def processDocument(filename):
    doc = sourceInfo(filename.stem)
    lines = readPdf(filename)
    cleanLines, bodySize = removeNoise(lines)
    sections, skipped, toc = splitSections(cleanLines, bodySize, doc["source_type"])

    # çok az bölüm çıktıysa gevşek modla tekrar dene
    pages = set()
    for s in cleanLines:
        pages.add(s["page"])
    pageCount = len(pages)
    if pageCount >= 5 and len(sections) <= max(3, pageCount // 8):
        retry = splitSections(cleanLines, bodySize, doc["source_type"], relaxed=True)
        if len(retry[0]) > len(sections):
            sections, skipped, toc = retry

    pieces = makeChunks(doc, sections)

    lengths = []
    for p in pieces:
        lengths.append(len(p["raw_text"]))
    if not lengths:
        lengths = [0]

    skippedText = dict(skipped)
    if not skippedText:
        skippedText = "-"
    summary = (f"{filename.name}: {len(pieces)} parça, {len(sections)} bölüm, "
               f"ort {int(statistics.mean(lengths))} / en uzun {max(lengths)} kr, gövde yazı {bodySize}, "
               f"atılan satır {len(lines) - len(cleanLines)}/{len(lines)}, "
               f"atlanan bölümler {skippedText}")

    report = [summary]
    for b in sections:
        report.append("    " + b["path"])
    return {"chunks": pieces, "report": report}


def main(selected=None):
    parsedDir = outDir / "parsed"
    parsedDir.mkdir(parents=True, exist_ok=True)
    codeMtime = Path(__file__).stat().st_mtime

    paths = sorted(pdfDir.glob("*.pdf"))
    if selected:
        chosen = []
        for d in paths:
            for s in selected:
                if s in d.stem:
                    chosen.append(d)
                    break
        paths = chosen

    allChunks = []
    report = []
    for filename in paths:
        # daha önce işlendiyse ve pdf ya da kod değişmediyse kayıttan oku
        record = parsedDir / (filename.stem + ".json")
        if record.exists() and record.stat().st_mtime > max(filename.stat().st_mtime, codeMtime):
            parsed = json.loads(record.read_text(encoding="utf-8"))
        else:
            parsed = processDocument(filename)
            record.write_text(json.dumps(parsed, ensure_ascii=False), encoding="utf-8")
        print(parsed["report"][0], flush=True)
        allChunks.extend(parsed["chunks"])
        report.extend(parsed["report"])

    i = 0
    for p in allChunks:
        p["chunk_id"] = i
        i = i + 1

    if selected:
        name = "chunks_test.json"
    else:
        name = "chunks.json"
    target = outDir / name

    # sadece değiştiyse yaz
    content = json.dumps(allChunks, ensure_ascii=False, indent=1)
    if not target.exists() or target.read_text(encoding="utf-8") != content:
        target.write_text(content, encoding="utf-8")

    reportName = name.replace("chunks", "report").replace(".json", ".txt")
    (outDir / reportName).write_text("\n".join(report), encoding="utf-8")
    print(f"\nToplam {len(paths)} belge, {len(allChunks)} parça: {target}")
    if not selected:
        writeLibrary(allChunks)


def libraryOrder(d):
    order = {"kitap": 0, "ders notu": 1, "makale": 2}
    return (order.get(d["type"], 3), d["year"] or 0, d["doc_id"])


# sitedeki kütüphane listesi (sources.json)
def writeLibrary(chunks):
    documents = {}
    for c in chunks:
        if c["doc_id"] not in documents:
            documents[c["doc_id"]] = {
                "doc_id": c["doc_id"], "title": c.get("source_name"), "type": c.get("source_type"),
                "author": c.get("author"), "year": c.get("year"), "file": c.get("file"),
                "pages": 0, "chapter": None}
        d = documents[c["doc_id"]]

        lastPage = c.get("page_end") or c.get("page_start") or 0
        d["pages"] = max(d["pages"], lastPage)

        topHeading = str(c.get("section") or "").split(" > ")[0].strip()
        if topHeading and d["chapter"] is None and d["type"] != "makale":
            d["chapter"] = topHeading

    items = sorted(documents.values(), key=libraryOrder)
    libraryFile.parent.mkdir(parents=True, exist_ok=True)
    libraryFile.write_text(json.dumps(items, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Site kitaplığı güncellendi: {libraryFile} ({len(items)} kaynak)")


if __name__ == "__main__":
    selected = sys.argv[1:]
    if not selected:
        selected = None
    main(selected)
