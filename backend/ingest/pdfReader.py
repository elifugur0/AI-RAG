# pdf okuma ve gereksiz satırları temizleme
import collections
import re
import statistics
import unicodedata

import pdfplumber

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
