# cevaptaki sayıların geçtiği tabloyu bulup çerçeveye alma
import re

cache = {}


# sayfadaki tabloların kutularını bulma fonksiyonu
def tableBoxes(pdfPath, pageNo, page):
    key = (str(pdfPath), pageNo)
    if key not in cache:
        import pymupdf.layout  # noqa: F401

        page.get_layout()
        cache[key] = [tuple(b[:4]) for b in page.layout_information if str(b[4]) == "table"]
    return cache[key]


# kelime kutunun içinde mi fonksiyonu
def isInside(word, box):
    x, y = (word[0] + word[2]) / 2, (word[1] + word[3]) / 2
    return box[0] - 3 <= x <= box[2] + 3 and box[1] - 3 <= y <= box[3] + 3


# cümledeki ayırt edici sayıları alma fonksiyonu
def answerNumbers(sentence):
    text = re.sub(r"(\d),(\d)", r"\1.\2", sentence)
    found = re.findall(r"(?<![\w.-])\d+(?:\.\d+)?(?![\dA-Za-z])", text)
    return {n for n in found if "." in n or len(n) >= 3}


# tablodaki bütün sayıları alma fonksiyonu
def tableNumbers(text):
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)
    found = set()
    for n in re.findall(r"(?<![\d.])\d*\.\d+|(?<![\d.])\d+", text):
        found.add("0" + n if n.startswith(".") else n)
    return found


# metni küçük harfli parçalara ayırma fonksiyonu
def splitTokens(text):
    return re.findall(r"[a-z0-9]+", re.sub(r"\[\d+\]", "", text.lower()))


# cümleye en çok uyan tabloyu seçme fonksiyonu
def findTable(pdfPath, doc, pages, sentence):
    wanted = answerNumbers(sentence)
    said = set(splitTokens(sentence))
    boxes = {}
    best = None
    if not wanted:
        return None, boxes

    for pageNo in sorted(pages):
        page = doc[pageNo - 1]
        boxes[pageNo] = tableBoxes(pdfPath, pageNo, page)
        words = page.get_text("words")
        for box in boxes[pageNo]:
            text = " ".join(w[4] for w in words if isInside(w, box))
            hit = wanted & tableNumbers(text)
            if not hit or (len(hit) < 2 and len(max(hit, key=len)) < 4):
                continue
            score = (len(hit), len(said & set(splitTokens(text))))
            if best is None or score > best[0]:
                best = (score, pageNo, box)

    if best is None:
        return None, boxes
    return (best[1], best[2]), boxes


# sayfadaki "Table N:" başlıklarının kutularını bulma fonksiyonu
def captionBoxes(page):
    return [tuple(b[:4]) for b in page.get_text("blocks") if re.match(r"\s*Table\s*\d+\s*[:.|]", b[4])]
