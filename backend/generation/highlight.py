# pdf'i boyama
import uuid
from collections import OrderedDict

from generation.equations import equationLabel, isEquation
from generation.pdfWords import findEquation, findInWords, pageWords, textQuad
# app.py bu ikisini highlight üzerinden çağırıyor
from generation.selector import selectSentences
from generation.sentences import splitSentences

cache = OrderedDict()

cacheSize = 12


# denklemi düz köşeli sarı kutuyla boyama fonksiyonu
def boxEquation(page, box):
    import fitz

    annot = page.add_rect_annot(fitz.Rect(box) + (-2, -2, 2, 2))
    annot.set_colors(stroke=None, fill=(1, 1, 0))
    annot.set_border(width=0)
    annot.update(opacity=0.4, blend_mode="Multiply")


def highlightPdf(pdfPath, sentences, pageFrom, pageTo):
    import fitz

    with fitz.open(pdfPath) as doc:
        n = len(doc)

        if not pageFrom:
            pageFrom = 1
        s1 = max(1, int(pageFrom))
        if not pageTo:
            pageTo = s1
        s2 = min(n, int(pageTo))

        # önce parçanın sayfaları, sonra bir önceki ve bir sonraki sayfa
        candidates = list(range(s1, s2 + 1))
        for p in (s1 - 1, s2 + 1):
            if 1 <= p <= n:
                candidates.append(p)

        word = {}

        def wordsOf(p):
            if p not in word:
                word[p] = pageWords(doc[p - 1], p)
            return word[p]

        firstPage = None
        marked = set()
        focus = None
        for sentence in sentences:
            found = None
            equationFound = False

            # denklemse numarasından bul
            if isEquation(sentence):
                label = equationLabel(sentence)
                for p in candidates:
                    box = findEquation(doc[p - 1], label)
                    if box:
                        found = {p: [box]}
                        equationFound = True
                        break

            if not found:
                for p in candidates:
                    found = findInWords(wordsOf(p), sentence)
                    if found:
                        break

            # cümle iki sayfaya bölünmüş olabilir
            if not found:
                for p in range(max(1, s1 - 1), min(n, s2 + 1)):
                    found = findInWords(wordsOf(p) + wordsOf(p + 1), sentence)
                    if found:
                        break

            if not found:
                continue

            for p, boxes in found.items():
                if equationFound:
                    for box in boxes:
                        boxEquation(doc[p - 1], box)
                    marked.add(p)
                    continue
                rects = []
                for box in boxes:
                    rects.append(textQuad(doc[p - 1], box))
                doc[p - 1].add_highlight_annot(rects)
                marked.add(p)

            if firstPage is None:
                firstPage = min(found)

            # panel ilk boyanan yere gitsin, formül varsa formüle
            page = min(found)
            firstBox = fitz.Rect(found[page][0]) * doc[page - 1].rotation_matrix
            top = firstBox.y0 / doc[page - 1].rect.height
            if focus is None or (equationFound and not focus[2]):
                focus = (page, top, equationFound)

        if firstPage is None:
            return None, None, None, None

        # boyanan sayfaların bir öncesi ve bir sonrası kalsın
        first = max(1, min(marked) - 1)
        last = min(n, max(marked) + 1)
        doc.select(list(range(first - 1, last)))
        data = doc.tobytes(garbage=3, deflate=True)

    highlightId = uuid.uuid4().hex[:12]
    cache[highlightId] = data
    while len(cache) > cacheSize:
        cache.popitem(last=False)
    return highlightId, focus[0] - first + 1, focus[0], focus[1]


def highlightedPdf(highlightId):
    return cache.get(highlightId)
