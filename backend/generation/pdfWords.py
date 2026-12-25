# cümleyi pdf sayfasında bulma
import re
from collections import OrderedDict

from generation.equations import equationNumber, norm


def commonPrefix(a, i, b, j):
    n = 0
    while i + n < len(a) and j + n < len(b) and a[i + n] == b[j + n]:
        n += 1
    return n


def totalLength(ranges):
    total = 0
    for start, end in ranges:
        total = total + (end - start)
    return total


# cümlede tek-iki harfli sembol çok mu diye bakma fonksiyonu
def isMathHeavy(sentence):
    tokens = str(sentence).split()
    short = [t for t in tokens if len(t) <= 2]
    return len(tokens) > 0 and len(short) >= 0.3 * len(tokens)


# sayfa iki sütunlu mu diye bakma fonksiyonu
def isTwoColumn(page, words):
    middle = page.rect.width / 2
    crossing = [w for w in words if w[0] < middle - 4 and w[2] > middle + 4]
    return len(words) > 100 and len(crossing) < 0.01 * len(words)


# cümleyi pdf'teki kelimelerin içinde bul
# asıl eşleşmeden uzakta kalan kısa parçaları at
def mainRanges(ranges, maxGap=100):
    groups = []
    for start, end in ranges:
        if groups and start - groups[-1][-1][1] <= maxGap:
            groups[-1].append((start, end))
        else:
            groups.append([(start, end)])
    if len(groups) < 2:
        return ranges
    longest = max(totalLength(g) for g in groups)
    return [r for g in groups if totalLength(g) >= 0.4 * longest for r in g]


def findInWords(words, sentence):
    stream = ""
    owner = []
    for i in range(len(words)):
        piece = norm(words[i][4])
        stream = stream + piece
        for k in range(len(piece)):
            owner.append(i)

    target = norm(sentence)
    if len(target) < 15:
        return None

    passage = 14

    def greedy(begin):
        ranges = []
        i = 0
        position = begin
        first = None
        while i < len(target):
            piece = target[i:i + passage]
            if len(piece) < 8:
                break

            j = stream.find(piece, position)
            if j < 0:
                i += 6
                continue
            if first is not None and j - position > max(400, len(target)):
                i += 6
                continue

            length = commonPrefix(stream, j, target, i)
            ranges.append((j, j + length))
            if first is None:
                first = j
            position = j + length
            i = i + length
        return ranges

    full = stream.find(target)
    if full >= 0:
        ranges = [(full, full + len(target))]
    else:
        # birebir yoksa parça parça ara (dipnot, sayfa sonu araya girmiş olabilir)
        ranges = []
        for k in range(0, max(1, len(target) - passage), 6):
            firstPart = target[k:k + passage]

            candidates = []
            j = stream.find(firstPart)
            while j >= 0 and len(candidates) < 12:
                candidates.append(j)
                j = stream.find(firstPart, j + 1)

            if len(candidates) > 0:
                for candidate in candidates:
                    newRanges = greedy(candidate)
                    if totalLength(newRanges) > totalLength(ranges):
                        ranges = newRanges
                break

    if words and words[0][5][-1]:
        ranges = mainRanges(ranges)
    covered = totalLength(ranges)
    needed = 0.6 * len(target)
    # formülde pdf'in harf sırası farklı çıkıyor, uzun düz yazı parçası yeterli
    if isMathHeavy(sentence) and any(end - start >= 40 for start, end in ranges):
        needed = 0.45 * len(target)
    if len(ranges) == 0 or covered < needed:
        return None

    selectedSet = set()
    for start, end in ranges:
        for x in range(start, end):
            selectedSet.add(owner[x])
    selected = sorted(selectedSet)

    # aynı satırdaki kelimeleri tek kutuda birleştir
    lines = OrderedDict()
    for i in selected:
        x0, y0, x1, y1, text, cacheKey = words[i]
        if cacheKey in lines:
            r = lines[cacheKey]
            lines[cacheKey] = (min(r[0], x0), min(r[1], y0), max(r[2], x1), max(r[3], y1))
        else:
            lines[cacheKey] = (x0, y0, x1, y1)

    # formülden kalan tek tük harfleri boyama
    lengths = {}
    for i in selected:
        lengths[words[i][5]] = lengths.get(words[i][5], 0) + len(norm(words[i][4]))
    if words[0][5][-1] and max(lengths.values()) > 2:
        lines = OrderedDict((key, box) for key, box in lines.items() if lengths[key] > 2)

    outcome = OrderedDict()
    for cacheKey, box in lines.items():
        page = cacheKey[0]
        if page not in outcome:
            outcome[page] = []
        outcome[page].append(box)
    return outcome


# denklem numarasını bulup o denklemin satırlarını tek kutuda döndür
def findEquation(page, label, filterProse=True):
    words = page.get_text("words")

    numbers = []
    for w in words:
        if w[4] == label or re.fullmatch(equationNumber, w[4]):
            numbers.append(w)

    target = None
    for w in numbers:
        if w[4] != label:
            continue
        # numaranın sağında aynı satırda kelime olmamalı
        alone = True
        for other in words:
            if other[0] > w[2] and other[1] < w[3] and other[3] > w[1]:
                alone = False
        if alone:
            target = w
            break
    if target is None:
        return None

    height = target[3] - target[1]
    center = (target[1] + target[3]) / 2
    top = center - 2.2 * height
    bottom = center + 2.2 * height

    # üstteki ve alttaki denklemle arayı yarıdan böl
    for w in numbers:
        if w is target or abs(w[2] - target[2]) > 30:
            continue
        otherCenter = (w[1] + w[3]) / 2
        if otherCenter < center:
            top = max(top, (otherCenter + center) / 2)
        elif otherCenter > center:
            bottom = min(bottom, (otherCenter + center) / 2)

    # sağ sütundaki denklem sol sütuna taşmasın
    leftLimit = 0
    if target[0] > page.rect.width / 2 and isTwoColumn(page, words):
        leftLimit = page.rect.width / 2 - 4

    # denklemin üstündeki ve altındaki düz yazı satırları kutuya girmesin
    longWords = {}
    for w in words:
        if len(w[4]) >= 3 and w[4].strip(".,;:()").isalpha():
            longWords[(w[5], w[6])] = longWords.get((w[5], w[6]), 0) + 1

    # denklemin kendi satırı düz yazı gibi görünse de atılmaz
    numberLine = (target[5], target[6])

    band = []
    for w in words:
        if filterProse and (w[5], w[6]) != numberLine and longWords.get((w[5], w[6]), 0) >= 5:
            continue
        middle = (w[1] + w[3]) / 2
        if top <= middle <= bottom and w[2] <= target[0] + 1 and w[0] >= leftLimit:
            band.append(w)

    # numaradan sola doğru git, büyük bir boşlukta dur (sütun ya da kenar notu)
    def rightEdge(w):
        return w[2]

    band = sorted(band, key=rightEdge, reverse=True)
    gap = page.rect.width * 0.08
    chosen = [target]
    left = None
    for w in band:
        if left is None:
            chosen.append(w)
            left = w[0]
            continue
        if left - w[2] > gap:
            break
        chosen.append(w)
        left = min(left, w[0])

    if len(chosen) < 3:
        # düz yazı elemesi denklemi de sildiyse eski sınırlarla tekrar dene
        if filterProse:
            return findEquation(page, label, False)
        return None

    x0 = chosen[0][0]
    y0 = chosen[0][1]
    x1 = chosen[0][2]
    y1 = chosen[0][3]
    for w in chosen:
        x0 = min(x0, w[0])
        y0 = min(y0, w[1])
        x1 = max(x1, w[2])
        y1 = max(y1, w[3])
    return (x0, y0, x1, y1)


def pageWords(page, num):
    result = []
    for w in page.get_text("words"):
        result.append((w[0], w[1], w[2], w[3], w[4], (num, w[5], w[6], page.rotation in (90, 270))))
    return result


# yan döndürülmüş sayfada boyanın yönünü yazıya göre ayarla
def textQuad(page, box):
    import fitz

    r = fitz.Rect(box)
    if page.rotation not in (90, 270) or r.width > 2 * r.height:
        return r.quad
    if page.rotation == 90:
        return fitz.Quad(r.bl, r.tl, r.br, r.tr)
    return fitz.Quad(r.tr, r.br, r.tl, r.bl)
