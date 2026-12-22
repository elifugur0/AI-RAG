import re
import unicodedata
import uuid
from collections import OrderedDict

similarityThreshold = 0.32
secondSentenceMargin = 0.10

rerankThreshold = 0.30
rerankSecondRatio = 0.90
previousSentenceWeight = 0.90

cache = OrderedDict()
cacheSize = 12

equationNumber = r"\(\d{1,2}(?:\.\d{1,2})?[a-z]?\)"
formulaWords = {"softmax", "score", "head", "relu", "sigmoid", "tanh", "exp", "log", "max",
                "min", "sum", "concat", "attention", "argmax", "loss", "norm", "mean", "var",
                "layernorm", "rmsnorm", "swish", "swiglu", "gelu", "ffn", "dropout", "logits",
                "multiheadattention", "sqrt"}
stopWords = {"ve", "ile", "bir", "bu", "da", "de", "ya", "ise", "her", "the", "and", "of", "is",
             "by", "to", "in", "for", "a", "an", "we", "as", "on", "or", "it"}


# sadece harf ve rakamlar kalsın
def norm(content):
    content = unicodedata.normalize("NFKC", str(content))
    content = content.lower()

    result = ""
    for ch in content:
        if ch.isalnum():
            result = result + ch
    return result


# denklem numarasıyla biten ve içinde = olan parça
def isEquation(sentence):
    text = str(sentence).strip()
    if not re.search(equationNumber + r"$", text):
        return False
    if "=" not in text:
        return False
    return True


def equationLabel(sentence):
    match = re.search(equationNumber + r"\s*$", str(sentence).strip())
    if match:
        return match.group(0).strip()
    return None


# "We illustrate this in Fig. 7.5 ..." gibi sadece şekli gösteren cümle
def isFigureReference(sentence):
    text = str(sentence).lower()
    if len(text.split()) > 25:
        return False
    if not re.search(r"\b(fig|figs|figure|table)\.?\s*\d", text):
        return False
    if re.search(r"\b(illustrate|illustrates|shown|shows|show|see|depicted|plotted|summarized)\b", text):
        return True
    return False


def hasFormula(sentence):
    if re.search(r"=|√|∑|softmax\s*\(", str(sentence)):
        return True
    return False


# formüldeki sembol ve kısa değişken adları
def formulaTokens(text):
    text = unicodedata.normalize("NFKC", str(text))
    # büyük sigma toplam işaretidir, küçük σ (standart sapma) ile karışmasın
    text = text.replace("Σ", " ∑ ").replace("∑", " ∑ ")
    text = text.lower()
    text = text.replace("_", " ")
    text = removeHats(text)

    tokens = set()
    for token in re.findall(r"[^\W\d_]+|√|·|∑", text):
        if token in stopWords:
            continue
        if len(token) <= 3 or token in formulaWords:
            tokens.add(token)
    return tokens


# cevap cümlesinde sadece formülün geçtiği kısımlar
def formulaPart(sentence):
    text = str(sentence)
    pieces = []
    for match in re.finditer(r"=|√|∑", text):
        start = max(0, match.start() - 30)
        end = match.end() + 40
        pieces.append(text[start:end])
    return " ".join(pieces)


# x̂ ile ˆx aynı sayılsın
def removeHats(text):
    for hat in ("ˆ", "^", "\u0302"):
        text = text.replace(hat, "")
    return text


# "=" işaretinin solundaki ad: "μ = ..." için μ, "LayerNorm(x) = ..." için layernorm
def leftSide(text):
    text = str(text).strip()
    if text.endswith(")"):
        depth = 0
        for i in range(len(text) - 1, -1, -1):
            if text[i] == ")":
                depth = depth + 1
            elif text[i] == "(":
                depth = depth - 1
                if depth == 0:
                    text = text[:i]
                    break
    text = removeHats(unicodedata.normalize("NFKC", text).lower())
    tokens = re.findall(r"[^\W\d_]+", text)
    if len(tokens) == 0:
        return None
    return tokens[-1]


# cevaptaki her formülün sol tarafı
def answerLeftSides(sentence):
    names = set()
    text = str(sentence)
    for match in re.finditer(r"=", text):
        before = re.split(r"[,:;]", text[:match.start()])[-1]
        name = leftSide(before)
        if name:
            names.add(name)
    return names


# cevaptaki formüle en çok benzeyen denklemler (en fazla 2)
def pickEquations(answerSentence, sourceSentences):
    if not hasFormula(answerSentence):
        return []

    wanted = formulaTokens(formulaPart(answerSentence))
    if len(wanted) < 2:
        return []
    leftNames = answerLeftSides(answerSentence)

    found = []
    sameLeftFound = set()
    for sentence in sourceSentences:
        if not isEquation(sentence):
            continue
        shared = wanted & formulaTokens(sentence)
        ratio = len(shared) / len(wanted)

        # sol tarafı aynı olan denklem öne geçsin
        sameLeft = leftSide(sentence[:sentence.find("=")]) in leftNames
        if sameLeft and len(shared) >= 2:
            found.append((sentence, ratio + 0.5))
            sameLeftFound.add(sentence)
        elif len(shared) >= 3 and ratio >= 0.5:
            found.append((sentence, ratio))

    found = sorted(found, key=getScore, reverse=True)
    if len(found) == 0:
        return []

    # ikinci denklem ilkine yakın eşleşmeli
    # (ilkinin sol tarafı tutuyorsa ikincinin de tutması gerekir)
    result = [found[0]]
    if len(found) > 1:
        second = found[1]
        closeEnough = second[1] >= found[0][1] - 0.2 - 0.001
        if found[0][0] in sameLeftFound and second[0] not in sameLeftFound:
            closeEnough = False
        if closeEnough:
            result.append(second)
    return result


# denklemi önündeki açıklama cümlesinden ayır
def splitEquation(block):
    # denklemin "=" işareti sondaki 150 karakterde aranır, yoksa önceki cümleler de denklem sanılıyordu
    firstEqual = block.find("=", max(0, len(block) - 150))
    if firstEqual < 0:
        firstEqual = block.find("=")
    boundary = max(block.rfind(": ", 0, firstEqual), block.rfind(". ", 0, firstEqual))
    if boundary < 0:
        return "", block
    return block[:boundary + 1].strip(), block[boundary + 2:].strip()


# denklem numaralarından sonra metni böl
def markEquations(content):
    result = ""
    last = 0
    for match in re.finditer(equationNumber, content):
        before = content[max(last, match.start() - 120):match.start()]
        if "=" in before:
            result = result + content[last:match.end()] + "¶"
            last = match.end()
    result = result + content[last:]
    return result


def protectDot(match):
    text = match.group(0)
    return text[:-1] + "§"


def splitSentences(content):
    if not content:
        content = ""
    lines = str(content).split("\n")

    # baştaki [kaynak | bölüm | sayfa] satırını at
    if len(lines) > 0:
        firstLine = lines[0]
        if firstLine.startswith("[") and firstLine.rstrip().endswith("]"):
            lines = lines[1:]

    content = " ".join(lines)
    content = re.sub(r"\s+", " ", content)
    content = content.strip()

    # araya girmiş dipnotları sil
    while True:
        newText = re.sub(r"\s\d{1,2}\s+[A-Z][^.!?]{2,160}[.!?](?=\s+[a-z])", "", content)
        if newText == content:
            break
        content = newText

    sentences = []
    for block in markEquations(content).split("¶"):
        block = block.strip()
        if block == "":
            continue
        if isEquation(block):
            prose, equation = splitEquation(block)
            sentences = sentences + splitPlain(prose, sentences)
            sentences.append(equation)
        else:
            sentences = sentences + splitPlain(block, sentences)
    return sentences


# denklem olmayan metni cümlelere böl
def splitPlain(content, earlier):
    if content == "":
        return []

    # et al. , e.g. gibi kısaltmalarda cümle bölünmesin
    protected = re.sub(r"\b(et al|e\.g|i\.e|Fig|Figs|Eq|Eqs|Sec|vs|cf|resp|approx|No)\.", protectDot, content)
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“‘])|(?<=[a-z]{4}[.!?])\s+(?=[a-z])", protected)

    sentences = []
    for part in parts:
        part = part.replace("§", ".")
        part = part.strip()

        # 5 kelimeden kısa parçayı önceki cümleye ekle (önceki denklemse ekleme)
        if len(part.split()) >= 5:
            sentences.append(part)
        elif len(sentences) > 0 and part != "":
            sentences[-1] = sentences[-1] + " " + part
        elif len(earlier) > 0 and part != "" and not isEquation(earlier[-1]):
            earlier[-1] = earlier[-1] + " " + part

    return sentences


def clean(sentence):
    text = re.sub(r"\([^()]*\b(?:19|20)\d\d[a-z]?\)", "", sentence)
    text = re.sub(r"^\d+\s+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# cevap cümlesini virgül ve bağlaçlardan parçalara böl
def splitClauses(sentence):
    pieces = re.split(r"\s*[,;:]\s*|\s+(?:ve|ama|ancak|and|but|while|whereas)\s+", sentence)

    clauses = []
    buffer = ""
    for piece in pieces:
        buffer = buffer + " " + piece
        buffer = buffer.strip()
        if len(buffer.split()) >= 5:
            clauses.append(buffer)
            buffer = ""

    if buffer != "" and len(clauses) > 0:
        clauses[-1] = clauses[-1] + " " + buffer

    if len(clauses) > 1:
        return clauses
    return []


def getScore(pair):
    return pair[1]


def selectSentences(answerSentences, sourceSentences, embedModel=None, threshold=None):
    if not sourceSentences or not answerSentences:
        return [], [], None

    cleanLines = []
    for sentence in sourceSentences:
        cleanLines.append(clean(sentence))
    n = len(cleanLines)

    clauses = splitClauses(answerSentences[0])
    queries = list(answerSentences) + clauses

    # önceki cümleye biraz daha az güveniyoruz
    weights = [1.0]
    for i in range(len(answerSentences) - 1):
        weights.append(previousSentenceWeight)

    try:
        from retrieval.reranker import getReranker
        model = getReranker()
    except Exception:
        model = None

    if model is not None:
        method = "rerank"
        if threshold is None:
            threshold = rerankThreshold

        pairs = []
        for query in queries:
            for line in cleanLines:
                pairs.append((query, line))
        rawScores = model.predict(pairs, batch_size=16)

        matrix = []
        for j in range(len(queries)):
            row = []
            for i in range(n):
                row.append(float(rawScores[j * n + i]))
            matrix.append(row)

        own = matrix[0]
        if max(own) >= threshold:
            scored = own
        else:
            scored = []
            for i in range(n):
                best = None
                for j in range(len(answerSentences)):
                    value = matrix[j][i] * weights[j]
                    if best is None or value > best:
                        best = value
                scored.append(best)

    elif embedModel is not None:
        method = "embedding"
        if threshold is None:
            threshold = similarityThreshold

        vectors = embedModel.encode(queries + cleanLines, normalize_embeddings=True)
        queryVectors = vectors[:len(queries)]
        lineVectors = vectors[len(queries):]

        matrix = []
        for j in range(len(queries)):
            row = []
            for i in range(n):
                row.append(float(lineVectors[i] @ queryVectors[j]))
            matrix.append(row)

        scored = []
        for i in range(n):
            best = None
            for j in range(len(answerSentences)):
                value = matrix[j][i] * weights[j]
                if best is None or value > best:
                    best = value
            scored.append(best)

    else:
        return [], [], None

    # şekle atıf cümleleri ve (cevapta formül yoksa) denklemler boyanmasın
    formula = hasFormula(answerSentences[0])
    blocked = set()
    for i in range(n):
        if isFigureReference(sourceSentences[i]):
            blocked.add(i)
        elif isEquation(sourceSentences[i]) and not formula:
            blocked.add(i)
    for i in blocked:
        scored[i] = -100.0
        for row in matrix:
            row[i] = -100.0

    equations = pickEquations(answerSentences[0], sourceSentences)

    ordered = sorted(zip(sourceSentences, scored), key=getScore, reverse=True)

    order = {}
    for i in range(len(sourceSentences)):
        order[sourceSentences[i]] = i

    def textOrder(pair):
        return order[pair[0]]

    # en iyisi bile eşiğin altındaysa sadece bulunan denklemleri boya
    if ordered[0][1] < threshold:
        return sorted(equations, key=textOrder), ordered, method

    chosen = [ordered[0]]
    bestSentence = ordered[0][0]
    bestScore = ordered[0][1]

    # ikinci cümle: en iyinin hemen yanında olmalı ve puanı ona yakın olmalı
    for candidate in ordered[1:3]:
        candidateScore = candidate[1]
        if method == "rerank":
            closeEnough = candidateScore >= bestScore * rerankSecondRatio
        else:
            closeEnough = candidateScore >= bestScore - secondSentenceMargin

        isNeighbor = abs(order[candidate[0]] - order[bestSentence]) == 1
        if candidateScore >= threshold and closeEnough and isNeighbor:
            chosen.append(candidate)
            break

    # her parça kendi en iyi cümlesini ekler (en fazla 3 cümle)
    for row in matrix[len(answerSentences):]:
        best = 0
        for i in range(1, n):
            if row[i] > row[best]:
                best = i
        sentence = sourceSentences[best]

        alreadyChosen = False
        for c in chosen:
            if c[0] == sentence:
                alreadyChosen = True

        if row[best] >= threshold and not alreadyChosen and len(chosen) < 3:
            chosen.append((sentence, row[best]))

    # cevaptaki formülün denklemi de boyansın
    for equation in equations:
        alreadyChosen = False
        for c in chosen:
            if c[0] == equation[0]:
                alreadyChosen = True
        if not alreadyChosen:
            chosen.append(equation)

    return sorted(chosen, key=textOrder), ordered, method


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


# cümleyi pdf'teki kelimelerin içinde bul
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

    covered = totalLength(ranges)
    if len(ranges) == 0 or covered < 0.6 * len(target):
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

    outcome = OrderedDict()
    for cacheKey, box in lines.items():
        page = cacheKey[0]
        if page not in outcome:
            outcome[page] = []
        outcome[page].append(box)
    return outcome


# denklem numarasını bulup o denklemin satırlarını tek kutuda döndür
def findEquation(page, label):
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

    band = []
    for w in words:
        middle = (w[1] + w[3]) / 2
        if top <= middle <= bottom and w[2] <= target[0] + 1:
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
        result.append((w[0], w[1], w[2], w[3], w[4], (num, w[5], w[6])))
    return result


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
                rects = []
                for box in boxes:
                    rects.append(fitz.Rect(box))
                doc[p - 1].add_highlight_annot(rects)
                marked.add(p)

            if firstPage is None:
                firstPage = min(found)

            # panel ilk boyanan yere gitsin, formül varsa formüle
            page = min(found)
            top = found[page][0][1] / doc[page - 1].rect.height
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
