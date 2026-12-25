# metni cümlelere ayırma
import re

from generation.equations import equationNumber, isEquation, splitEquation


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

    # bitişik başlık numaralarından da böl (4.1.3Adding)
    content = re.sub(r"\s+(?=\d+\.\d+(?:\.\d+)*[A-Z][a-z])", "¶", content)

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
        # bitmiş cümleden sonra küçük harfle gelen kısa parça başka yerden karışmıştır
        elif len(sentences) > 0 and part[:1].islower() and sentences[-1].endswith((".", "!", "?")):
            continue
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
