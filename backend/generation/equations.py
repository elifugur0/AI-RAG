# cümlelerdeki formülleri bulma
import re
import unicodedata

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


# "We describe ..." gibi bilgi vermeyen giriş cümlesini bulma fonksiyonu
def isAnnouncement(sentence):
    text = str(sentence).lower().strip()
    if len(text.split()) > 15:
        return False
    return bool(re.match(r"(in this (section|paper|chapter|work),? )?(next,? )?we (now )?(describe|discuss|demonstrate|explain)\b", text))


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


def getScore(pair):
    return pair[1]
