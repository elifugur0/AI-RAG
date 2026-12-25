# boyanacak cümleyi seçme
import re

from generation.sentences import clean, splitClauses
from generation.equations import getScore, hasFormula, isAnnouncement, isEquation, isFigureReference, pickEquations

similarityThreshold = 0.32

secondSentenceMargin = 0.10

rerankThreshold = 0.30

rerankSecondRatio = 0.90

previousSentenceWeight = 0.90


# puanlar yakınsa cevaptaki özel adları (CoT, PoT...) taşıyan cümleyi öne alma fonksiyonu
def preferSameNames(answer, ordered):
    names = set(re.findall(r"\b[A-Za-z]*[A-Z][A-Za-z]*[A-Z][A-Za-z]*\b", answer))

    def nameCount(pair):
        return len([name for name in names if re.search(r"\b" + name + r"\b", pair[0])])

    if not names or not ordered:
        return ordered
    limit = ordered[0][1] * 0.9
    close = [pair for pair in ordered if pair[1] >= limit]
    best = max(close, key=nameCount)
    if nameCount(best) <= nameCount(ordered[0]):
        return ordered
    return [best] + [pair for pair in ordered if pair is not best]


# eşik altında kalınca parçalardan ya da iki yakın adaydan cümle bulma fonksiyonu
def rescueSentences(matrix, answerCount, sourceSentences, ordered, threshold):
    found = []
    for row in matrix[answerCount:]:
        best = row.index(max(row))
        pair = (sourceSentences[best], row[best])
        if row[best] >= threshold and pair[0] not in [f[0] for f in found]:
            found.append(pair)
    if found:
        return sorted(found, key=getScore, reverse=True)[:2]

    if len(ordered) > 1 and ordered[1][1] >= 0.25 and ordered[1][1] >= 0.9 * ordered[0][1]:
        return ordered[:2]
    return []


def selectSentences(answerSentences, sourceSentences, embedModel=None, threshold=None, shared=False):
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
        if isFigureReference(sourceSentences[i]) or isAnnouncement(sourceSentences[i]):
            blocked.add(i)
        elif isEquation(sourceSentences[i]) and not formula:
            blocked.add(i)
    for i in blocked:
        scored[i] = -100.0
        for row in matrix:
            row[i] = -100.0

    equations = pickEquations(answerSentences[0], sourceSentences)

    ordered = sorted(zip(sourceSentences, scored), key=getScore, reverse=True)

    if method == "rerank" and ordered[0][1] >= threshold:
        ordered = preferSameNames(answerSentences[0], ordered)

    order = {}
    for i in range(len(sourceSentences)):
        order[sourceSentences[i]] = i

    def textOrder(pair):
        return order[pair[0]]

    # eşiğin az altında ama diğerlerinden açıkça önde olan cümle de boyansın
    clearLeader = (method == "rerank" and len(ordered) > 1
                   and ordered[0][1] >= 0.19 and ordered[0][1] >= 1.1 * ordered[1][1])

    # en iyisi bile eşiğin altındaysa sadece bulunan denklemleri boya
    if ordered[0][1] < threshold and not clearLeader:
        if method == "rerank":
            rescued = rescueSentences(matrix, len(answerSentences), sourceSentences, ordered, threshold)
            for equation in equations:
                if equation[0] not in [r[0] for r in rescued]:
                    rescued.append(equation)
            return sorted(rescued, key=textOrder), ordered, method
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

    # numarasız önceki cümlenin kaynağı da boyansın
    if shared and len(answerSentences) > 1:
        row = matrix[1]
        best = row.index(max(row))
        sentence = sourceSentences[best]
        if row[best] >= threshold and sentence not in [c[0] for c in chosen]:
            chosen.append((sentence, row[best]))

    # "They, It" diye devam eden cümle öncekiyle birlikte daha çok benziyorsa o da boyansın
    if method == "rerank":
        ownQueries = [answerSentences[0]] + clauses
        for c in list(chosen):
            i = order[c[0]] + 1
            if i >= n or i in blocked or not re.match(r"(They|It|These|This)\b", cleanLines[i]):
                continue
            if sourceSentences[i] in [x[0] for x in chosen]:
                continue
            pairs = []
            for query in ownQueries:
                pairs.append((query, cleanLines[i - 1]))
                pairs.append((query, cleanLines[i - 1] + " " + cleanLines[i]))
            scores = [float(v) for v in model.predict(pairs, batch_size=16)]
            alone = max(scores[0::2])
            together = max(scores[1::2])
            if together >= threshold and together > alone * 1.1:
                chosen.append((sourceSentences[i], together))

    # cevaptaki formülün denklemi de boyansın
    for equation in equations:
        alreadyChosen = False
        for c in chosen:
            if c[0] == equation[0]:
                alreadyChosen = True
        if not alreadyChosen:
            chosen.append(equation)

    return sorted(chosen, key=textOrder), ordered, method
