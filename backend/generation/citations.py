import re

citationRe = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
clusterRe = re.compile(r"(?:\[\d+\][ \t]*)+")


def groupKey(k):
    section = k.get("section_id") or k.get("section") or f"page{k.get('page_start')}"
    return (k.get("doc_id"), section)


def partOrder(part):
    return part[0]


# aynı bölümden gelen parçaları tek kaynakta birleştir
def groupSources(sourceRows):
    groups = []
    indexMap = {}
    groupIndex = []

    for k in sourceRows:
        key = groupKey(k)
        if key not in indexMap:
            indexMap[key] = len(groups)
            newGroup = dict(k)
            newGroup["_parts"] = []
            groups.append(newGroup)

        g = groups[indexMap[key]]
        groupIndex.append(indexMap[key])

        content = str(k.get("text") or "")
        alreadyAdded = False
        for p in g["_parts"]:
            if p[1] == content:
                alreadyAdded = True
        if content and not alreadyAdded:
            g["_parts"].append((k.get("part") or 99, content))

        # sayfa aralığını genişlet
        start = k.get("page_start")
        if start:
            if not g.get("page_start") or start < g["page_start"]:
                g["page_start"] = start

        end = k.get("page_end")
        if end:
            if not g.get("page_end") or end > g["page_end"]:
                g["page_end"] = end

    for g in groups:
        parts = sorted(g.pop("_parts"), key=partOrder)
        texts = []
        for part in parts:
            texts.append(part[1])
        g["text"] = "\n\n".join(texts)

    return groups, groupIndex


# [1, 3] gibi yazılmışsa [1][3] yap
def splitCluster(match):
    result = ""
    for n in re.split(r"[,;]", match.group(1)):
        result = result + "[" + n.strip() + "]"
    return result


# cevaptaki numaraları kaynakların sırasına göre 1, 2, 3 diye yeniden ver
def renumberCitations(answerText, sourceRows):
    groups, groupIndex = groupSources(sourceRows)

    answerText = str(answerText or "")
    answerText = citationRe.sub(splitCluster, answerText)

    newNumber = {}

    def groupOf(n):
        n = int(n)
        if 1 <= n <= len(groupIndex):
            return groupIndex[n - 1]
        return None

    for m in re.finditer(r"\[(\d+)\]", answerText):
        g = groupOf(m.group(1))
        if g is not None and g not in newNumber:
            newNumber[g] = len(newNumber) + 1

    def fixCluster(m):
        text = m.group(0)
        trailing = text[len(text.rstrip(" \t")):]

        numbers = set()
        for n in re.findall(r"\d+", text):
            g = groupOf(n)
            if g is not None:
                numbers.add(newNumber[g])

        result = ""
        for n in sorted(numbers):
            result = result + "[" + str(n) + "]"
        return result + trailing

    answerText = clusterRe.sub(fixCluster, answerText)
    answerText = re.sub(r"[ \t]+([.,;:])", r"\1", answerText)

    # önce cevapta geçenler, sonra geçmeyenler
    cited = sorted(newNumber, key=newNumber.get)
    newSources = []
    for i in cited:
        source = dict(groups[i])
        source["cited"] = True
        newSources.append(source)

    for i in range(len(groups)):
        if i not in newNumber:
            source = dict(groups[i])
            source["cited"] = False
            newSources.append(source)

    return answerText, newSources, len(cited)
