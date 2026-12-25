# bölümlere ayırma ve parçalama
import collections
import re

from ingest.headings import continuesTitle, headingInfo, skippedSections

# parça uzunlukları (karakter)
targetLength = 1200

maxLength = 1800

minLength = 300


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
