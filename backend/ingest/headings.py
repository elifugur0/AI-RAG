# başlık bulma
import re

numberedRe = re.compile(r"^((?:\d{1,2}|[A-Z])(?:\.\d+)*)\.?\s+([A-Za-z][\w‑\-–'’:,()/&.+?! ]+\S)$")

namedHeadings = re.compile(
    r"^(Abstract|Introduction|Conclusions?|Discussion|Related Work|Summary|Further Reading|"
    r"Bibliographical and Historical Notes|References|Bibliography|Acknowledge?ments?|Contents|"
    r"Exercises|Appendix|Appendices|Author Contributions|Contributions)\b", re.I)

skippedSections = re.compile(r"^(References|Bibliography|Acknowledge?ments?|Contents|Exercises|"
                             r"Author Contributions|Contributions|Authorship)", re.I)

romanRe = re.compile(r"^([IVX]{1,4})\.\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")

letterRe = re.compile(r"^([A-H])\.\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")

numberRe = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s+([A-Z][\w‑\-–'’:,()/&+ ]+\S)$")

runInRe = re.compile(r"^(.{3,70}?[A-Za-z)])(?:\.\s+|\s*[—–:]\s*)(?=[A-Z(])(.{15,})$")

# başlık olamayacak satırlar: yazar kurumu, e-posta, tarih
affiliationRe = re.compile(r"@|\b(University|Department|Institute|College)\b", re.I)

monthRe = re.compile(r"^(January|February|March|April|May|June|July|August|September|October|November|December)\b")


# "I NTRODUCTION" gibi küçük büyük harfli başlıkları düzelt
def fixSmallCaps(t):
    t = re.sub(r"\b([A-Z]) (?=[A-Z]{2,})", r"\1", t)
    return t.replace(" ’ ", "’")


# "3.1 Attention. Metin devam ediyor..." gibi başlık ve metin aynı satırdaysa ayır
def splitRunIn(t, numbered):
    m = runInRe.match(t)
    if not m:
        return t, ""

    first = m.group(1)
    if numbered and not numberedRe.match(first):
        return t, ""
    if not numbered and not namedHeadings.fullmatch(first.strip()):
        return t, ""
    return first.strip(), m.group(2).strip()


def hasThreeLetters(text):
    return re.search(r"[A-Za-z]{3}", text) is not None


# başlık gibi görünse de başlık olmayan adlar
def badTitle(title):
    if affiliationRe.search(title) or monthRe.match(title):
        return True
    # "S0AQZRJ0" gibi şekil içindeki kodlar
    if re.fullmatch(r"(?=.*\d)(?=.*[A-Z])[A-Z0-9]{6,}", title):
        return True
    # tablo satırı: "2 Helpfulness of the answer How helpful is this answer...?"
    if "?" in title and len(title) > 60:
        return True
    return False


# satır bir başlık mı; başlıksa seviyesini, numarasını ve adını döndür
# paper: makalede kitap bölümü gibi büyük başlık olmaz, büyük yazı genelde şekil içindeki yazıdır
def headingInfo(s, bodySize, allowAppendix=True, relaxed=False, paper=False):
    info = findHeading(s, bodySize, allowAppendix, relaxed, paper)
    if info and badTitle(info["title"]):
        return None
    return info


def findHeading(s, bodySize, allowAppendix, relaxed, paper):
    t = fixSmallCaps(s["text"])
    t = re.sub(r"^(\d+(?:\.\d+)*)\s*\|\s*", r"\1 ", t)
    if len(t) < 3 or re.search(r"\(\d+(\.\d+)?\)$", t):
        return None

    rest = ""
    if namedHeadings.match(t) or re.match(r"^(?:\d+|[A-Z])(?:\.\d+)*\.?\s+[A-Z]", t):
        isNamed = namedHeadings.match(t) is not None
        first, rest = splitRunIn(t, not isNamed)
        if rest:
            looksLikeHeading = False
            if s["bold"] or s["size"] >= bodySize * 1.12:
                looksLikeHeading = True
            elif namedHeadings.fullmatch(first):
                looksLikeHeading = True
            elif re.match(r"^\d+(\.\d+)+\s", first):
                looksLikeHeading = True

            if looksLikeHeading:
                headingLine = dict(s)
                headingLine["text"] = first
                headingLine["bold"] = True
                parsed = headingInfo(headingLine, bodySize, allowAppendix, relaxed, paper)
                if parsed:
                    parsed["kalan"] = rest
                    return parsed
        rest = ""

    if len(t) > 110:
        return None

    # gevşek mod: kalın olmayan başlıkları da yakalamaya çalış
    if relaxed and re.match(r"^\d+\.\d+(\.\d+)*\s+[A-Z][^.]{2,70}\.$", t):
        t = t[:-1]
    if relaxed and len(t) <= 80 and not t.endswith((".", ",", ";")) and s["med_size"] >= bodySize * 0.95:
        docName = re.sub(r"^(?:\d+|[IVX]+)\.?\s+", "", t)
        if docName.isupper():
            niceName = docName.title()
        else:
            niceName = docName
        if len(docName) < 40 and namedHeadings.fullmatch(niceName):
            return {"level": 1, "number": "", "title": niceName}

        for pattern, level in ((romanRe, 1), (letterRe, 2), (numberRe, None)):
            m = pattern.match(t)
            if m and hasThreeLetters(m.group(2)):
                number = m.group(1)
                if level is None:
                    return {"level": number.count(".") + 1, "number": number, "title": m.group(2)}
                return {"level": level, "number": "", "title": f"{number}. {m.group(2)}"}

    highlighted = s["bold"] or s["size"] >= bodySize * 1.12
    if not highlighted:
        return None

    # çok büyük yazı: bölüm başlığı (kitap bölümü gibi)
    if s["med_size"] >= bodySize * 1.6 and not paper:
        return {"level": 0, "number": "", "title": t}

    m = numberedRe.match(t)
    if m and hasThreeLetters(m.group(2)) and not t.endswith("."):
        number = m.group(1)
        if re.fullmatch(r"[A-Z]", number) and not allowAppendix:
            return None
        return {"level": number.count(".") + 1, "number": number, "title": m.group(2)}

    if namedHeadings.match(t) and len(t) < 60:
        return {"level": 1, "number": "", "title": t}
    if s["bold"] and s["med_size"] >= bodySize * 1.3 and len(t) < 80 and hasThreeLetters(t):
        return {"level": 1, "number": "", "title": t}
    return None


# başlık iki satıra bölünmüşse ikinci satır da başlığa eklenmeli mi
def continuesTitle(current, s, b, bodySize):
    if not current or current["satirlar"] or not current.get("satir") or b:
        return False

    last = current["satir"]
    if s["page"] != last["page"] or s["bold"] != last["bold"]:
        return False
    if abs(s["med_size"] - last["med_size"]) >= 0.3:
        return False
    if not (0 < s["top"] - last["bottom"] < s["size"]):
        return False
    if len(s["text"]) >= 80:
        return False
    if current.get("kalanli") or len(current["title"]) >= 90:
        return False
    if s["bold"] or s["med_size"] >= bodySize * 1.12:
        return True
    return False
