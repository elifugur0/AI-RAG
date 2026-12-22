import random
import re
from pathlib import Path

phraseFolder = Path(__file__).parent / "phrases"

trLetters = set("çğıöşüÇĞİÖŞÜ")

# "anlamadım", "tekrar anlat" gibi tekrar anlatma istekleri
retryPattern = (
    r"anlamad|anlayamad|anlaşılmad|kafam karıştı|sadeleştir"
    r"|(tekrar|bir daha|yeniden|baştan) (anlat|açıkla)"
    r"|(başka|farklı) (bir )?(şekilde|yoldan|türlü) (anlat|açıkla)"
    r"|daha (basit|sade|kolay|anlaşılır) (bir şekilde )?(anlat|açıkla)"
    r"|basitçe (anlat|açıkla)"
    r"|(didn'?t|don'?t|did not|do not) (get|understand)"
    r"|i'?m confused|that'?s confusing|not clear"
    r"|explain (it |that |this )?(again|differently|more simply|another way)"
    r"|in (simpler|plain|other) (terms|words)|simplify"
)


def readPhrases(language, name):
    path = phraseFolder / language / f"{name}.txt"
    phrases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            phrases.append(line)
    return phrases


phrases = {}
for language in ("tr", "en"):
    phrases[language] = {
        "greetings": readPhrases(language, "greetings"),
        "retryGreetings": readPhrases(language, "retryGreetings"),
        "closings": readPhrases(language, "closings"),
    }


def isRetry(question):
    if re.search(retryPattern, str(question).lower()):
        return True
    return False


# cevap türkçe mi ingilizce mi
def answerLanguage(answer):
    for ch in answer:
        if ch in trLetters:
            return "tr"
    return "en"


# cevabın başına karşılama, sonuna kapanış cümlesi ekle
def addPhrases(result, retry=False):
    if not result.get("answerable"):
        return result

    answer = result.get("answer", "")
    language = answerLanguage(answer)

    if retry:
        greeting = random.choice(phrases[language]["retryGreetings"])
    else:
        greeting = random.choice(phrases[language]["greetings"])
    closing = random.choice(phrases[language]["closings"])

    newResult = dict(result)
    newResult["greeting"] = greeting
    newResult["closing"] = closing
    newResult["answer"] = greeting + "\n\n" + answer + "\n\n" + closing
    return newResult
