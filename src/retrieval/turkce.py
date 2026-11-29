"""
Türkçe metin işleme – BM25 için kelime ayırma.

1) Türkçe küçültme (İ->i, I->ı) ve şapkaları kaldırma (hâlinde -> halinde)
2) Kök yerine "ilk 5 harf" (F5 stemming): "kadroya" ve "kadrolarına" -> "kadro"
3) Çok sık geçen bağlaç/soru kelimelerini atma (ve, ile, kaç, hangi ...)
4) Rakamları yazıya da çevirme: "6 gün" sorusu kanundaki "altı gün" ile eşleşsin.
   (Hem soruda hem metinde yapılır; "19" -> "on dokuz", "30" -> "otuz")
5) Sorgu genişletme (sadece soruya): halk dilindeki kelimeye kanundaki karşılığını
   ekler. Örn. "tayin" -> "yer değiştirme". Metinler değişmez.
"""
import re

KOK_UZUNLUK = 5

DURAK = {
    "ve", "veya", "ile", "ya", "da", "de", "ki", "mi", "mı", "mu", "mü",
    "bu", "şu", "o", "bir", "her", "ne", "kaç", "hangi", "nasıl", "kim",
    "için", "gibi", "olarak", "olan", "ise", "ancak", "daha", "en",
    "sonra", "önce", "kadar", "göre",
}

_SAPKA = str.maketrans({"â": "a", "î": "i", "û": "u", "Â": "a", "Î": "i", "Û": "u"})

_BIRLER = ["", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_ONLAR = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]

# halk dili -> kanun dili (sadece soruya eklenir)
ESANLAM = [
    (r"\btayin", "yer değiştirme atama"),
    (r"\bkadroya geç", "kadrolarına atanır"),
    (r"\bmaaş", "aylık"),
    (r"\bmüdür", "yönetici"),
    (r"\bistifa", "çekilme"),
    (r"\b(?:gelmez|gelmeme|devamsızlık)", "katılmamak"),
    (r"\bişten çıkar", "memurluktan çıkarma"),
]


def turkce_kucult(metin):
    metin = metin.replace("İ", "i").replace("I", "ı")
    metin = metin.lower().replace("i̇", "i")
    return metin.translate(_SAPKA)


def sayi_yazi(n):
    """0-999 arası sayıyı Türkçe yazıya çevirir: 19 -> 'on dokuz'."""
    if n == 0:
        return "sıfır"
    yuz, kalan = divmod(n, 100)
    on, bir = divmod(kalan, 10)
    parca = []
    if yuz:
        parca.append(("" if yuz == 1 else _BIRLER[yuz] + " ") + "yüz")
    if on:
        parca.append(_ONLAR[on])
    if bir:
        parca.append(_BIRLER[bir])
    return " ".join(parca)


def tokenize(metin):
    kelimeler = []
    for k in re.findall(r"[a-zçğıöşü0-9]+", turkce_kucult(metin)):
        if k in DURAK:
            continue
        kelimeler.append(k[:KOK_UZUNLUK])
        if k.isdigit() and len(k) <= 3:
            kelimeler.extend(w[:KOK_UZUNLUK] for w in sayi_yazi(int(k)).split())
    return kelimeler


def sorgu_genislet(soru):
    """Soruya, içindeki halk dili kelimelerin kanundaki karşılığını ekler."""
    kucuk = turkce_kucult(soru)
    ekler = [ek for kalip, ek in ESANLAM if re.search(kalip, kucuk)]
    return soru + (" " + " ".join(ekler) if ekler else "")
