"""
BM25 için kelime ayırma (Türkçe + İngilizce).

Kaynaklarımız İngilizce, sorular Türkçe ya da İngilizce gelebilir. BM25 tarafına
hem kullanıcının orijinal sorusu hem de GPT'nin İngilizce teknik terimlerle
yazdığı arama metni gider. Bu yüzden iki dili de aynı fonksiyonla işliyoruz:

1) Küçültme: Türkçe harfler (İ->i, I->ı) doğru küçültülür, sonra ı -> i yapılır.
   Böylece İngilizce "Input" kelimesi "ınput" değil "input" olur. Aynı kural hem
   soruya hem metne uygulandığı için Türkçe kelimeler de birbiriyle eşleşir.
2) Durak kelimeler: iki dilin çok sık geçen kelimeleri (ve, ile, the, of, is ...)
   atılır, çünkü aramaya bir katkıları yok.
3) Kök bulma:
   - Türkçe harf (ç, ğ, ö, ş, ü) içeren kelimeler: "ilk 5 harf" (F5) yöntemi.
     "öğrenme" ve "öğrenmesi" -> "ogren" gibi.
   - Diğer kelimeler (çoğunlukla İngilizce): yaygın ekler atılır.
     "models" -> "model", "training" -> "train", "embeddings" -> "embedd".
"""
import re

KOK_UZUNLUK = 5

DURAK = {
    # Türkçe
    "ve", "veya", "ile", "ya", "da", "de", "ki", "mi", "mu", "bu", "su", "o",
    "bir", "her", "ne", "kac", "hangi", "nasil", "kim", "icin", "gibi", "olarak",
    "olan", "ise", "ancak", "daha", "en", "sonra", "once", "kadar", "gore",
    "nedir", "neden", "nelerdir",
    # İngilizce
    "the", "a", "an", "of", "and", "or", "to", "in", "on", "for", "with", "by",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "these",
    "those", "as", "at", "from", "we", "our", "can", "how", "what", "why", "which",
    "do", "does", "not", "than", "such", "into", "also", "has", "have", "they",
}

_TURKCE_HARF = set("çğöşü")

# Uzundan kısaya: önce en uzun eşleşen ek atılır
_EKLER = ("izations", "ization", "ational", "ations", "ation", "ments", "ment",
          "ities", "ity", "ings", "ing", "ers", "er", "ies", "ed", "es", "ly", "s")


def kucult(metin):
    metin = metin.replace("İ", "i").replace("I", "ı").lower().replace("i̇", "i")
    for a, b in (("ı", "i"), ("â", "a"), ("î", "i"), ("û", "u")):
        metin = metin.replace(a, b)
    return metin


# eski ad (başka dosyalar kullanıyorsa bozulmasın)
turkce_kucult = kucult


def ingilizce_kok(k):
    for ek in _EKLER:
        if k.endswith(ek) and len(k) - len(ek) >= 3:
            k = k[: -len(ek)]
            if ek == "ies":
                k += "y"
            break
    return k


def tokenize(metin):
    kelimeler = []
    for k in re.findall(r"[a-zçğöşü0-9]+", kucult(metin)):
        if k in DURAK or len(k) < 2 and not k.isdigit():
            continue
        if k.isdigit():
            kelimeler.append(k)
        elif _TURKCE_HARF & set(k):
            kelimeler.append(k[:KOK_UZUNLUK])
        else:
            kelimeler.append(ingilizce_kok(k))
    return kelimeler
