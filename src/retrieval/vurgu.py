"""
Cevaptaki bir cümlenin kaynak PDF'te tam olarak hangi cümleden geldiğini bulup
o cümleyi sarı fosforla işaretler.

Akış:
  1. Kaynak parçanın (chunk) metni cümlelere bölünür.
  2. Cevaptaki (Türkçe) cümleye anlamca en yakın 1-2 kaynak cümlesi, sitenin
     kendi embedding modeliyle (fine-tune edilmiş bge-m3, çok dilli) bulunur.
     GPT kullanılmaz, ek maliyet yok.
  3. Bu cümle PDF sayfasında aranır (harf dizisi eşleştirme: satır sonu
     tirelemeleri, boşluk ve noktalama farkları sorun olmaz) ve üstüne
     highlight eklenir.
  4. İşaretli PDF bellekte tutulur, arayüzdeki okuyucu onu açar.
"""
import re
import unicodedata
import uuid
from collections import OrderedDict

# Cevap cümlesi ile kaynak cümlesi arasındaki en düşük benzerlik.
# Bunun altında "emin değilim" deyip boyamıyoruz, sadece sayfayı açıyoruz.
BENZERLIK_ESIGI = 0.32   # 4 Ara 2026 ölçümü: doğru eşleşmeler 0.43-0.65, alakasızlar en çok 0.22
# En iyi cümleye bu kadar yakın skorlu ikinci cümle de boyanır
# (cevap iki kaynak cümlesini birleştirmişse).
IKINCI_CUMLE_PAYI = 0.10

_ONBELLEK = OrderedDict()   # vurgu_id -> pdf baytları
_ONBELLEK_BOYUT = 12


# ---------------------------------------------------------------- metin işleri
def _norm(metin):
    """Sadece harf ve rakamlar, küçük harf: 'Fig‐ ure 1,' -> 'figure1'."""
    metin = unicodedata.normalize("NFKC", str(metin)).lower()
    return "".join(ch for ch in metin if ch.isalnum())


def cumlelere_bol(metin):
    """Parça metnini cümlelere böl (baştaki '[Kaynak | Bölüm | s. x]' başlığı atılır)."""
    satirlar = str(metin or "").split("\n")
    if satirlar and satirlar[0].startswith("[") and satirlar[0].rstrip().endswith("]"):
        satirlar = satirlar[1:]
    metin = re.sub(r"\s+", " ", " ".join(satirlar)).strip()
    # Sayfa sonundaki dipnotlar cümlenin ortasına karışmış olabilir:
    # "Critically, this 2 They represent ... weights. 3 An inevitability ... tasks. guarantees that ..."
    # -> rakamla başlayan kısa cümle + ardından küçük harfle devam eden metin = araya girmiş dipnot
    while True:
        yeni_metin = re.sub(r"\s\d{1,2}\s+[A-Z][^.!?]{2,160}[.!?](?=\s+[a-z])", "", metin)
        if yeni_metin == metin:
            break
        metin = yeni_metin
    # "et al.", "e.g.", "Fig." gibi kısaltmalardan sonra cümle bölünmesin
    korunan = re.sub(r"\b(et al|e\.g|i\.e|Fig|Figs|Eq|Eqs|Sec|vs|cf|resp|approx|No)\.", lambda m: m.group(0)[:-1] + "§", metin)
    # Büyük harfle başlayan yeni cümleden ya da (sayfa/şekil geçişinde kopup gelen) küçük harfli
    # parçadan önce böl: "...rather than overfitting. although models did ..." iki ayrı cümledir.
    parcalar = [p.replace("§", ".") for p in
                re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“‘])|(?<=[a-z]{4}[.!?])\s+(?=[a-z])", korunan)]
    cumleler = []
    for p in parcalar:
        p = p.strip()
        if len(p.split()) >= 5:
            cumleler.append(p)
        elif cumleler and p:            # çok kısa parçayı öncekine ekle ("e.g." gibi)
            cumleler[-1] += " " + p
    return cumleler


def cumle_skorlari(cevap_cumlesi, kaynak_cumleleri, model):
    """Her kaynak cümlesinin cevap cümlesine benzerliği, büyükten küçüğe: [(cümle, skor), ...]."""
    if not kaynak_cumleleri:
        return []
    vektorler = model.encode([cevap_cumlesi] + kaynak_cumleleri, normalize_embeddings=True)
    skorlar = vektorler[1:] @ vektorler[0]
    return sorted(((c, float(s)) for c, s in zip(kaynak_cumleleri, skorlar)), key=lambda x: -x[1])


def en_yakin_cumleler(cevap_cumlesi, kaynak_cumleleri, model, esik=None):
    """Cevap cümlesine anlamca en yakın kaynak cümleleri: [(cümle, skor), ...]."""
    esik = BENZERLIK_ESIGI if esik is None else esik
    if not kaynak_cumleleri:
        return []
    vektorler = model.encode([cevap_cumlesi] + kaynak_cumleleri, normalize_embeddings=True)
    skorlar = vektorler[1:] @ vektorler[0]
    sira = sorted(range(len(skorlar)), key=lambda i: -skorlar[i])
    en_iyi = sira[0]
    if skorlar[en_iyi] < esik:
        return []
    secilen = [en_iyi]
    if len(sira) > 1 and skorlar[sira[1]] >= skorlar[en_iyi] - IKINCI_CUMLE_PAYI:
        secilen.append(sira[1])
    return [(kaynak_cumleleri[i], float(skorlar[i])) for i in sorted(secilen)]


def _temizle(cumle):
    """Puanlamadan önce kaynak cümlesindeki atıf parantezlerini ve dipnot numaralarını at."""
    c = re.sub(r"\([^()]*\b(?:19|20)\d\d[a-z]?\)", "", cumle)      # (Peters et al., 2018a; ...)
    c = re.sub(r"^\d+\s+", "", c)                                 # baştaki dipnot numarası
    return re.sub(r"\s+", " ", c).strip()


# Reranker (cross-encoder) skorları 0-1 arası. Ölçümle ayarlanacak.
RERANK_ESIGI = 0.30
RERANK_IKINCI_ORAN = 0.90   # ikinci cümle: en iyinin hemen yanındaki cümle olmalı ve en az %90'ı kadar puan almalı
ONCEKI_CUMLE_AGIRLIGI = 0.90  # numara bazen önceki cümleyi de kapsar; ona biraz daha az güven


def sec(cevap_cumleleri, kaynak_cumleleri, embed_model=None, esik=None):
    """
    cevap_cumleleri: [numaranın hemen önündeki cümle, (varsa) ondan önceki cümle]
    Önce reranker (çok dilli cross-encoder) ile puanlar; yüklenemezse embedding'e düşer.
    Dönen: (seçilen [(cümle, skor)], tüm adaylar sıralı [(cümle, skor)], yöntem)
    """
    if not kaynak_cumleleri or not cevap_cumleleri:
        return [], [], None
    temiz = [_temizle(c) for c in kaynak_cumleleri]
    agirliklar = [1.0] + [ONCEKI_CUMLE_AGIRLIGI] * (len(cevap_cumleleri) - 1)
    try:
        import reranker
        model = reranker._model()
    except Exception:
        model = None
    if model is not None:
        yontem, esik = "rerank", (RERANK_ESIGI if esik is None else esik)
        ciftler = [(c, k) for c in cevap_cumleleri for k in temiz]
        ham = model.predict(ciftler, batch_size=16)
        n = len(temiz)
        kendi = [float(ham[i]) for i in range(n)]          # numaranın ait olduğu cümleyle skorlar
        esik_ = RERANK_ESIGI if esik is None else esik
        if max(kendi) >= esik_:
            # Cümle kendisi yeterince eşleşiyorsa önceki cümleye bakma
            # (yoksa önceki cümlenin kaynağı da fazladan boyanıyordu).
            skorlar = kendi
        else:
            skorlar = [max(float(ham[j * n + i]) * agirliklar[j] for j in range(len(cevap_cumleleri))) for i in range(n)]
        ikinci_ok = lambda s2, s1: s2 >= s1 * RERANK_IKINCI_ORAN
    elif embed_model is not None:
        yontem, esik = "embedding", (BENZERLIK_ESIGI if esik is None else esik)
        v = embed_model.encode(list(cevap_cumleleri) + temiz, normalize_embeddings=True)
        cv, kv = v[:len(cevap_cumleleri)], v[len(cevap_cumleleri):]
        skorlar = [max(float(kv[i] @ cv[j]) * agirliklar[j] for j in range(len(cevap_cumleleri))) for i in range(len(temiz))]
        ikinci_ok = lambda s2, s1: s2 >= s1 - IKINCI_CUMLE_PAYI
    else:
        return [], [], None
    sirali = sorted(zip(kaynak_cumleleri, skorlar), key=lambda x: -x[1])
    if sirali[0][1] < esik:
        return [], sirali, yontem
    sira = {c: i for i, c in enumerate(kaynak_cumleleri)}
    secilen = [sirali[0]]
    # İkinci cümle sadece en iyinin hemen öncesi/sonrasıysa (GPT genelde art arda cümleleri birleştirir);
    # aksi halde "LoRA has a number of advantages." gibi genel cümleler de boyanıyordu.
    for aday in sirali[1:3]:
        if (aday[1] >= esik and ikinci_ok(aday[1], sirali[0][1])
                and abs(sira[aday[0]] - sira[sirali[0][0]]) == 1):
            secilen.append(aday)
            break
    return sorted(secilen, key=lambda x: sira[x[0]]), sirali, yontem


# ---------------------------------------------------------------- PDF'te bulma
def _ortak_onek(a, i, b, j):
    n = 0
    while i + n < len(a) and j + n < len(b) and a[i + n] == b[j + n]:
        n += 1
    return n


def kelimelerde_bul(kelimeler, cumle):
    """
    kelimeler: [(x0, y0, x1, y1, yazı, satır_anahtarı), ...] okuma sırasıyla
               (satır_anahtarı'nın ilk elemanı sayfa numarasıdır; iki sayfa birlikte verilebilir).
    Cümleyi harf dizisi olarak parça parça arar: araya dipnot, şekil yazısı ya da sayfa
    numarası girse bile cümlenin kendi parçalarını bulur, aradakileri boyamaz.
    Dönen: {sayfa: [dikdörtgen, ...]} (bulunamazsa None)
    """
    akis, sahip = [], []
    for i, k in enumerate(kelimeler):
        n = _norm(k[4])
        akis.append(n)
        sahip.extend([i] * len(n))
    akis = "".join(akis)
    hedef = _norm(cumle)
    if len(hedef) < 15:
        return None

    PARCA = 14

    def acgozlu(baslangic):
        """baslangic: akistaki ilk parçanın yeri. Cümleyi oradan ileri doğru parça parça örter."""
        araliklar, i, konum, ilk = [], 0, baslangic, None
        while i < len(hedef):
            parca = hedef[i:i + PARCA]
            if len(parca) < 8:
                break
            j = akis.find(parca, konum)
            # ilk parçadan sonra çok uzağa atlama (başka bir yerdeki benzer cümleye kayma)
            if j < 0 or (ilk is not None and j - konum > max(400, len(hedef))):
                i += 6
                continue
            uzunluk = _ortak_onek(akis, j, hedef, i)
            araliklar.append((j, j + uzunluk))
            ilk = j if ilk is None else ilk
            konum, i = j + uzunluk, i + uzunluk
        return araliklar

    # 1) Birebir eşleşme varsa doğrudan onu al
    tam = akis.find(hedef)
    if tam >= 0:
        araliklar = [(tam, tam + len(hedef))]
    else:
        # 2) Parça parça: cümlenin başındaki ifade sayfada birkaç yerde geçebilir
        #    ("a language model" gibi); her olası başlangıçtan dene, en çok örteni seç.
        araliklar = []
        for k in range(0, max(1, len(hedef) - PARCA), 6):
            bas_parca = hedef[k:k + PARCA]
            adaylar, j = [], akis.find(bas_parca)
            while j >= 0 and len(adaylar) < 12:
                adaylar.append(j)
                j = akis.find(bas_parca, j + 1)
            if adaylar:
                for aday in adaylar:
                    a2 = acgozlu(aday)
                    if sum(y - x for x, y in a2) > sum(y - x for x, y in araliklar):
                        araliklar = a2
                break
    kapsanan = sum(b - a for a, b in araliklar)
    if not araliklar or kapsanan < 0.6 * len(hedef):
        return None

    secili = sorted({sahip[x] for a, b in araliklar for x in range(a, b)})
    satirlar = OrderedDict()
    for i in secili:
        x0, y0, x1, y1, _, anahtar = kelimeler[i]
        if anahtar in satirlar:
            r = satirlar[anahtar]
            satirlar[anahtar] = (min(r[0], x0), min(r[1], y0), max(r[2], x1), max(r[3], y1))
        else:
            satirlar[anahtar] = (x0, y0, x1, y1)
    sonuc = OrderedDict()
    for anahtar, r in satirlar.items():
        sonuc.setdefault(anahtar[0], []).append(r)
    return sonuc


def _fitz_kelimeleri(sayfa, no):
    # (x0, y0, x1, y1, kelime, blok_no, satır_no, kelime_no) -> satır anahtarı (sayfa, blok, satır)
    return [(w[0], w[1], w[2], w[3], w[4], (no, w[5], w[6])) for w in sayfa.get_text("words")]


def vurgula(pdf_yolu, cumleler, sayfa_bas, sayfa_son):
    """
    Cümleleri PDF'te (parçanın sayfa aralığında, ±1 sayfa payla) bulup işaretler.
    Sayfa sonunda bölünen cümleler için iki sayfa birlikte de denenir.
    Dönen: (vurgu_id, kesitteki sayfa, asıl sayfa) ya da (None, None, None)
    """
    import fitz  # pymupdf

    with fitz.open(pdf_yolu) as belge:
        n = len(belge)
        s1 = max(1, int(sayfa_bas or 1))
        s2 = min(n, int(sayfa_son or s1))
        adaylar = list(range(s1, s2 + 1)) + [p for p in (s1 - 1, s2 + 1) if 1 <= p <= n]
        kelime = {}

        def kel(p):
            if p not in kelime:
                kelime[p] = _fitz_kelimeleri(belge[p - 1], p)
            return kelime[p]

        ilk_sayfa = None
        isaretli = set()
        for cumle in cumleler:
            bulunan = None
            for p in adaylar:                       # önce tek sayfa
                bulunan = kelimelerde_bul(kel(p), cumle)
                if bulunan:
                    break
            if not bulunan:                         # sonra sayfa sonunda bölünmüş hali
                for p in range(max(1, s1 - 1), min(n, s2 + 1)):
                    bulunan = kelimelerde_bul(kel(p) + kel(p + 1), cumle)
                    if bulunan:
                        break
            if not bulunan:
                continue
            for p, kutular in bulunan.items():
                belge[p - 1].add_highlight_annot([fitz.Rect(k) for k in kutular])
                isaretli.add(p)
            ilk_sayfa = ilk_sayfa or min(bulunan)
        if ilk_sayfa is None:
            return None, None, None
        # Panele bütün kitap değil, sadece işaretli sayfalar ve birer komşu sayfa gider:
        # 278 sayfalık CS229'u tarayıcı her seferinde baştan yüklüyordu (yavaş açılma).
        bas, son = max(1, min(isaretli) - 1), min(n, max(isaretli) + 1)
        belge.select(list(range(bas - 1, son)))
        veri = belge.tobytes(garbage=3, deflate=True)

    vurgu_id = uuid.uuid4().hex[:12]
    _ONBELLEK[vurgu_id] = veri
    while len(_ONBELLEK) > _ONBELLEK_BOYUT:
        _ONBELLEK.popitem(last=False)
    # (id, kesitteki sayfa no, asıl PDF'teki sayfa no)
    return vurgu_id, ilk_sayfa - bas + 1, ilk_sayfa


def vurgulu_pdf(vurgu_id):
    return _ONBELLEK.get(vurgu_id)
