"""
Cevaptaki bir cümlenin kaynak PDF'te tam olarak hangi cümleden geldiğini bulup
o cümleyi sarı fosforla işaretler.

Akış:
  1. Kaynak parçanın (chunk) metni cümlelere bölünür.
  2. Cevaptaki (Türkçe) cümleye anlamca en yakın 1-2 kaynak cümlesi bulunur: önce reranker
     (çok dilli cross-encoder), yüklenemezse embedding modeli. GPT kullanılmaz, ek maliyet yok.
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
SIMILARITY_THRESHOLD = 0.32   # 4 Ara 2026 ölçümü: doğru eşleşmeler 0.43-0.65, alakasızlar en çok 0.22
# En iyi cümleye bu kadar yakın skorlu ikinci cümle de boyanır
# (cevap iki kaynak cümlesini birleştirmişse).
SECOND_SENTENCE_MARGIN = 0.10

_CACHE = OrderedDict()   # highlight id -> pdf bytes
_CACHE_SIZE = 12


# ---------------------------------------------------------------- metin işleri
def _norm(content):
    """Sadece harf ve rakamlar, küçük harf: 'Fig‐ ure 1,' -> 'figure1'."""
    content = unicodedata.normalize("NFKC", str(content)).lower()
    return "".join(ch for ch in content if ch.isalnum())


def split_sentences(content):
    """Parça metnini cümlelere böl (baştaki '[Kaynak | Bölüm | s. x]' başlığı atılır)."""
    lines = str(content or "").split("\n")
    if lines and lines[0].startswith("[") and lines[0].rstrip().endswith("]"):
        lines = lines[1:]
    content = re.sub(r"\s+", " ", " ".join(lines)).strip()
    # Sayfa sonundaki dipnotlar cümlenin ortasına karışmış olabilir:
    # "Critically, this 2 They represent ... weights. 3 An inevitability ... tasks. guarantees that ..."
    # -> rakamla başlayan kısa cümle + ardından küçük harfle devam eden metin = araya girmiş dipnot
    while True:
        new_text = re.sub(r"\s\d{1,2}\s+[A-Z][^.!?]{2,160}[.!?](?=\s+[a-z])", "", content)
        if new_text == content:
            break
        content = new_text
    # "et al.", "e.g.", "Fig." gibi kısaltmalardan sonra cümle bölünmesin
    protected = re.sub(r"\b(et al|e\.g|i\.e|Fig|Figs|Eq|Eqs|Sec|vs|cf|resp|approx|No)\.", lambda m: m.group(0)[:-1] + "§", content)
    # Büyük harfle başlayan yeni cümleden ya da (sayfa/şekil geçişinde kopup gelen) küçük harfli
    # parçadan önce böl: "...rather than overfitting. although models did ..." iki ayrı cümledir.
    pieces = [p.replace("§", ".") for p in
                re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“‘])|(?<=[a-z]{4}[.!?])\s+(?=[a-z])", protected)]
    sentences = []
    for p in pieces:
        p = p.strip()
        if len(p.split()) >= 5:
            sentences.append(p)
        elif sentences and p:            # çok kısa parçayı öncekine ekle ("e.g." gibi)
            sentences[-1] += " " + p
    return sentences


def _clean(sentence):
    """Puanlamadan önce kaynak cümlesindeki atıf parantezlerini ve dipnot numaralarını at."""
    c = re.sub(r"\([^()]*\b(?:19|20)\d\d[a-z]?\)", "", sentence)      # (Peters et al., 2018a; ...)
    c = re.sub(r"^\d+\s+", "", c)                                 # baştaki dipnot numarası
    return re.sub(r"\s+", " ", c).strip()


# Reranker (cross-encoder) skorları 0-1 arası. Ölçümle ayarlanacak.
RERANK_THRESHOLD = 0.30
RERANK_SECOND_RATIO = 0.90   # ikinci cümle: en iyinin hemen yanındaki cümle olmalı ve en az %90'ı kadar puan almalı
PREVIOUS_SENTENCE_WEIGHT = 0.90  # numara bazen önceki cümleyi de kapsar; ona biraz daha az güven


def select_sentences(answer_sentences, source_sentences, embed_model=None, threshold=None):
    """
    answer_sentences: [numaranın hemen önündeki cümle, (varsa) ondan önceki cümle]
    Önce reranker (çok dilli cross-encoder) ile puanlar; yüklenemezse embedding'e düşer.
    Dönen: (seçilen [(cümle, skor)], tüm adaylar sıralı [(cümle, skor)], yöntem)
    """
    if not source_sentences or not answer_sentences:
        return [], [], None
    clean_lines = [_clean(c) for c in source_sentences]
    weights = [1.0] + [PREVIOUS_SENTENCE_WEIGHT] * (len(answer_sentences) - 1)
    try:
        from retrieval.reranker import get_reranker
        model = get_reranker()
    except Exception:
        model = None
    if model is not None:
        method, threshold = "rerank", (RERANK_THRESHOLD if threshold is None else threshold)
        pairs = [(c, k) for c in answer_sentences for k in clean_lines]
        raw_scores = model.predict(pairs, batch_size=16)
        n = len(clean_lines)
        own = [float(raw_scores[i]) for i in range(n)]          # numaranın ait olduğu cümleyle skorlar
        limit = RERANK_THRESHOLD if threshold is None else threshold
        if max(own) >= limit:
            # Cümle kendisi yeterince eşleşiyorsa önceki cümleye bakma
            # (yoksa önceki cümlenin kaynağı da fazladan boyanıyordu).
            scored = own
        else:
            scored = [max(float(raw_scores[j * n + i]) * weights[j] for j in range(len(answer_sentences))) for i in range(n)]
        second_ok = lambda s2, s1: s2 >= s1 * RERANK_SECOND_RATIO
    elif embed_model is not None:
        method, threshold = "embedding", (SIMILARITY_THRESHOLD if threshold is None else threshold)
        v = embed_model.encode(list(answer_sentences) + clean_lines, normalize_embeddings=True)
        cv, kv = v[:len(answer_sentences)], v[len(answer_sentences):]
        scored = [max(float(kv[i] @ cv[j]) * weights[j] for j in range(len(answer_sentences))) for i in range(len(clean_lines))]
        second_ok = lambda s2, s1: s2 >= s1 - SECOND_SENTENCE_MARGIN
    else:
        return [], [], None
    ordered = sorted(zip(source_sentences, scored), key=lambda x: -x[1])
    if ordered[0][1] < threshold:
        return [], ordered, method
    order = {c: i for i, c in enumerate(source_sentences)}
    chosen = [ordered[0]]
    # İkinci cümle sadece en iyinin hemen öncesi/sonrasıysa (GPT genelde art arda cümleleri birleştirir);
    # aksi halde "LoRA has a number of advantages." gibi genel cümleler de boyanıyordu.
    for candidate in ordered[1:3]:
        if (candidate[1] >= threshold and second_ok(candidate[1], ordered[0][1])
                and abs(order[candidate[0]] - order[ordered[0][0]]) == 1):
            chosen.append(candidate)
            break
    return sorted(chosen, key=lambda x: order[x[0]]), ordered, method


# ---------------------------------------------------------------- PDF'te bulma
def _common_prefix(a, i, b, j):
    n = 0
    while i + n < len(a) and j + n < len(b) and a[i + n] == b[j + n]:
        n += 1
    return n


def find_in_words(words, sentence):
    """
    words: [(x0, y0, x1, y1, text, line_key), ...] okuma sırasıyla
               (line_key'in ilk elemanı sayfa numarasıdır; iki sayfa birlikte verilebilir).
    Cümleyi harf dizisi olarak parça parça arar: araya dipnot, şekil yazısı ya da sayfa
    numarası girse bile cümlenin kendi parçalarını bulur, aradakileri boyamaz.
    Dönen: {sayfa: [dikdörtgen, ...]} (bulunamazsa None)
    """
    stream, owner = [], []
    for i, k in enumerate(words):
        n = _norm(k[4])
        stream.append(n)
        owner.extend([i] * len(n))
    stream = "".join(stream)
    target = _norm(sentence)
    if len(target) < 15:
        return None

    PASSAGE = 14

    def greedy(begin):
        """begin: akıştaki ilk parçanın yeri. Cümleyi oradan ileri doğru parça parça örter."""
        ranges, i, position, first = [], 0, begin, None
        while i < len(target):
            piece = target[i:i + PASSAGE]
            if len(piece) < 8:
                break
            j = stream.find(piece, position)
            # ilk parçadan sonra çok uzağa atlama (başka bir yerdeki benzer cümleye kayma)
            if j < 0 or (first is not None and j - position > max(400, len(target))):
                i += 6
                continue
            length = _common_prefix(stream, j, target, i)
            ranges.append((j, j + length))
            first = j if first is None else first
            position, i = j + length, i + length
        return ranges

    # 1) Birebir eşleşme varsa doğrudan onu al
    full = stream.find(target)
    if full >= 0:
        ranges = [(full, full + len(target))]
    else:
        # 2) Parça parça: cümlenin başındaki ifade sayfada birkaç yerde geçebilir
        #    ("a language model" gibi); her olası başlangıçtan dene, en çok örteni seç.
        ranges = []
        for k in range(0, max(1, len(target) - PASSAGE), 6):
            first_part = target[k:k + PASSAGE]
            candidates, j = [], stream.find(first_part)
            while j >= 0 and len(candidates) < 12:
                candidates.append(j)
                j = stream.find(first_part, j + 1)
            if candidates:
                for candidate in candidates:
                    a2 = greedy(candidate)
                    if sum(y - x for x, y in a2) > sum(y - x for x, y in ranges):
                        ranges = a2
                break
    covered = sum(b - a for a, b in ranges)
    if not ranges or covered < 0.6 * len(target):
        return None

    selected = sorted({owner[x] for a, b in ranges for x in range(a, b)})
    lines = OrderedDict()
    for i in selected:
        x0, y0, x1, y1, _, cache_key = words[i]
        if cache_key in lines:
            r = lines[cache_key]
            lines[cache_key] = (min(r[0], x0), min(r[1], y0), max(r[2], x1), max(r[3], y1))
        else:
            lines[cache_key] = (x0, y0, x1, y1)
    outcome = OrderedDict()
    for cache_key, r in lines.items():
        outcome.setdefault(cache_key[0], []).append(r)
    return outcome


def _page_words(page, num):
    # (x0, y0, x1, y1, kelime, blok_no, satır_no, kelime_no) -> satır anahtarı (sayfa, blok, satır)
    return [(w[0], w[1], w[2], w[3], w[4], (num, w[5], w[6])) for w in page.get_text("words")]


def highlight_pdf(pdf_path, sentences, page_from, page_to):
    """
    Cümleleri PDF'te (parçanın sayfa aralığında, ±1 sayfa payla) bulup işaretler.
    Sayfa sonunda bölünen cümleler için iki sayfa birlikte de denenir.
    Dönen: (highlight_id, kesitteki sayfa, asıl sayfa) ya da (None, None, None)
    """
    import fitz  # pymupdf

    with fitz.open(pdf_path) as doc:
        n = len(doc)
        s1 = max(1, int(page_from or 1))
        s2 = min(n, int(page_to or s1))
        candidates = list(range(s1, s2 + 1)) + [p for p in (s1 - 1, s2 + 1) if 1 <= p <= n]
        word = {}

        def words_of(p):
            if p not in word:
                word[p] = _page_words(doc[p - 1], p)
            return word[p]

        first_page = None
        marked = set()
        for sentence in sentences:
            found = None
            for p in candidates:                       # önce tek sayfa
                found = find_in_words(words_of(p), sentence)
                if found:
                    break
            if not found:                         # sonra sayfa sonunda bölünmüş hali
                for p in range(max(1, s1 - 1), min(n, s2 + 1)):
                    found = find_in_words(words_of(p) + words_of(p + 1), sentence)
                    if found:
                        break
            if not found:
                continue
            for p, boxes in found.items():
                doc[p - 1].add_highlight_annot([fitz.Rect(k) for k in boxes])
                marked.add(p)
            first_page = first_page or min(found)
        if first_page is None:
            return None, None, None
        # Panele bütün kitap değil, sadece işaretli sayfalar ve birer komşu sayfa gider:
        # 278 sayfalık CS229'u tarayıcı her seferinde baştan yüklüyordu (yavaş açılma).
        first, last = max(1, min(marked) - 1), min(n, max(marked) + 1)
        doc.select(list(range(first - 1, last)))
        data = doc.tobytes(garbage=3, deflate=True)

    highlight_id = uuid.uuid4().hex[:12]
    _CACHE[highlight_id] = data
    while len(_CACHE) > _CACHE_SIZE:
        _CACHE.popitem(last=False)
    # (id, kesitteki sayfa no, asıl PDF'teki sayfa no)
    return highlight_id, first_page - first + 1, first_page


def highlighted_pdf(highlight_id):
    return _CACHE.get(highlight_id)
