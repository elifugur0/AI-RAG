"""
Cevaptaki atıf numaralarını düzenler.

GPT kaynakları, arama sırasına göre verilen numaralarla gösterir ([5], [12], [3]...).
Bu yüzden cevapta numaralar sırasız görünür ve aynı bölümden gelen iki parça
(ör. bulunan parça + komşu parçası) iki ayrı numara alıp aynı yeri gösterebilir.

Burada:
  1. Aynı belgenin aynı bölümünden gelen parçalar tek kaynakta birleştirilir
     (metinleri parça sırasıyla eklenir, sayfa aralığı genişletilir).
  2. Numaralar cevapta ilk geçiş sırasına göre 1, 2, 3... diye yeniden verilir.
  3. Yan yana numaralar sıralanır ve tekrarlar atılır: "[3][1][3]" -> "[1][3]".
  4. Kaynak listesi yeni sıraya göre dizilir: önce atıf alanlar (numara = sıra),
     sonra atıf almayan ama bakılan bölümler.

GPT çağrısı yoktur; sadece metin işlemi.
"""
import re

_ATIF = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_KUME = re.compile(r"(?:\[\d+\][ \t]*)+")


def _anahtar(k):
    bolum = k.get("section_id") or k.get("section") or f"sayfa{k.get('page_start')}"
    return (k.get("doc_id"), bolum)


def kaynaklari_grupla(kaynaklar):
    """Aynı bölümün parçalarını birleştirir. Dönen: (gruplar, eski_sira -> grup_no)."""
    gruplar, harita, grup_no = [], {}, []
    for k in kaynaklar:
        a = _anahtar(k)
        if a not in harita:
            harita[a] = len(gruplar)
            gruplar.append({**k, "_parcalar": []})
        g = gruplar[harita[a]]
        grup_no.append(harita[a])
        metin = str(k.get("text") or "")
        if metin and all(metin != p[1] for p in g["_parcalar"]):
            g["_parcalar"].append((k.get("part") or 99, metin))
        for alan, kucuk in (("page_start", True), ("page_end", False)):
            v = k.get(alan)
            if v and (not g.get(alan) or (v < g[alan] if kucuk else v > g[alan])):
                g[alan] = v
    for g in gruplar:
        g["text"] = "\n\n".join(m for _, m in sorted(g.pop("_parcalar"), key=lambda x: x[0]))
    return gruplar, grup_no


def atiflari_duzenle(cevap, kaynaklar):
    """Dönen: (yeni_cevap, yeni_kaynaklar, atif_sayisi)."""
    gruplar, grup_no = kaynaklari_grupla(kaynaklar)
    # "[2, 5]" -> "[2][5]"
    cevap = _ATIF.sub(lambda m: "".join(f"[{n.strip()}]" for n in re.split(r"[,;]", m.group(1))), str(cevap or ""))

    yeni_no = {}   # grup -> yeni numara

    def grup(n):
        n = int(n)
        return grup_no[n - 1] if 1 <= n <= len(grup_no) else None

    for m in re.finditer(r"\[(\d+)\]", cevap):
        g = grup(m.group(1))
        if g is not None and g not in yeni_no:
            yeni_no[g] = len(yeni_no) + 1

    def kume_duzelt(m):
        sonda = m.group(0)[len(m.group(0).rstrip(" \t")):]
        numaralar = sorted({yeni_no[g] for n in re.findall(r"\d+", m.group(0))
                            if (g := grup(n)) is not None})
        return "".join(f"[{n}]" for n in numaralar) + sonda

    cevap = _KUME.sub(kume_duzelt, cevap)
    cevap = re.sub(r"[ \t]+([.,;:])", r"\1", cevap)   # numarası atılan yerde kalan boşluk

    atifli = sorted(yeni_no, key=yeni_no.get)
    digerleri = [i for i in range(len(gruplar)) if i not in yeni_no]
    yeni_kaynaklar = [{**gruplar[i], "atif": True} for i in atifli] + \
                     [{**gruplar[i], "atif": False} for i in digerleri]
    return cevap, yeni_kaynaklar, len(atifli)
