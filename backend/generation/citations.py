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

_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")
_CLUSTER_RE = re.compile(r"(?:\[\d+\][ \t]*)+")


def _group_key(k):
    section = k.get("section_id") or k.get("section") or f"page{k.get('page_start')}"
    return (k.get("doc_id"), section)


def group_sources(source_rows):
    """Aynı bölümün parçalarını birleştirir. Dönen: (groups, eski sıra -> grup no)."""
    groups, index_map, group_index = [], {}, []
    for k in source_rows:
        a = _group_key(k)
        if a not in index_map:
            index_map[a] = len(groups)
            groups.append({**k, "_parts": []})
        g = groups[index_map[a]]
        group_index.append(index_map[a])
        content = str(k.get("text") or "")
        if content and all(content != p[1] for p in g["_parts"]):
            g["_parts"].append((k.get("part") or 99, content))
        for field, smaller in (("page_start", True), ("page_end", False)):
            v = k.get(field)
            if v and (not g.get(field) or (v < g[field] if smaller else v > g[field])):
                g[field] = v
    for g in groups:
        g["text"] = "\n\n".join(m for _, m in sorted(g.pop("_parts"), key=lambda x: x[0]))
    return groups, group_index


def renumber_citations(answer_text, source_rows):
    """Dönen: (yeni cevap, yeni kaynaklar, atıf sayısı)."""
    groups, group_index = group_sources(source_rows)
    # "[2, 5]" -> "[2][5]"
    answer_text = _CITATION_RE.sub(lambda m: "".join(f"[{n.strip()}]" for n in re.split(r"[,;]", m.group(1))), str(answer_text or ""))

    new_number = {}   # grup -> yeni numara

    def group_of(n):
        n = int(n)
        return group_index[n - 1] if 1 <= n <= len(group_index) else None

    for m in re.finditer(r"\[(\d+)\]", answer_text):
        g = group_of(m.group(1))
        if g is not None and g not in new_number:
            new_number[g] = len(new_number) + 1

    def fix_cluster(m):
        trailing = m.group(0)[len(m.group(0).rstrip(" \t")):]
        numbers = sorted({new_number[g] for n in re.findall(r"\d+", m.group(0))
                            if (g := group_of(n)) is not None})
        return "".join(f"[{n}]" for n in numbers) + trailing

    answer_text = _CLUSTER_RE.sub(fix_cluster, answer_text)
    answer_text = re.sub(r"[ \t]+([.,;:])", r"\1", answer_text)   # numarası atılan yerde kalan boşluk

    cited = sorted(new_number, key=new_number.get)
    others = [i for i in range(len(groups)) if i not in new_number]
    new_sources = [{**groups[i], "cited": True} for i in cited] + \
                     [{**groups[i], "cited": False} for i in others]
    return answer_text, new_sources, len(cited)
