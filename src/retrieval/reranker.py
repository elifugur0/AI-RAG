"""Yeniden sıralama (reranking) adımı.

Hibrit arama (BGE-M3 + BM25) geniş bir aday listesi getirir. Cross-encoder
modeli soruyu ve her adayı BİRLİKTE okuyup "bu metin bu soruyu cevaplıyor mu"
diye puanlar. Kelime eşleşmesine bakmadığı için eş anlamlı / farklı ifade
edilmiş maddeleri de (ör. "kadrolu öğretmenliğe atanan" ~ "öğretmen kadrolarına
atananlar") öne çıkarabilir. Elle eş anlamlı listesi tutmaya gerek kalmaz.
"""
from sentence_transformers import CrossEncoder

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"   # çok dilli, BGE-M3 ile aynı aile, ~2.3 GB
_MODEL = {"m": None, "hata": False}


def _model():
    if _MODEL["m"] is None and not _MODEL["hata"]:
        try:
            print(f"{RERANKER_MODEL} yükleniyor...")
            _MODEL["m"] = CrossEncoder(RERANKER_MODEL, max_length=512)
            print(f"Reranker hazır (cihaz: {_MODEL['m'].model.device}).")
        except Exception as hata:
            print(f"[reranker] yüklenemedi, sıralama RRF ile kalacak: {type(hata).__name__}: {hata}")
            _MODEL["hata"] = True
    return _MODEL["m"]


def yeniden_sirala(soru, adaylar, top_k):
    """adaylar: RRF sonuç listesi (payload['text'] içerir). En iyi top_k tanesini döndürür."""
    model = _model()
    if model is None or not adaylar:
        return adaylar[:top_k]
    ciftler = [(soru, a.get("payload", {}).get("text", "")) for a in adaylar]
    puanlar = model.predict(ciftler, batch_size=8)
    for a, p in zip(adaylar, puanlar):
        a["rerank_score"] = float(p)
    return sorted(adaylar, key=lambda a: a["rerank_score"], reverse=True)[:top_k]


def yeniden_sirala_coklu(gruplar, top_k):
    """
    gruplar: [(soru, adaylar), ...]. Her grubun adaylarını KENDİ sorusuna göre puanlar ama
    hepsini reranker'a TEK pakette verir (alt sorular için: üç ayrı çağrı yerine bir çağrı).
    Dönen: her grup için en iyi top_k aday listesi.
    """
    model = _model()
    if model is None:
        return [a[:top_k] for _, a in gruplar]
    ciftler, sahip = [], []
    for g, (soru, adaylar) in enumerate(gruplar):
        for a in adaylar:
            ciftler.append((soru, a.get("payload", {}).get("text", "")))
            sahip.append((g, a))
    if not ciftler:
        return [[] for _ in gruplar]
    puanlar = model.predict(ciftler, batch_size=16)
    for (g, a), p in zip(sahip, puanlar):
        a["rerank_score"] = float(p)
    return [sorted(a, key=lambda x: x["rerank_score"], reverse=True)[:top_k] for _, a in gruplar]
