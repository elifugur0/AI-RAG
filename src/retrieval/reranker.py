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
            print("Reranker hazır.")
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
