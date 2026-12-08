"""
Yapay Zeka Kaynak Asistanı – web sunucusu

Çalıştırma (proje klasöründe, venv açıkken):
    python app.py
Tarayıcıda:  http://127.0.0.1:5001

- "/"         -> sohbet ekranı (templates/index.html, düz HTML + JavaScript)
- "/api/sor"  -> soruyu alır, RAG sistemine sorar, cevabı JSON olarak döner
- "/db"       -> soru önbelleği veritabanının içeriği (tablo görünümü, kayıt silme)
- "/api/kaynaklar"      -> sistemdeki kaynak PDF'lerin listesi (kitaplık bölümü)
- "/pdf/<dosya>"        -> kaynak PDF'in kendisi (sunumda açıp birlikte bakmak için)
- "/kapak/<doc_id>.png" -> PDF'in ilk sayfasından küçük kapak görseli
- "/api/vurgu"          -> cevaptaki cümlenin kaynak PDF'te geldiği cümleyi bulup fosforla işaretler
- "/vurgulu/<id>.pdf"   -> işaretlenmiş PDF
"""
import json
import sys
from collections import Counter
from pathlib import Path

from flask import Flask, Response, jsonify, redirect, render_template, request, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parent
for alt in ("src/retrieval", "src/generation"):
    yol = str(PROJECT_ROOT / alt)
    if yol not in sys.path:
        sys.path.append(yol)

from retrieval_pipeline import DATASETS, DEFAULT_METHOD, MODEL_NAME, arama_teshis, ask_question, get_model, on_yukle  # noqa: E402
import soru_onbellek  # noqa: E402
import vurgu  # noqa: E402

app = Flask(__name__)

# Arayüze gönderilecek kaynak alanları (skorlar vb. gerekmez)
KAYNAK_ALANLARI = ("doc_id", "source_name", "source_type", "file", "section", "section_id",
                   "page_start", "page_end", "part", "part_count", "text", "atif")


@app.get("/")
def anasayfa():
    # Jinja ile değil, olduğu gibi gönderiyoruz (sayfadaki JavaScript'e dokunulmasın)
    return send_from_directory(PROJECT_ROOT / "templates", "index.html")


@app.post("/api/sor")
def sor():
    soru = ((request.get_json(silent=True) or {}).get("soru") or "").strip()
    if not soru:
        return jsonify({"hata": "Soru boş. Bir soru yazıp tekrar gönder."}), 400
    if len(soru) > 1000:
        return jsonify({"hata": "Soru çok uzun. En fazla 1000 karakter yaz."}), 400

    # Sohbet bağlamı: son 2 soru-cevap (arayüz gönderir)
    gecmis = (request.get_json(silent=True) or {}).get("gecmis") or []
    if not isinstance(gecmis, list):
        gecmis = []
    gecmis = [g for g in gecmis[-2:] if isinstance(g, dict)]

    try:
        sonuc = ask_question(question=soru, chunking_method=DEFAULT_METHOD, gecmis=gecmis)
    except Exception as hata:  # GPT/Qdrant hatası arayüzü çökertmesin
        app.logger.exception("Soru cevaplanırken hata")
        return jsonify({"hata": f"Cevap üretilemedi ({type(hata).__name__})"}), 500

    kaynaklar = [{k: s.get(k) for k in KAYNAK_ALANLARI} for s in sonuc.get("sources", [])]
    return jsonify({
        "answerable": sonuc.get("answerable", False),
        "answer": sonuc.get("answer", ""),
        "reason": sonuc.get("reason", ""),
        "sources": kaynaklar,
        "atif_sayisi": sonuc.get("atif_sayisi", 0),
        "bakilan_parca": sonuc.get("bakilan_parca", len(kaynaklar)),
        "retrieved_labels": sonuc.get("retrieved_labels", []),
        "arama_sorgusu": sonuc.get("arama_sorgusu"),
        "tam_soru": sonuc.get("tam_soru"),
        "onbellek": sonuc.get("onbellek"),  # kayıtlı cevaptan geldiyse dolu
    })


PDF_KLASORU = PROJECT_ROOT / "data" / "pdfs"
KAPAK_KLASORU = PROJECT_ROOT / "data" / "kapaklar"
_KAYNAK_LISTESI = None


def kaynak_listesi():
    """Parça dosyasından belge listesini bir kez çıkar (kitaplık bölümü için)."""
    global _KAYNAK_LISTESI
    if _KAYNAK_LISTESI is None:
        parcalar = json.loads((PROJECT_ROOT / "data" / "chunks" / "kaynak_chunks.json").read_text(encoding="utf-8"))
        belgeler = {}
        for c in parcalar:
            b = belgeler.setdefault(c["doc_id"], {
                "doc_id": c["doc_id"], "ad": c.get("source_name"), "tur": c.get("source_type"),
                "yazar": c.get("author"), "yil": c.get("year"), "dosya": c.get("file"),
                "sayfa": 0, "_bolumler": Counter()})
            b["sayfa"] = max(b["sayfa"], c.get("page_end") or c.get("page_start") or 0)
            ust = str(c.get("section") or "").split(" > ")[0].strip()
            if ust and not b["_bolumler"]:
                b["_bolumler"][ust] += 1   # belgenin ilk başlığı = bölüm adı
        for b in belgeler.values():
            # Kitap bölümlerinde (aynı kitabın 7 parçası) hangi bölüm olduğunu göster
            b["bolum"] = b.pop("_bolumler").most_common(1)[0][0] if b["tur"] != "makale" and b["_bolumler"] else None
            b.pop("_bolumler", None)
        sira = {"kitap": 0, "ders notu": 1, "makale": 2}
        _KAYNAK_LISTESI = sorted(belgeler.values(), key=lambda b: (sira.get(b["tur"], 3), b["yil"] or 0, b["doc_id"]))
    return _KAYNAK_LISTESI


@app.get("/api/kaynaklar")
def kaynaklar():
    return jsonify(kaynak_listesi())


@app.get("/pdf/<path:dosya>")
def pdf(dosya):
    return send_from_directory(PDF_KLASORU, dosya, mimetype="application/pdf")


@app.get("/kapak/<doc_id>.png")
def kapak(doc_id):
    """PDF'in ilk sayfasını küçük PNG'ye çevirir; bir kez üretip data/kapaklar'da saklar."""
    belge = next((b for b in kaynak_listesi() if b["doc_id"] == doc_id), None)
    if not belge or not belge["dosya"]:
        return "", 404
    hedef = KAPAK_KLASORU / f"{doc_id}.png"
    if not hedef.exists():
        import fitz  # pymupdf
        KAPAK_KLASORU.mkdir(parents=True, exist_ok=True)
        with fitz.open(PDF_KLASORU / belge["dosya"]) as d:
            d[0].get_pixmap(matrix=fitz.Matrix(0.6, 0.6)).save(hedef)
    return send_from_directory(KAPAK_KLASORU, hedef.name, max_age=86400)


@app.post("/api/vurgu")
def vurgu_api():
    """Cevaptaki bir cümlenin kaynaktaki karşılığını bulup PDF'te işaretle."""
    v = request.get_json(silent=True) or {}
    cumle = str(v.get("cumle") or "").strip()[:800]
    dosya = Path(str(v.get("dosya") or "")).name   # sadece dosya adı (klasör dışına çıkılmasın)
    yol = PDF_KLASORU / dosya
    try:
        sayfa_bas = int(v.get("sayfa_bas") or 1)
        sayfa_son = int(v.get("sayfa_son") or sayfa_bas)
    except (TypeError, ValueError):
        sayfa_bas = sayfa_son = 1
    if not cumle or not dosya or not yol.is_file():
        return jsonify({"vurgu": None, "sayfa": sayfa_bas})
    try:
        model = get_model(DATASETS[DEFAULT_METHOD].get("model", MODEL_NAME))
        kaynak_cumleleri = vurgu.cumlelere_bol(v.get("metin"))
        onceki = str(v.get("onceki") or "").strip()[:800]
        cevap_cumleleri = [cumle] + ([onceki] if onceki else [])
        esik = v.get("esik")   # deneme için: istekte eşik verilirse onu kullan
        esik = float(esik) if isinstance(esik, (int, float)) else None
        secilen, sirali, yontem = vurgu.sec(cevap_cumleleri, kaynak_cumleleri, model, esik)
        adaylar = sirali[:3]   # eşiği ayarlamak için terminalde ve yanıtta görünsün
        print(f"[vurgu] ({yontem}) cevap: {cumle[:70]}")
        for c, skor in adaylar:
            print(f"[vurgu]   {skor:.2f}  {c[:80]}")
        # Ölçüm modu (sadece test betiği için, arayüz kullanmaz): en iyi adayın embedding benzerliği de dönsün
        olcum = None
        if v.get("olcum") and sirali:
            olcum = {c: s for c, s in vurgu.cumle_skorlari(cumle, [c for c, _ in sirali[:3]], model)}
        if not secilen:
            print("[vurgu]   -> eşiğin altında, sadece sayfa açılıyor")
            if olcum is not None:
                return jsonify({"vurgu": None, "sayfa": sayfa_bas, "adaylar": adaylar, "yontem": yontem, "embedding": olcum})
            return jsonify({"vurgu": None, "sayfa": sayfa_bas, "adaylar": adaylar, "yontem": yontem})
        vurgu_id, sayfa, asil_sayfa = vurgu.vurgula(yol, [c for c, _ in secilen], sayfa_bas, sayfa_son)
    except Exception:
        app.logger.exception("Vurgulama hatası")
        return jsonify({"vurgu": None, "sayfa": sayfa_bas})
    return jsonify({"vurgu": vurgu_id, "sayfa": sayfa or sayfa_bas, "asil_sayfa": asil_sayfa or sayfa_bas,
                    "cumleler": [c for c, _ in secilen], "adaylar": adaylar, "yontem": yontem,
                    **({"embedding": olcum} if olcum is not None else {})})


@app.get("/vurgulu/<vurgu_id>.pdf")
def vurgulu(vurgu_id):
    veri = vurgu.vurgulu_pdf(vurgu_id)
    if veri is None:
        return "", 404
    return Response(veri, mimetype="application/pdf")


@app.get("/api/arama")
def arama_api():
    """Geliştirme için GPT'siz arama teşhisi: /api/arama?soru=...&hedef=Weight Decay&hedef=Dropout"""
    soru = (request.args.get("soru") or "").strip()[:500]
    if not soru:
        return jsonify({"hata": "soru parametresi gerekli"}), 400
    return jsonify(arama_teshis(soru, hedefler=request.args.getlist("hedef")))


@app.get("/db")
def db_sayfasi():
    return render_template("db.html", kayitlar=soru_onbellek.listele(),
                           db_yolu=soru_onbellek.DB_YOLU.relative_to(PROJECT_ROOT),
                           esik=soru_onbellek.ADAY_ESIGI, acik=soru_onbellek.acik_mi())


@app.post("/db/sil/<int:kayit_id>")
def db_kayit_sil(kayit_id):
    soru_onbellek.sil(kayit_id)
    return redirect("/db")


@app.post("/db/temizle")
def db_temizle():
    soru_onbellek.sil()
    return redirect("/db")


if __name__ == "__main__":
    print(f"Yöntem: {DEFAULT_METHOD}")
    on_yukle()  # embedding modelini şimdi yükle, ilk soru hızlı olsun
    print("Tarayıcıda aç: http://127.0.0.1:5001")
    print("Soru önbelleği:  http://127.0.0.1:5001/db")
    # Mac'te 5000 portunu AirPlay kullandığı için 5001
    app.run(debug=True, use_reloader=False, port=5001)
