"""
Yapay Zeka Kaynak Asistanı – web sunucusu

Çalıştırma (proje klasöründe, venv açıkken):
    python app.py
Tarayıcıda:  http://127.0.0.1:5001

- "/"         -> sohbet ekranı (templates/index.html, düz HTML + JavaScript)
- "/api/sor"  -> soruyu alır, RAG sistemine sorar, cevabı JSON olarak döner
- "/db"       -> soru önbelleği veritabanının içeriği (tablo görünümü, kayıt silme)
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, redirect, render_template, request, send_from_directory

PROJECT_ROOT = Path(__file__).resolve().parent
for alt in ("src/retrieval", "src/generation"):
    yol = str(PROJECT_ROOT / alt)
    if yol not in sys.path:
        sys.path.append(yol)

from retrieval_pipeline import DEFAULT_METHOD, ask_question, on_yukle  # noqa: E402
import soru_onbellek  # noqa: E402

app = Flask(__name__)

# Arayüze gönderilecek kaynak alanları (skorlar vb. gerekmez)
KAYNAK_ALANLARI = ("doc_id", "source_name", "source_type", "section", "section_id",
                   "page_start", "page_end", "part", "part_count", "text")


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
        "retrieved_labels": sonuc.get("retrieved_labels", []),
        "arama_sorgusu": sonuc.get("arama_sorgusu"),
        "tam_soru": sonuc.get("tam_soru"),
        "onbellek": sonuc.get("onbellek"),  # kayıtlı cevaptan geldiyse dolu
    })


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
