"""
Soru önbelleği (semantic cache)

Cevaplanan her soru SQLite'a kaydedilir (soru, embedding, cevap, kaynaklar, tarih).
Yeni soru gelince önce kayıtlı sorulara bakılır; anlamca aynı bir soru daha önce
sorulmuşsa chunk'larda yeniden arama yapılmadan kayıtlı cevap döner.

Güvenlik kuralları (konudan bağımsız):
- Sadece cevaplanabilmiş (answerable) sorular kaydedilir.
- Anahtar, sohbet bağlamıyla tamamlanmış (tek başına anlaşılır) sorudur.
- İki aşamalı karar: embedding benzerliği (ADAY_ESIGI) sadece aday bulur; adayın
  gerçekten aynı soru olup olmadığına kısa bir GPT kontrolü karar verir. Çünkü
  embedding "fine-tuning gerekir mi" / "fine-tuning gerekmez mi" gibi zıt soruları
  0.99 benzer bulur (bkz. tests/onbellek_esik_testi.py).
- Soru metni birebir aynıysa GPT kontrolü yapılmaz.
- İki sorudaki sayılar farklıysa ("GPT-2" / "GPT-3", "%15" / "%20") eşleşme sayılmaz.
- Veri seti (chunk dosyası) değişirse eski kayıtlar kullanılmaz (surum alanı).

Kapatmak için:  export SORU_ONBELLEK=0
"""
import json
import os
import re
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_YOLU = PROJECT_ROOT / "data" / "soru_onbellek.sqlite3"

ADAY_ESIGI = 0.88       # kosinüs benzerliği; bunun altı aday bile sayılmaz
AZAMI_ADAY = 3          # GPT ile kontrol edilecek en fazla aday
BENZERLIK_ESIGI = ADAY_ESIGI   # eski ad (arayüz bu adı gösteriyor)

AYNI_MI_PROMPT = """İki kullanıcı sorusu veriliyor. Bu iki soru AYNI şeyi mi soruyor,
yani birine verilecek doğru cevap diğerine de birebir doğru cevap olur mu?

Dikkat et:
- Olumlu / olumsuz farkı (yapabilir mi / yapamaz mı) farklı sorudur.
- Kimin kime ne yaptığı (özne / nesne) değişirse farklı sorudur.
- Farklı model, yöntem, kavram, sayı veya durum soruluyorsa farklı sorudur
  (ör. "BERT nasıl eğitilir?" ile "GPT nasıl eğitilir?" farklıdır).
- Aynı soru farklı dilde (Türkçe / İngilizce) sorulmuşsa aynı sorudur.
- Sadece kelime seçimi, yazım, soru kalıbı farklıysa aynı sorudur.

Soru 1: {s1}
Soru 2: {s2}

Sadece EVET ya da HAYIR yaz."""


def acik_mi():
    return os.environ.get("SORU_ONBELLEK", "1") != "0"


def _baglan():
    DB_YOLU.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_YOLU)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("""
        CREATE TABLE IF NOT EXISTS sorular (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            soru        TEXT NOT NULL,
            embedding   BLOB NOT NULL,
            cevap       TEXT NOT NULL,
            sonuc_json  TEXT NOT NULL,
            surum       TEXT NOT NULL,
            tarih       TEXT NOT NULL,
            kullanim    INTEGER NOT NULL DEFAULT 0
        )
    """)
    return con


def _sayilar(metin):
    return set(re.findall(r"\d+", metin or ""))


def surum_etiketi(yontem, chunk_dosyasi):
    """Veri seti değişince (yeni chunk dosyası) eski cevaplar geçersiz olsun."""
    try:
        mtime = int(Path(chunk_dosyasi).stat().st_mtime)
    except OSError:
        mtime = 0
    return f"{yontem}:{mtime}"


def _normal(metin):
    return " ".join((metin or "").casefold().replace("?", " ").split())


def ayni_soru_mu(s1, s2):
    """GPT'ye iki sorunun aynı cevabı gerektirip gerektirmediğini sorar.
    Hata olursa (internet, zaman aşımı) güvenli taraf: aynı değil."""
    from sorgu_donustur import MODEL_NAME, client   # .env ve OpenAI ayarları orada
    try:
        cevap = client.responses.create(model=MODEL_NAME,
                                        input=AYNI_MI_PROMPT.format(s1=s1, s2=s2))
        return (cevap.output_text or "").strip().upper().startswith("EVET")
    except Exception as hata:
        print(f"[soru_onbellek] karşılaştırma yapılamadı, önbellek atlandı: {type(hata).__name__}")
        return False


def ara(soru, vektor, surum, esik=ADAY_ESIGI):
    """Gerçekten aynı olan kayıtlı soruyu bulursa sonucunu döndürür, yoksa None."""
    con = _baglan()
    try:
        satirlar = con.execute(
            "SELECT id, soru, embedding, sonuc_json FROM sorular WHERE surum = ?", (surum,)
        ).fetchall()
        if not satirlar:
            return None
        matris = np.stack([np.frombuffer(s[2], dtype=np.float32) for s in satirlar])
        v = np.asarray(vektor, dtype=np.float32)
        skorlar = matris @ v
        sayilar = _sayilar(soru)
        denenen = 0
        for i in np.argsort(-skorlar):
            skor = float(skorlar[i])
            if skor < esik or denenen >= AZAMI_ADAY:
                break
            kid, eski_soru, _, sonuc_json = satirlar[i]
            if _sayilar(eski_soru) != sayilar:
                continue   # farklı sayı = farklı soru
            if _normal(eski_soru) == _normal(soru):
                dogrulama = "aynı metin"
            else:
                denenen += 1
                if not ayni_soru_mu(soru, eski_soru):
                    continue
                dogrulama = "GPT kontrolü"
            con.execute("UPDATE sorular SET kullanim = kullanim + 1 WHERE id = ?", (kid,))
            con.commit()
            sonuc = json.loads(sonuc_json)
            sonuc["onbellek"] = {"eski_soru": eski_soru, "benzerlik": round(skor, 4),
                                 "dogrulama": dogrulama}
            return sonuc
        return None
    finally:
        con.close()


def kaydet(soru, vektor, sonuc, surum):
    if not sonuc.get("answerable"):
        return
    con = _baglan()
    try:
        con.execute(
            "INSERT INTO sorular (soru, embedding, cevap, sonuc_json, surum, tarih) VALUES (?,?,?,?,?,?)",
            (soru, np.asarray(vektor, dtype=np.float32).tobytes(), sonuc.get("answer", ""),
             json.dumps(sonuc, ensure_ascii=False), surum, datetime.now().isoformat(timespec="seconds")),
        )
        con.commit()
    finally:
        con.close()


def listele():
    """/db sayfası için tüm kayıtlar (yeniden eskiye)."""
    con = _baglan()
    try:
        satirlar = con.execute(
            "SELECT id, soru, cevap, sonuc_json, surum, tarih, kullanim FROM sorular ORDER BY id DESC"
        ).fetchall()
    finally:
        con.close()
    kayitlar = []
    for kid, soru, cevap, sonuc_json, surum, tarih, kullanim in satirlar:
        try:
            kaynaklar = json.loads(sonuc_json).get("sources", [])
        except ValueError:
            kaynaklar = []
        etiketler = [" | ".join(x for x in (k.get("source_name") or k.get("doc_id") or "",
                                            k.get("section") or "") if x)
                     for k in kaynaklar]
        kayitlar.append({"id": kid, "soru": soru, "cevap": cevap, "kaynaklar": etiketler,
                         "surum": surum, "tarih": tarih, "kullanim": kullanim})
    return kayitlar


def sil(kayit_id=None):
    """Tek kaydı (kayit_id) ya da hepsini (None) siler."""
    con = _baglan()
    try:
        if kayit_id is None:
            con.execute("DELETE FROM sorular")
        else:
            con.execute("DELETE FROM sorular WHERE id = ?", (kayit_id,))
        con.commit()
    finally:
        con.close()
