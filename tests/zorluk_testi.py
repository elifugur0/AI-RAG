"""
Zorluk testi: tests/zorluk_sorulari.json içindeki 20 soruyu sisteme sorar,
sonuçları tests/zorluk_sonuclari.json dosyasına yazar.

Çalıştırma (proje klasöründe, venv açıkken):
    python tests/zorluk_testi.py
"""
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src" / "retrieval"))

from retrieval_pipeline import ask_question  # noqa: E402

SORULAR = Path(__file__).with_name("zorluk_sorulari.json")
SONUC = Path(__file__).with_name("zorluk_sonuclari.json")


def main():
    sorular = json.loads(SORULAR.read_text(encoding="utf-8"))
    sonuclar = []

    for s in sorular:
        print(f"\n[{s['id']:02d}] ({s['seviye']}) {s['soru']}")
        t0 = time.time()
        try:
            r = ask_question(question=s["soru"], chunking_method="semantic")
            hata = None
        except Exception as e:
            r, hata = {}, f"{type(e).__name__}: {e}"
        sure = round(time.time() - t0, 1)

        kaynaklar = [str(k.get("article_number")) for k in r.get("sources", [])]
        beklenen = s["beklenen_maddeler"]
        isabet = any(m in kaynaklar for m in beklenen) if beklenen else None

        print("  Cevap :", (r.get("answer") or hata or "")[:300].replace("\n", " "))
        print("  Kaynak:", kaynaklar, "| beklenen:", beklenen, "| isabet:", isabet, f"| {sure}s")

        sonuclar.append({
            **s,
            "sistem_cevabi": r.get("answer"),
            "sistem_cevaplanabilir_dedi": r.get("answerable"),
            "red_nedeni": r.get("reason"),
            "getirilen_maddeler": kaynaklar,
            "kaynak_isabeti": isabet,
            "sure_sn": sure,
            "hata": hata,
        })

    SONUC.write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nBitti. Sonuçlar: {SONUC}")


if __name__ == "__main__":
    main()
