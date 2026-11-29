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

from retrieval_pipeline import ask_question, DEFAULT_METHOD  # noqa: E402

SORULAR = Path(__file__).with_name("zorluk_sorulari.json")
# Yöntem komut satırından seçilebilir: python tests/zorluk_testi.py semantic
YONTEM = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_METHOD
SONUC = Path(__file__).with_name(f"zorluk_sonuclari_{YONTEM}.json")


def main():
    sorular = json.loads(SORULAR.read_text(encoding="utf-8"))
    sonuclar = []

    for s in sorular:
        print(f"\n[{s['id']:02d}] ({s['seviye']}) {s['soru']}")
        t0 = time.time()
        try:
            r = ask_question(question=s["soru"], chunking_method=YONTEM)
            hata = None
        except Exception as e:
            r, hata = {}, f"{type(e).__name__}: {e}"
        sure = round(time.time() - t0, 1)

        # Geçici maddeler "G3" diye yazılır, normal Madde 3 ile karışmasın
        # "kanun:madde" biçimi, ör. "7528:12", "657:102", "Y_toplu_sozlesme:27".
        # Artık birçok kanun var; "Madde 12" tek başına yetmez.
        # Eski tek-kanunlu yöntemlerde kanun bilgisi olmadığı için 7528 varsayılır.
        kaynaklar = [
            str(k.get("law_number") or k.get("doc_id") or "7528") + ":"
            + ("G" if str(k.get("article_label", "")).startswith("Geçici") else "") + str(k.get("article_number"))
            for k in r.get("sources", [])
        ]
        beklenen = s["beklenen_maddeler"]
        isabet = any(m in kaynaklar for m in beklenen) if beklenen else None

        print("  Cevap :", (r.get("answer") or hata or "")[:300].replace("\n", " "))
        if r.get("arama_sorgusu"):
            print("  Arama :", r["arama_sorgusu"][:200])
        if r.get("retrieved_labels"):
            print("  Reddetti, gelen parçalar:", r["retrieved_labels"])
        print("  Kaynak:", kaynaklar, "| beklenen:", beklenen, "| isabet:", isabet, f"| {sure}s")

        sonuclar.append({
            **s,
            "sistem_cevabi": r.get("answer"),
            "sistem_cevaplanabilir_dedi": r.get("answerable"),
            "red_nedeni": r.get("reason"),
            "arama_sorgusu": r.get("arama_sorgusu"),
            "reddedilen_parcalar": r.get("retrieved_labels"),
            "getirilen_maddeler": kaynaklar,
            "kaynak_isabeti": isabet,
            "sure_sn": sure,
            "hata": hata,
        })

    SONUC.write_text(json.dumps(sonuclar, ensure_ascii=False, indent=2), encoding="utf-8")
    cevapli = [x for x in sonuclar if x["beklenen_maddeler"]]
    tuzak = [x for x in sonuclar if not x["beklenen_maddeler"]]
    print("\n" + "=" * 60)
    print(f"Yöntem: {YONTEM}")
    print(f"Cevabı kanunda olan {len(cevapli)} sorudan cevap verilen: "
          f"{sum(1 for x in cevapli if x['sistem_cevaplanabilir_dedi'])}")
    print(f"Doğru maddeyi getirdiği: {sum(1 for x in cevapli if x['kaynak_isabeti'])}")
    print(f"Tuzak {len(tuzak)} sorudan doğru şekilde reddettiği: "
          f"{sum(1 for x in tuzak if x['sistem_cevaplanabilir_dedi'] is False)}")
    print("Reddettiği sorular:", [x["id"] for x in cevapli if not x["sistem_cevaplanabilir_dedi"]])
    print(f"\nBitti. Sonuçlar: {SONUC}")


if __name__ == "__main__":
    main()
