"""
Yapay zeka kaynakları test seti – fine-tuning ÖNCESİ / SONRASI karşılaştırması

Çalıştırma (proje klasöründe, venv açıkken, Docker açıkken):
    python tests/ai_test.py once        # fine-tuning öncesi
    python tests/ai_test.py sonra       # fine-tuning sonrası
    python tests/ai_test.py once --tam  # arama + cevaplanabilirlik + cevap (daha yavaş)
    python tests/ai_test.py sonra --tam --yontem ai_kaynaklar_ft   # fine-tune edilmiş model
    python tests/ai_test.py deneme --apisiz --yontem ai_kaynaklar_ft_v2   # OpenAI'sız, bedava (sadece arama)

Not: app.py açıkken de çalışır (Qdrant Docker'da olduğu için kilit sorunu yok).

Ölçülenler (sadece normal ve takip sorular):
- Hit@8   : Doğru kaynaklardan biri GPT'ye giden ilk 8 parçanın içinde mi?
- Hit@3   : Doğru kaynak ilk 3 parçanın içinde mi?
- MRR     : Doğru kaynağın sırası. 1. sıradaysa 1, 2. ise 0.5, 3. ise 0.33 ... (ortalama)
--tam ile ayrıca:
- Cevaplanan normal soru oranı
- Tuzak sorularda doğru ret oranı

Sonuçlar tests/sonuclar/ai_test_<etiket>_<tarih>.json dosyasına yazılır.
Soru önbelleği test sırasında kapalıdır (eski cevaplar sonucu bozmasın).
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["SORU_ONBELLEK"] = "0"   # önbellek kapalı: her soru gerçekten aransın

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for alt in ("src/retrieval", "src/generation"):
    sys.path.append(str(PROJECT_ROOT / alt))

from retrieval_pipeline import DEFAULT_METHOD, ask_question, hybrid_retrieve  # noqa: E402
from sorgu_donustur import soruyu_tamamla  # noqa: E402

TEST_DOSYASI = Path(__file__).resolve().parent / "ai_test_seti.json"
SONUC_KLASORU = Path(__file__).resolve().parent / "sonuclar"


def eslesiyor_mu(payload, beklenen):
    for b in beklenen:
        if payload.get("doc_id") == b["doc"] and b["bolum"] in (payload.get("section") or ""):
            return True
    return False


def tekrar_dene(fonksiyon, deneme=3):
    """İnternet bir an koparsa testin tamamı çökmesin: 15 ve 30 sn bekleyip tekrar dene."""
    for i in range(deneme):
        try:
            return fonksiyon()
        except Exception as hata:
            if i == deneme - 1:
                raise
            bekle = 15 * (i + 1)
            print(f"   ! {type(hata).__name__}: {bekle} sn sonra tekrar denenecek...")
            time.sleep(bekle)


def calistir(etiket, tam, yontem=DEFAULT_METHOD):
    sorular = json.loads(TEST_DOSYASI.read_text(encoding="utf-8"))["sorular"]
    sonuclar, cevaplar = [], {}
    print(f"\nTest: {etiket} | yöntem: {yontem} | {'arama + cevap' if tam else 'sadece arama'}\n")

    for s in sorular:
        t0 = time.time()
        soru = s["soru"]
        gecmis = None
        if s["tur"] == "takip":
            onceki = next(x for x in sorular if x["id"] == s["onceki"])
            gecmis = [{"soru": onceki["soru"], "cevap": cevaplar.get(onceki["id"], "")}]

        kayit = {"id": s["id"], "tur": s["tur"], "dil": s["dil"], "soru": soru}
        try:

            if tam:
                r = tekrar_dene(lambda: ask_question(question=soru, chunking_method=yontem, gecmis=gecmis))
                cevaplar[s["id"]] = r.get("answer", "") if r.get("answerable") else ""
                kayit["cevaplandi"] = bool(r.get("answerable"))
                kayit["cevap"] = r.get("answer", "")
                kayit["sebep"] = r.get("reason", "")
                arama_sorusu = r.get("tam_soru") or soru
            else:
                arama_sorusu = soru
                if gecmis:
                    arama_sorusu = tekrar_dene(lambda: soruyu_tamamla(soru, gecmis)) or soru
            kayit["arama_sorusu"] = arama_sorusu

            if s["tur"] != "tuzak":
                sonuc = tekrar_dene(lambda: hybrid_retrieve(question=arama_sorusu, chunking_method=yontem))
                ana = [x for x in sonuc if not x.get("kardes_parca")][:8]   # GPT'ye giden 8 parça
                sira = next((i for i, x in enumerate(ana, start=1) if eslesiyor_mu(x["payload"], s["beklenen"])), None)
                kayit["dogru_kaynak_sirasi"] = sira
                kayit["gelenler"] = [f'{x["payload"].get("doc_id")} | {x["payload"].get("section")}' for x in ana]
        except Exception as hata:
            kayit["hata"] = f"{type(hata).__name__}: {hata}"
            kayit["sure_sn"] = round(time.time() - t0, 1)
            sonuclar.append(kayit)
            print(f'{s["id"]:>2} [{s["tur"]:<6} {s["dil"]}] {"HATA (atlandı)":<28} {soru[:70]}')
            continue

        kayit["sure_sn"] = round(time.time() - t0, 1)
        sonuclar.append(kayit)

        if s["tur"] == "tuzak":
            durum = ("REDDETTİ ✓" if not kayit["cevaplandi"] else "CEVAPLADI ✗") if tam else "(atlandı)"
        else:
            sira = kayit["dogru_kaynak_sirasi"]
            durum = f"{sira}. sırada ✓" if sira else "BULUNAMADI ✗"
            if tam and not kayit["cevaplandi"]:
                durum += " | cevap: reddetti"
        print(f'{s["id"]:>2} [{s["tur"]:<6} {s["dil"]}] {durum:<28} {soru[:70]}')

    # ---- özet ----
    hatali = [k["id"] for k in sonuclar if "hata" in k]
    sonuclar_ok = [k for k in sonuclar if "hata" not in k]
    olculen = [k for k in sonuclar_ok if k["tur"] != "tuzak"]
    n = len(olculen)
    hit8 = sum(1 for k in olculen if k["dogru_kaynak_sirasi"])
    hit3 = sum(1 for k in olculen if k["dogru_kaynak_sirasi"] and k["dogru_kaynak_sirasi"] <= 3)
    mrr = sum(1 / k["dogru_kaynak_sirasi"] for k in olculen if k["dogru_kaynak_sirasi"]) / n
    ozet = {"etiket": etiket, "yontem": yontem, "tarih": datetime.now().isoformat(timespec="seconds"),
            "soru_sayisi": n, "hit_at_8": round(hit8 / n, 3), "hit_at_3": round(hit3 / n, 3), "mrr": round(mrr, 3)}
    if tam:
        tuzak = [k for k in sonuclar_ok if k["tur"] == "tuzak"] or [{"cevaplandi": True}]
        ozet["cevaplanan_normal"] = round(sum(1 for k in olculen if k["cevaplandi"]) / n, 3)
        ozet["tuzak_dogru_ret"] = round(sum(1 for k in tuzak if not k["cevaplandi"]) / len(tuzak), 3)

    print("\n" + "=" * 60)
    print(f"Hit@8: {hit8}/{n} (%{100 * hit8 / n:.0f})   Hit@3: {hit3}/{n} (%{100 * hit3 / n:.0f})   MRR: {mrr:.3f}")
    if tam:
        print(f"Cevaplanan normal soru: %{100 * ozet['cevaplanan_normal']:.0f}   "
              f"Tuzakta doğru ret: %{100 * ozet['tuzak_dogru_ret']:.0f}")
    bulunamayan = [k["id"] for k in olculen if not k["dogru_kaynak_sirasi"]]
    if bulunamayan:
        print("Doğru kaynağı bulunamayan sorular:", bulunamayan)
    if hatali:
        ozet["hatali_sorular"] = hatali
        print("Hata yüzünden atlanan sorular (internet?):", hatali, "-> testi tekrar çalıştırmak iyi olur")

    SONUC_KLASORU.mkdir(exist_ok=True)
    dosya = SONUC_KLASORU / f"ai_test_{etiket}_{datetime.now():%Y%m%d_%H%M}.json"
    dosya.write_text(json.dumps({"ozet": ozet, "sorular": sonuclar}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Sonuç dosyası: {dosya.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--apisiz" in argv:   # GPT hiç çağrılmaz (bedava); önbellekte olmayan çeviriler atlanır
        os.environ["API_KAPALI"] = "1"
    yontem = DEFAULT_METHOD
    if "--yontem" in argv:
        i = argv.index("--yontem")
        yontem = argv[i + 1]
        del argv[i:i + 2]
    args = [a for a in argv if not a.startswith("--")]
    calistir(etiket=args[0] if args else "deneme", tam="--tam" in argv, yontem=yontem)
