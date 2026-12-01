"""
Soru önbelleği eşik testi.

Aynı anlamdaki soru çiftleri (eşleşmeli) ve farklı anlamdaki çiftler (eşleşmemeli)
için bge-m3 benzerliğini hesaplar; hangi eşikte kaç doğru karar verildiğini gösterir.
Ardından sistemin gerçek kararını (aday eşiği + GPT kontrolü) da ölçer.
Qdrant'a bağlanmaz; GPT kontrolü için .env içindeki OpenAI anahtarını kullanır.

Çalıştırma (proje klasöründe, venv açıkken):
    python tests/onbellek_esik_testi.py
"""
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "retrieval"))
from soru_onbellek import ADAY_ESIGI, _normal, _sayilar, ayni_soru_mu  # noqa: E402

# (soru 1, soru 2, eşleşmeli mi)
CIFTLER = [
    ("Öğretmenler hangi durumlarda yer değiştirebilir?",
     "Öğretmenlerin yer değiştirmesi hangi durumlarda olur?", True),
    ("Hazırlık eğitiminde başarısız olan öğretmen adayına ne olur?",
     "Hazırlık eğitiminde başarısız olan aday ne olur?", True),
    ("Öğretmenlik kariyer basamakları nelerdir?",
     "Öğretmenlikte kariyer basamakları neler?", True),
    ("Sözleşmeli öğretmen kadroya nasıl geçer?",
     "Sözleşmeli öğretmenler kadrolu öğretmenliğe nasıl atanır?", True),
    ("Öğretmene şiddet uygulanırsa ne olur?",
     "Öğretmen öğrenciye şiddet uygularsa ne olur?", False),
    ("7528 sayılı kanunda disiplin cezaları nelerdir?",
     "657 sayılı kanunda disiplin cezaları nelerdir?", False),
    ("Sözleşmeli öğretmen yer değiştirebilir mi?",
     "Sözleşmeli öğretmen yer değiştiremez mi?", False),
    ("Öğretmen adaylarına hazırlık eğitiminde maaş ödenir mi?",
     "Öğretmen adaylarının hazırlık eğitiminde sosyal hakları nelerdir?", False),
    ("Öğretmenler hangi durumlarda yer değiştirebilir?",
     "Yöneticiler hangi durumlarda görevden alınır?", False),
]

ESIKLER = [0.88, 0.90, 0.92, 0.94, 0.95]

model = SentenceTransformer("BAAI/bge-m3")
model.max_seq_length = 512

print(f"{'benzerlik':>9}  {'beklenen':<10} soru çifti")
skorlar = []
for s1, s2, beklenen in CIFTLER:
    v = model.encode([s1, s2], normalize_embeddings=True)
    skor = float(v[0] @ v[1])
    sayi_ayni = _sayilar(s1) == _sayilar(s2)
    skorlar.append((skor, sayi_ayni, beklenen, s1, s2))
    etiket = "eşleşmeli" if beklenen else "eşleşmemeli"
    not_ = "" if sayi_ayni else "  (sayılar farklı → zaten eşleşmez)"
    print(f"{skor:9.4f}  {etiket:<10} {s1}  |  {s2}{not_}")

print("\nEşik   doğru karar")
for esik in ESIKLER:
    dogru = sum((skor >= esik and sayi_ayni) == beklenen for skor, sayi_ayni, beklenen, _, _ in skorlar)
    print(f"{esik:.2f}   {dogru}/{len(skorlar)}")

print(f"\nSistemin kararı: benzerlik >= {ADAY_ESIGI} ise aday, sonra GPT kontrolü")
dogru = 0
for skor, sayi_ayni, beklenen, s1, s2 in skorlar:
    if skor < ADAY_ESIGI or not sayi_ayni:
        karar, neden = False, "aday değil"
    elif _normal(s1) == _normal(s2):
        karar, neden = True, "aynı metin"
    else:
        karar = ayni_soru_mu(s1, s2)
        neden = "GPT: " + ("EVET" if karar else "HAYIR")
    dogru += karar == beklenen
    isaret = "✓" if karar == beklenen else "✗"
    print(f"  {isaret} {neden:<11} {s1}  |  {s2}")
print(f"Doğru karar: {dogru}/{len(skorlar)}")
