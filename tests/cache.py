"""
Answer cache threshold test (soru önbelleği eşik testi).

Aynı anlamdaki soru çiftleri (eşleşmeli) ve farklı anlamdaki çiftler (eşleşmemeli)
için bge-m3 benzerliğini hesaplar; hangi eşikte kaç doğru karar verildiğini gösterir.
Ardından sistemin gerçek kararını (aday eşiği + GPT kontrolü) da ölçer.
Qdrant'a bağlanmaz; GPT kontrolü için .env içindeki OpenAI anahtarını kullanır.

Çalıştırma (proje klasöründe, venv açıkken):
    python tests/cache.py
"""
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from retrieval.cache import CANDIDATE_THRESHOLD, _normalize, _numbers, is_same_question  # noqa: E402

# (soru 1, soru 2, eşleşmeli mi)
PAIRS = [
    ("Overfitting nedir ve nasıl anlaşılır?",
     "Aşırı öğrenme (overfitting) nedir, nasıl fark edilir?", True),
    ("Transformer'da self-attention nasıl çalışır?",
     "Self-attention mekanizması Transformer'da nasıl işler?", True),
    ("LoRA nedir?",
     "LoRA yöntemi ne işe yarar?", True),
    ("What is retrieval-augmented generation?",
     "RAG (retrieval-augmented generation) nedir?", True),
    ("BERT ön eğitimde hangi görevleri kullanır?",
     "GPT ön eğitimde hangi görevi kullanır?", False),
    ("GPT-2 kaç parametreye sahiptir?",
     "GPT-3 kaç parametreye sahiptir?", False),
    ("Fine-tuning sırasında öğrenme oranı küçük mü seçilmeli?",
     "Fine-tuning sırasında öğrenme oranı büyük mü seçilmeli?", False),
    ("RLHF'te ödül modeli nasıl eğitilir?",
     "RLHF'te politika modeli nasıl eğitilir?", False),
    ("Overfitting nedir ve nasıl anlaşılır?",
     "Embedding vektörleri nasıl hesaplanır?", False),
]

THRESHOLDS = [0.88, 0.90, 0.92, 0.94, 0.95]

model = SentenceTransformer("BAAI/bge-m3")
model.max_seq_length = 512

print(f"{'benzerlik':>9}  {'beklenen':<10} soru çifti")
scored = []
for s1, s2, expected in PAIRS:
    v = model.encode([s1, s2], normalize_embeddings=True)
    sc = float(v[0] @ v[1])
    same_numbers = _numbers(s1) == _numbers(s2)
    scored.append((sc, same_numbers, expected, s1, s2))
    label = "eşleşmeli" if expected else "eşleşmemeli"
    note = "" if same_numbers else "  (sayılar farklı → zaten eşleşmez)"
    print(f"{sc:9.4f}  {label:<10} {s1}  |  {s2}{note}")

print("\nEşik   doğru karar")
for threshold in THRESHOLDS:
    correct = sum((sc >= threshold and same_numbers) == expected for sc, same_numbers, expected, _, _ in scored)
    print(f"{threshold:.2f}   {correct}/{len(scored)}")

print(f"\nSistemin kararı: benzerlik >= {CANDIDATE_THRESHOLD} ise aday, sonra GPT kontrolü")
correct = 0
for sc, same_numbers, expected, s1, s2 in scored:
    if sc < CANDIDATE_THRESHOLD or not same_numbers:
        decision, why = False, "aday değil"
    elif _normalize(s1) == _normalize(s2):
        decision, why = True, "aynı metin"
    else:
        decision = is_same_question(s1, s2)
        why = "GPT: " + ("EVET" if decision else "HAYIR")
    correct += decision == expected
    mark = "✓" if decision == expected else "✗"
    print(f"  {mark} {why:<11} {s1}  |  {s2}")
print(f"Doğru karar: {correct}/{len(scored)}")
