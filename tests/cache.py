import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from retrieval.cache import candidateThreshold, normalize, findNumbers, isSameQuestion

# önbellek eşiğini denemek için soru çiftleri: (soru 1, soru 2, aynı soru mu)
pairs = [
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

thresholds = [0.88, 0.90, 0.92, 0.94, 0.95]

model = SentenceTransformer("BAAI/bge-m3")
model.max_seq_length = 512

print(f"{'benzerlik':>9}  {'beklenen':<10} soru çifti")
scored = []
for s1, s2, expected in pairs:
    v = model.encode([s1, s2], normalize_embeddings=True)
    sc = float(v[0] @ v[1])
    sameNumbers = findNumbers(s1) == findNumbers(s2)
    scored.append((sc, sameNumbers, expected, s1, s2))
    if expected:
        label = "eşleşmeli"
    else:
        label = "eşleşmemeli"
    if sameNumbers:
        note = ""
    else:
        note = "  (sayılar farklı → zaten eşleşmez)"
    print(f"{sc:9.4f}  {label:<10} {s1}  |  {s2}{note}")

# her eşikte kaç çift doğru karar alıyor
print("\nEşik   doğru karar")
for threshold in thresholds:
    correct = 0
    for sc, sameNumbers, expected, s1, s2 in scored:
        decision = sc >= threshold and sameNumbers
        if decision == expected:
            correct = correct + 1
    print(f"{threshold:.2f}   {correct}/{len(scored)}")

print(f"\nSistemin kararı: benzerlik >= {candidateThreshold} ise aday, sonra GPT kontrolü")
correct = 0
for sc, sameNumbers, expected, s1, s2 in scored:
    if sc < candidateThreshold or not sameNumbers:
        decision = False
        why = "aday değil"
    elif normalize(s1) == normalize(s2):
        decision = True
        why = "aynı metin"
    else:
        decision = isSameQuestion(s1, s2)
        if decision:
            why = "GPT: EVET"
        else:
            why = "GPT: HAYIR"

    if decision == expected:
        correct = correct + 1
        mark = "✓"
    else:
        mark = "✗"
    print(f"  {mark} {why:<11} {s1}  |  {s2}")
print(f"Doğru karar: {correct}/{len(scored)}")

