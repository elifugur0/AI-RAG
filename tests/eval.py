"""
Test set evaluation: search quality (and optionally answers) on tests/questions.json.

Run from the project folder (venv active, Docker running):
    python tests/eval.py before                  # label "before": search only
    python tests/eval.py after --full            # search + answerability + answer (slower, uses GPT)
    python tests/eval.py run --dataset bge_ft    # another search model (see backend/config.py)
    python tests/eval.py run --no-api            # no OpenAI at all, free (search only)

Works while the site is running too (Qdrant runs in Docker, no file lock).

Measured (normal and follow-up questions only):
- Hit@8 : is one of the right sources among the 8 chunks sent to GPT?
- Hit@3 : is it among the first 3?
- MRR   : rank of the right source: 1st = 1, 2nd = 0.5, 3rd = 0.33 ... (averaged)
With --full also:
- answered share of normal questions
- correct refusals on trap questions

Results go to tests/results/eval_<label>_<date>.json. The answer cache is off during the test
(old answers must not affect the result).
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ["RAG_CACHE"] = "0"   # cache off: every question is really searched
if "--no-api" in sys.argv:       # GPT is never called; rewrites missing from the cache are skipped
    os.environ["RAG_NO_API"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from config import DEFAULT_DATASET  # noqa: E402
from retrieval.pipeline import ask_question, search  # noqa: E402
from retrieval.query import complete_question  # noqa: E402

TEST_FILE = ROOT / "tests" / "questions.json"
RESULTS_DIR = ROOT / "tests" / "results"


def matches(payload, expected):
    return any(payload.get("doc_id") == e["doc"] and e["section"] in (payload.get("section") or "")
               for e in expected)


def retry(func, tries=3):
    """If the internet drops for a moment the whole test should not crash: wait 15 and 30 s, try again."""
    for i in range(tries):
        try:
            return func()
        except Exception as error:
            if i == tries - 1:
                raise
            wait = 15 * (i + 1)
            print(f"   ! {type(error).__name__}: retrying in {wait} s...")
            time.sleep(wait)


def run_eval(label, full, dataset=DEFAULT_DATASET):
    questions = json.loads(TEST_FILE.read_text(encoding="utf-8"))["questions"]
    rows, answers = [], {}
    print(f"\nTest: {label} | model: {dataset} | {'search + answer' if full else 'search only'}\n")

    for q in questions:
        t0 = time.time()
        question = q["question"]
        history = None
        if q["type"] == "followup":
            previous = next(x for x in questions if x["id"] == q["previous"])
            history = [{"question": previous["question"], "answer": answers.get(previous["id"], "")}]

        row = {"id": q["id"], "type": q["type"], "lang": q["lang"], "question": question}
        try:
            if full:
                r = retry(lambda: ask_question(question, dataset, history))
                answers[q["id"]] = r.get("answer", "") if r.get("answerable") else ""
                row["answered"] = bool(r.get("answerable"))
                row["answer"] = r.get("answer", "")
                row["reason"] = r.get("reason", "")
                searched = r.get("full_question") or question
            else:
                searched = question
                if history:
                    searched = retry(lambda: complete_question(question, history)) or question
            row["searched_question"] = searched

            if q["type"] != "trap":
                results = retry(lambda: search(searched, dataset))
                top8 = [x for x in results if not x.get("neighbor")][:8]   # the 8 chunks sent to GPT
                rank = next((i for i, x in enumerate(top8, start=1) if matches(x["payload"], q["expected"])), None)
                row["rank"] = rank
                row["found"] = [f'{x["payload"].get("doc_id")} | {x["payload"].get("section")}' for x in top8]
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            row["seconds"] = round(time.time() - t0, 1)
            rows.append(row)
            print(f'{q["id"]:>2} [{q["type"]:<8} {q["lang"]}] {"ERROR (skipped)":<26} {question[:70]}')
            continue

        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        if q["type"] == "trap":
            status = ("REFUSED ✓" if not row["answered"] else "ANSWERED ✗") if full else "(skipped)"
        else:
            status = f"rank {row['rank']} ✓" if row["rank"] else "NOT FOUND ✗"
            if full and not row["answered"]:
                status += " | refused"
        print(f'{q["id"]:>2} [{q["type"]:<8} {q["lang"]}] {status:<26} {question[:70]}')

    # ---- summary ----
    failed = [r["id"] for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    measured = [r for r in ok if r["type"] != "trap"]
    n = len(measured)
    hit8 = sum(1 for r in measured if r["rank"])
    hit3 = sum(1 for r in measured if r["rank"] and r["rank"] <= 3)
    mrr = sum(1 / r["rank"] for r in measured if r["rank"]) / n
    summary = {"label": label, "dataset": dataset, "date": datetime.now().isoformat(timespec="seconds"),
               "questions": n, "hit_at_8": round(hit8 / n, 3), "hit_at_3": round(hit3 / n, 3), "mrr": round(mrr, 3)}
    if full:
        traps = [r for r in ok if r["type"] == "trap"] or [{"answered": True}]
        summary["answered_normal"] = round(sum(1 for r in measured if r["answered"]) / n, 3)
        summary["trap_refused"] = round(sum(1 for r in traps if not r["answered"]) / len(traps), 3)

    print("\n" + "=" * 60)
    print(f"Hit@8: {hit8}/{n} ({100 * hit8 / n:.0f}%)   Hit@3: {hit3}/{n} ({100 * hit3 / n:.0f}%)   MRR: {mrr:.3f}")
    if full:
        print(f"Normal questions answered: {100 * summary['answered_normal']:.0f}%   "
              f"Traps refused: {100 * summary['trap_refused']:.0f}%")
    missed = [r["id"] for r in measured if not r["rank"]]
    if missed:
        print("Right source not found for:", missed)
    if failed:
        summary["failed"] = failed
        print("Skipped because of errors (internet?):", failed, "-> better run the test again")

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"eval_{label}_{datetime.now():%Y%m%d_%H%M}.json"
    out.write_text(json.dumps({"summary": summary, "questions": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Results: {out.relative_to(ROOT)}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    dataset = DEFAULT_DATASET
    if "--dataset" in argv:
        i = argv.index("--dataset")
        dataset = argv[i + 1]
        del argv[i:i + 2]
    args = [a for a in argv if not a.startswith("--")]
    run_eval(label=args[0] if args else "run", full="--full" in argv, dataset=dataset)
