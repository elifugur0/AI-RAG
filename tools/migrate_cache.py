"""
One-time: copy the old Turkish-named caches (data/soru_onbellek.sqlite3, table "sorular")
into the new one (data/cache.sqlite3, table "questions") and data/sorgu_ceviri_onbellek.json
into data/query_cache.json, with English keys, so nothing asked before the rename is paid for
again. The old file is left as it is.

    python tools/migrate_cache.py
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from retrieval import cache  # noqa: E402

OLD = ROOT / "data" / "soru_onbellek.sqlite3"
DATASET_NAMES = {"ai_kaynaklar": "bge", "ai_kaynaklar_ft": "bge_ft",
                 "ai_kaynaklar_ft_tam": "bge_ft_full", "ai_kaynaklar_ft_v2": "bge_ft_v2"}
KEYS = {"arama_sorgusu": "search_query", "tam_soru": "full_question", "atif_sayisi": "citation_count",
        "bakilan_parca": "chunks_checked", "chunking_method": "dataset"}


def convert_version(version):
    parts = version.split(":")
    parts[0] = DATASET_NAMES.get(parts[0], parts[0])
    return ":".join(re.sub(r"^uslup(\d+)$", r"style\1", p) for p in parts)


def convert_result(result):
    result = {KEYS.get(k, k): v for k, v in result.items() if k != "onbellek"}
    result["dataset"] = DATASET_NAMES.get(result.get("dataset"), result.get("dataset"))
    for s in result.get("sources", []):
        if "atif" in s:
            s["cited"] = s.pop("atif")
    return result


OLD_QUERIES = ROOT / "data" / "sorgu_ceviri_onbellek.json"
PREFIXES = {"cevir": "translate", "tamamla": "complete", "bol2": "split"}


def migrate_queries():
    """Saved GPT query rewrites: old keys -> new keys, split items soru/arama -> question/search."""
    from config import QUERY_CACHE
    if not OLD_QUERIES.exists() or QUERY_CACHE.exists():
        return
    data = {}
    for key, value in json.loads(OLD_QUERIES.read_text(encoding="utf-8")).items():
        prefix, _, rest = key.partition("|")
        if isinstance(value, list):
            value = [{"question": v.get("soru"), "search": v.get("arama")} for v in value if isinstance(v, dict)]
        data[f"{PREFIXES.get(prefix, prefix)}|{rest}"] = value
    QUERY_CACHE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Copied {len(data)} saved query rewrites to {QUERY_CACHE.relative_to(ROOT)}")


def main():
    migrate_queries()
    if not OLD.exists():
        print("No old cache file, nothing to do.")
        return
    old = sqlite3.connect(OLD)
    rows = old.execute("SELECT soru, embedding, cevap, sonuc_json, surum, tarih, kullanim FROM sorular ORDER BY id").fetchall()
    old.close()
    new = cache._connect()
    if new.execute("SELECT COUNT(*) FROM questions").fetchone()[0]:
        print("The new cache already has entries; not copying twice.")
        return
    for question, emb, answer, result_json, version, created, uses in rows:
        result = convert_result(json.loads(result_json))
        new.execute("INSERT INTO questions (question, embedding, answer, result_json, version, created, uses) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (question, emb, answer, json.dumps(result, ensure_ascii=False),
                     convert_version(version), created, uses))
    new.commit()
    new.close()
    print(f"Copied {len(rows)} entries to {cache.CACHE_DB.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
