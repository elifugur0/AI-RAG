import json
import re
import sqlite3
import sys
from pathlib import Path

rootDir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(rootDir / "backend"))
from retrieval import cache

# eski türkçe adlı önbellek dosyasını yeni ingilizce adlara taşı
oldDb = rootDir / "data" / "soru_onbellek.sqlite3"
datasetNames = {"ai_kaynaklar": "bge", "ai_kaynaklar_ft": "bge_ft",
                 "ai_kaynaklar_ft_tam": "bge_ft_full", "ai_kaynaklar_ft_v2": "bge_ft_v2"}
keys = {"arama_sorgusu": "search_query", "tam_soru": "full_question", "atif_sayisi": "citation_count",
        "bakilan_parca": "chunks_checked", "chunking_method": "dataset"}


def convertVersion(version):
    parts = version.split(":")
    parts[0] = datasetNames.get(parts[0], parts[0])
    newParts = []
    for p in parts:
        newParts.append(re.sub(r"^uslup(\d+)$", r"style\1", p))
    return ":".join(newParts)


def convertResult(result):
    renamed = {}
    for k, v in result.items():
        if k != "onbellek":
            renamed[keys.get(k, k)] = v
    result = renamed
    result["dataset"] = datasetNames.get(result.get("dataset"), result.get("dataset"))
    for s in result.get("sources", []):
        if "atif" in s:
            s["cited"] = s.pop("atif")
    return result


oldQueries = rootDir / "data" / "sorgu_ceviri_onbellek.json"
prefixes = {"cevir": "translate", "tamamla": "complete", "bol2": "split"}


def migrateQueries():
    from config import queryCache
    if not oldQueries.exists() or queryCache.exists():
        return
    data = {}
    for key, value in json.loads(oldQueries.read_text(encoding="utf-8")).items():
        prefix, _, rest = key.partition("|")
        if isinstance(value, list):
            items = []
            for v in value:
                if isinstance(v, dict):
                    items.append({"question": v.get("soru"), "search": v.get("arama")})
            value = items
        data[f"{prefixes.get(prefix, prefix)}|{rest}"] = value
    queryCache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Copied {len(data)} saved query rewrites to {queryCache.relative_to(rootDir)}")


def main():
    migrateQueries()
    if not oldDb.exists():
        print("No old cache file, nothing to do.")
        return
    old = sqlite3.connect(oldDb)
    sql = "SELECT soru, embedding, cevap, sonuc_json, surum, tarih, kullanim FROM sorular ORDER BY id"
    rows = old.execute(sql).fetchall()
    old.close()
    new = cache.connect()
    if new.execute("SELECT COUNT(*) FROM questions").fetchone()[0]:
        print("The new cache already has entries; not copying twice.")
        return
    for question, emb, answer, resultJson, version, created, uses in rows:
        result = convertResult(json.loads(resultJson))
        resultText = json.dumps(result, ensure_ascii=False)
        sql = "INSERT INTO questions (question, embedding, answer, result_json, version, created, uses) VALUES (?,?,?,?,?,?,?)"
        new.execute(sql, (question, emb, answer, resultText, convertVersion(version), created, uses))
    new.commit()
    new.close()
    print(f"Copied {len(rows)} entries to {cache.cacheDb.relative_to(rootDir)}")


if __name__ == "__main__":
    main()
