"""Збирає дані для сторінки журналу: journal/backtests.json (розібрані тести)
+ journal/runs.jsonl (автозаписи прогонів). Виклик: python journal/build.py OUT.json
"""
import datetime
import json
import os
import sys

D = os.path.dirname(os.path.abspath(__file__))


def main(out):
    entries = json.load(open(os.path.join(D, "backtests.json"), encoding="utf-8"))
    used = {str(e.get("run_id")) for e in entries if e.get("run_id")}
    runs = []
    p = os.path.join(D, "runs.jsonl")
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if str(r.get("run_id")) not in used:
                runs.append(r)
    # записи JOURNAL зі скриптів — повноцінні картки; сирі прогони групуємо: дата + скрипт
    auto = [r for r in runs if not r.get("raw")]
    groups = {}
    for r in runs:
        if not r.get("raw"):
            continue
        key = (r.get("date", ""), (r.get("mode") or r.get("workflow", "")).split(":")[0])
        g = groups.setdefault(key, {"date": key[0], "script": key[1], "runs": []})
        g["runs"].append({k: r.get(k, "") for k in ("mode", "url", "conclusion", "tail", "workflow")})
    raw = sorted(groups.values(), key=lambda g: g["date"], reverse=True)
    data = {"updated": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "entries": entries + auto, "raw": raw}
    json.dump(data, open(out, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(out, len(entries), "розібраних,", len(auto), "зі скриптів,", len(raw), "груп сирих прогонів")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data.json")
