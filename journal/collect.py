"""Збирає один завершений прогін GitHub Actions у journal/runs.jsonl.

Запускається з workflow «journal» після okx-demo / vwapema-backtest / vwapday.
Пропускає живий бот і службові режими. Бере рядки JOURNAL {...} з логу; якщо їх немає —
зберігає сирий запис з хвостом виводу, щоб прогін не загубився.
Виклик: python journal/collect.py RUN_ID
"""
import io
import json
import os
import re
import subprocess
import sys
import zipfile

REPO = os.environ.get("GITHUB_REPOSITORY", "stillzce/trading-bot")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs.jsonl")
SKIP = {"", "loop", "once", "morning", "symbols", "test", "tradesdoc"}
NOISE = re.compile(r"(##\[|Post job|Cleaning up|git version|Temporarily overriding|DEP0|Node\.js|actions/|"
                   r"Requirement already|Collecting |Downloading |Installing |Successfully installed|Cache |Received \d)")


def gh(*args, binary=False):
    r = subprocess.run(["gh", "api", *args], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode()


def main(run_id):
    run = json.loads(gh(f"repos/{REPO}/actions/runs/{run_id}"))
    title = run.get("display_title") or ""
    wf = os.path.basename(run.get("path") or "").replace(".yml", "") or (run.get("name") or "")
    mode = title.split(" ", 1)[1].strip() if title.startswith(wf + " ") else title
    if wf == "okx-demo" and mode in SKIP:
        print("службовий прогін, пропускаю:", mode)
        return
    if run.get("conclusion") in ("cancelled", "skipped"):
        print("скасований прогін, пропускаю")
        return
    seen = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            try:
                seen.add(str(json.loads(line).get("run_id")))
            except ValueError:
                pass
    if str(run_id) in seen:
        print("вже є в журналі")
        return

    text = ""
    try:
        z = zipfile.ZipFile(io.BytesIO(gh(f"repos/{REPO}/actions/runs/{run_id}/logs", binary=True)))
        parts = sorted(n for n in z.namelist() if n.endswith(".txt") and "/" not in n.strip("/")) or sorted(z.namelist())
        text = "\n".join(z.read(n).decode("utf-8", "replace") for n in parts)
    except Exception as ex:  # лог міг ще не з'явитися
        text = f"(лог не отримано: {ex})"
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", re.sub(r"^\d{4}-\d\d-\d\dT[\d:.]+Z\s?", "", s.lstrip("\ufeff"))) for s in text.splitlines()]
    # лише вивід кроку з бектестом: після «python ...» і до наступного кроку
    k = max((i for i, s in enumerate(lines) if re.search(r"python [\w/]+\.py", s)), default=-1)
    if k >= 0:
        j = next((i for i in range(k, len(lines)) if lines[i].startswith("##[endgroup]")), k)
        e2 = next((i for i in range(j + 1, len(lines)) if lines[i].startswith(("##[group]", "Post job"))), len(lines))
        out_lines = lines[j + 1:e2]
    else:
        out_lines = lines

    base = {"run_id": run_id, "workflow": wf, "mode": mode, "date": (run.get("run_started_at") or run.get("created_at") or "")[:10],
            "url": run.get("html_url", ""), "conclusion": run.get("conclusion", "")}
    entries = []
    for s in out_lines:
        if s.startswith("JOURNAL {"):
            try:
                e = json.loads(s[8:])
            except ValueError:
                continue
            entries.append({**e, **{k: v for k, v in base.items() if k != "mode"}, "mode": e.get("mode") or mode, "auto": True})
    if not entries:
        # рядки-угоди (TD {...}, IT {...} тощо, яких сотні) не беремо в хвіст, лише рахуємо
        cnt = {}
        for s in out_lines:
            m = re.match(r"([A-Z][A-Z0-9_]{0,7}) \{", s)
            if m:
                cnt[m.group(1)] = cnt.get(m.group(1), 0) + 1
        bulk = {k for k, v in cnt.items() if v > 15}
        keep = [s[:300] for s in out_lines if s.strip() and not NOISE.search(s) and "Warning" not in s
                and not (re.match(r"([A-Z][A-Z0-9_]{0,7}) \{", s) and re.match(r"([A-Z][A-Z0-9_]{0,7})", s).group(1) in bulk)]
        tail = keep[-25:]
        if bulk:
            tail.append("(рядків-угод: " + ", ".join(f"{k} {cnt[k]}" for k in sorted(bulk)) + ")")
        entries.append({**base, "auto": True, "raw": True, "name": f"Прогін {mode or wf}", "tail": "\n".join(tail)[-3000:]})
    with open(OUT, "a", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print("додано записів:", len(entries))


if __name__ == "__main__":
    main(sys.argv[1])
