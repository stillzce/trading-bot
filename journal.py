"""Журнал бектестів.

У кінці бектесту скрипт викликає journal.record(...): функція друкує в лог рядок
JOURNAL {...}. Після кожного дослідницького прогону workflow «journal» забирає такі
рядки з логу GitHub Actions у journal/runs.jsonl. Якщо скрипт нічого не записав,
у журнал іде сирий запис: режим, дата, посилання на лог і останні рядки виводу.

Приклад:
    import journal
    journal.record(
        "ORB — пробій відкриття Нью-Йорка",
        family="Пробій відкриття",
        combo=["діапазон 15 хв", "нічний фільтр"],
        markets="S&P 500, NASDAQ", tf="M5", period="10.2019 — 12.2026",
        params="стоп за протилежною межею, вихід у кінці дня",
        oos="70/30: PF 1,28 → 1,66", mc="ні",
        trades=1267, wr="50%", pf="1,28 → 1,66", total="+252R", dd="−14R",
        verdict="Тримається на всіх налаштуваннях", status="candidate",
    )

status: candidate (кандидат), live (на демо / в боті), research (досліджуємо),
rejected (відкинуто), info (довідково).
"""
import datetime
import json
import os
import sys

STATUSES = ("candidate", "live", "research", "rejected", "info")


def record(name, *, family="", combo=(), markets="", tf="", period="", data="", params="",
           oos="", mc="ні", trades="", wr="", pf="", total="", dd="", verdict="",
           status="research", script=None, link=""):
    if status not in STATUSES:
        status = "research"
    e = {
        "date": datetime.date.today().isoformat(),
        "name": str(name),
        "family": family,
        "combo": [str(x) for x in combo],
        "markets": str(markets), "tf": str(tf), "period": str(period), "data": str(data),
        "params": str(params), "oos": str(oos), "mc": str(mc),
        "metrics": {"trades": str(trades), "wr": str(wr), "pf": str(pf), "total": str(total), "dd": str(dd)},
        "verdict": str(verdict), "status": status, "link": link,
        "script": script or os.path.basename(sys.argv[0] or ""),
        "mode": os.environ.get("JOURNAL_MODE", " ".join(sys.argv[1:])),
    }
    print("JOURNAL " + json.dumps(e, ensure_ascii=False), flush=True)
    return e
