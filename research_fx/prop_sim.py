import numpy as np, pandas as pd


def run_from(r, day, k0, risk, eq0, floor, target, dstop):
    """Іде угодами з індексу k0. Повертає (1 пройшов / 0 злив / -1 не встиг, днів, угод)."""
    eq = eq0
    cur, dpl = None, 0.0
    d0 = day[k0]
    for k in range(k0, len(r)):
        if day[k] != cur:
            cur, dpl = day[k], 0.0
        if dstop and dpl <= -dstop:
            continue
        pl = r[k] * risk
        eq += pl
        dpl += pl
        if eq <= floor or dpl <= -200:
            return 0, (day[k] - d0).days, k - k0 + 1
        if eq >= target:
            return 1, (day[k] - d0).days, k - k0 + 1
    return -1, (day[-1] - d0).days, len(r) - k0


def rolling(tr, col, risk, eq0, floor, target, dstop=100, step=1):
    tr = tr.dropna(subset=[col])
    r = tr[col].to_numpy()
    day = tr["kyiv"].dt.tz_localize(None).dt.normalize().to_numpy().astype("datetime64[D]").astype(object)
    day = [pd.Timestamp(x) for x in day]
    starts = sorted(set(range(0, len(r))))
    # старт — перша угода кожного дня
    firsts = [k for k in range(len(r)) if k == 0 or day[k] != day[k - 1]][::step]
    res = [run_from(r, day, k, risk, eq0, floor, target, dstop) for k in firsts]
    res = [x for x in res if x[0] != -1]
    if not res:
        return dict(n=0)
    a = np.array(res)
    ok = a[a[:, 0] == 1]
    return dict(n=len(a), p=round(a[:, 0].mean(), 3), med_days=float(np.median(ok[:, 1])) if len(ok) else np.nan,
                med_trades=float(np.median(ok[:, 2])) if len(ok) else np.nan,
                fail_days=float(np.median(a[a[:, 0] == 0][:, 1])) if (a[:, 0] == 0).any() else np.nan)
