"""Події з чітким часом (запит 17.12). Режим evt:SYM.
news — дні даних США о 08:30 NY (зарплати NFP, інфляція CPI, роздріб тощо). День вважаємо «днем новин», якщо діапазон 08:30–08:34
       більший за 3 медіани того ж вікна за попередні 60 днів (видно вже о 08:35, без заглядання вперед). Через K хвилин після 08:30:
       follow — у бік руху від закриття 08:29, стоп за протилежним екстремумом вікна; fade — проти руху, стоп за екстремумом вікна.
       Виходи: 2R, 11:00 NY, 15:55 NY. Поле w = 1, якщо це перша п'ятниця місяця (зазвичай NFP).
       Контроль: ті самі правила в звичайні дні (v починається з "calm").
gap  — понеділковий геп: відкриття неділі (17:00 NY) проти закриття п'ятниці. Вхід о 17:05 NY у бік закриття гепу, ціль — закриття п'ятниці,
       стоп — ще один розмір гепу від входу; вихід не пізніше понеділка 11:00 NY. Лише гепи ≥ 0,1 денного ATR. Також «go» — у бік гепу.
"""
import numpy as np
import pandas as pd

from deep import ACOST
from ideas import emit
from intra import sim
from wtx import load_any


def run(arg):
    sym = arg.split(":")[0]
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    n = len(c)
    split_i = int(n * 0.7)
    ny = m1.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = ny.normalize().tz_localize(None).to_numpy()
    dow = ny.dayofweek.to_numpy()
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    print("DATA", sym, n, m1.index[0], m1.index[-1], flush=True)
    z = np.zeros(1, dtype=np.int64)

    def at(a, b, minute):
        k = np.searchsorted(mm[a:b], minute)
        return a + k if k < b - a and mm[a + k] == minute else -1

    # денний діапазон для ATR
    rng = np.array([h[a:b].max() - l[a:b].min() for a, b in zip(st, en)])
    atr = pd.Series(rng).rolling(14).mean().shift(1).to_numpy()

    # ---- news
    r5 = []
    for k, (a, b) in enumerate(zip(st, en)):
        i29, i34 = at(a, b, 509), at(a, b, 514)
        r5.append(h[i29 + 1:i34 + 1].max() - l[i29 + 1:i34 + 1].min() if i29 >= 0 and i34 > i29 else np.nan)
    r5 = pd.Series(r5)
    med = r5.rolling(60, min_periods=20).median().shift(1).to_numpy()
    r5 = r5.to_numpy()
    for k, (a, b) in enumerate(zip(st, en)):
        if not np.isfinite(r5[k]) or not np.isfinite(med[k]) or med[k] <= 0 or dow[a] > 4:
            continue
        news = r5[k] > 3 * med[k]
        i29, i11, i1555 = at(a, b, 509), at(a, b, 660), at(a, b, 955)
        if min(i29, i11, i1555) < 0:
            continue
        d = pd.Timestamp(dd[a])
        first_fri = int(dow[a] == 4 and d.day <= 7)
        p = int(a >= split_i)
        for K in (5, 15, 30):
            ik = at(a, b, 509 + K)
            if ik < 0 or ik >= i11:
                continue
            mv = c[ik] - c[i29]
            if mv == 0:
                continue
            hi, lo = h[i29 + 1:ik + 1].max(), l[i29 + 1:ik + 1].min()
            for mode in ("follow", "fade"):
                side = int(np.sign(mv)) * (1 if mode == "follow" else -1)
                sp = (lo if side == 1 else hi) if mode == "follow" else (lo - (hi - lo) if side == 1 else hi + (hi - lo))
                e = c[ik]
                R = side * (e - sp)
                if R <= cost:
                    continue
                for ev, tg, ie in (("2R", e + side * 2 * R, i1555), ("11", 0.0, i11), ("eod", 0.0, i1555)):
                    px = sim(h, l, c, np.array([ik]), np.array([side]), np.array([sp]), np.array([tg]), np.array([ie]), np.zeros(1), z)[0]
                    emit("news", f"{'news' if news else 'calm'}|{K}|{mode}|{ev}", d, side, (px - cost) / R, first_fri, p)

    # ---- gap (неділя 17:00 NY проти п'ятниці 16:59)
    for k in range(1, len(st)):
        a, b = st[k], en[k]
        if dow[a] != 6:  # неділя
            continue
        io = at(a, b, 1020)
        ie5 = at(a, b, 1025)
        if io < 0 or ie5 < 0:
            continue
        # п'ятниця — попередня торгова доба
        kf = k - 1 if dow[st[k - 1]] == 4 else (k - 2 if k >= 2 and dow[st[k - 2]] == 4 else -1)
        if kf < 0:
            continue
        pa, pb = st[kf], en[kf]
        ifc = pb - 1
        gap = c[io] - c[ifc]
        A = atr[kf] if np.isfinite(atr[kf]) else np.nan
        if not np.isfinite(A) or abs(gap) < 0.1 * A:
            continue
        # понеділок 11:00
        if k + 1 >= len(st):
            continue
        ma, mb = st[k + 1], en[k + 1]
        iend = at(ma, mb, 660)
        if iend < 0:
            continue
        p = int(a >= split_i)
        d = pd.Timestamp(dd[a])
        e = c[ie5]
        for mode in ("fade", "go"):
            side = -int(np.sign(gap)) if mode == "fade" else int(np.sign(gap))
            R = abs(gap)
            sp = e - side * R
            tg = c[ifc] if mode == "fade" else e + side * R
            if side * (tg - e) <= 0:
                continue
            px = sim(h, l, c, np.array([ie5]), np.array([side]), np.array([sp]), np.array([tg]), np.array([iend]), np.zeros(1), z)[0]
            emit("gap", mode, d, side, (px - cost) / R, round(abs(gap) / A, 2), p)
