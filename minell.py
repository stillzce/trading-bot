"""21.12: два ринки разом. Режим minell:A,B (кеші 5 інструментів уже є) або minell:BTCUSDT,ETHUSDT. Усе до витрат, bp.
  LL — лідер A рухнув за L хв сильніше k сигм, а B пройшов менше третини свого «нормального» ходу (бета × рух A) → B у бік A, H хвилин.
  SMT — розбіжність: A зняв рівень (вчорашній хай/лоу або нічний) і за 15 хв закрився назад, а B свій рівень НЕ зняв → проти зняття.
        Контроль: те саме, але B теж зняв. Стоп за екстремумом, вихід 2R або кінець сесії 15:55 NY. Друк TD."""
import json

import numpy as np
import pandas as pd

from wtx import load_any


def run(arg):
    A, B = arg.split(":")[0].split(",")
    a, b = load_any(A)[0], load_any(B)[0]
    j = a[["high", "low", "close"]].join(b[["high", "low", "close"]], how="inner", lsuffix="a", rsuffix="b").astype(float)
    print("DATA", A, B, len(j), j.index[0], j.index[-1], flush=True)
    ix = j.index
    ny = ix.tz_convert("America/New_York")
    mn = (ny.hour * 60 + ny.minute).to_numpy()
    day = ny.normalize().tz_localize(None).to_numpy()
    split = ix >= "2024-10-01"
    for X, Y, x, y in ((A, B, "a", "b"), (B, A, "b", "a")):
        cx, cy = np.log(j["close" + x].to_numpy()), np.log(j["close" + y].to_numpy())
        for L in (1, 5, 15):
            rx = np.r_[np.full(L, np.nan), cx[L:] - cx[:-L]] * 1e4
            ry = np.r_[np.full(L, np.nan), cy[L:] - cy[:-L]] * 1e4
            ok = np.r_[np.full(L, False), (ix[L:] - ix[:-L]) == pd.Timedelta(minutes=L)]
            rx[~ok] = np.nan; ry[~ok] = np.nan
            W = 7200
            sx = pd.Series(rx).rolling(W, min_periods=2000).std().shift(1).to_numpy()
            beta = (pd.Series(rx * ry).rolling(W, min_periods=2000).mean() / pd.Series(rx ** 2).rolling(W, min_periods=2000).mean()).shift(1).to_numpy()
            exp = beta * rx
            for k in (3, 5):
                lag = (np.abs(rx) > k * sx) & (ry * np.sign(exp) < np.abs(exp) / 3) & (np.abs(beta) > 0.2)
                for H in (1, 5, 15, 30):
                    f = np.r_[cy[H:] - cy[:-H], np.full(H, np.nan)] * 1e4
                    keep, last = [], -1
                    for i in np.flatnonzero(lag & np.isfinite(f)):
                        if i > last and (ix[i + H] - ix[i]).seconds <= (H + 3) * 60:
                            keep.append(i); last = i + H
                    if len(keep) < 40:
                        continue
                    keep = np.array(keep); r = np.sign(exp[keep]) * f[keep]
                    for per, m in (("old", ~split[keep]), ("new", split[keep])):
                        if m.sum() > 20:
                            q = r[m]
                            print("LL", json.dumps(dict(lead=X, lag=Y, L=L, k=k, H=H, per=per, n=int(m.sum()), m=round(float(q.mean()), 2),
                                                        t=round(float(q.mean() / q.std() * np.sqrt(len(q))), 1))))
    brk = np.r_[0, np.flatnonzero(day[1:] != day[:-1]) + 1, len(day)]
    pv = None
    for u, v in zip(brk[:-1], brk[1:]):
        i0, i1 = u + np.searchsorted(mn[u:v], 570), u + np.searchsorted(mn[u:v], 955) - 1
        if i1 - i0 < 300 or i0 - u < 60:
            continue
        cur = (u, i0, i1)
        if pv:
            for X, x, y in ((A, "a", "b"), (B, "b", "a")):
                hx, lx, c = (j[k + x].to_numpy() for k in ("high", "low", "close"))
                hy, ly = j["high" + y].to_numpy(), j["low" + y].to_numpy()
                for lv, (p, q) in (("pd", (pv[1], pv[2] + 1)), ("on", (u, i0))):
                    for s in (-1, 1):       # -1: зняли хай → шорт
                        LX = hx[p:q].max() if s < 0 else lx[p:q].min()
                        LY = hy[p:q].max() if s < 0 else ly[p:q].min()
                        T = np.flatnonzero((hx[i0:i1 - 60] > LX) if s < 0 else (lx[i0:i1 - 60] < LX))
                        if not len(T):
                            continue
                        k0 = i0 + T[0]
                        for m in range(k0, min(k0 + 16, i1 - 30)):
                            if (mn[m] + 1) % 5 == 0 and ((c[m] < LX) if s < 0 else (c[m] > LX)):
                                sm = int(not ((hy[i0:m + 1].max() > LY) if s < 0 else (ly[i0:m + 1].min() < LY)))
                                st = hx[k0:m + 1].max() if s < 0 else lx[k0:m + 1].min()
                                e, R = c[m], abs(st - c[m])
                                if R / e < 2e-4:
                                    break
                                px = None
                                for z in range(m + 1, i1 + 1):
                                    if (hx[z] >= st) if s < 0 else (lx[z] <= st):
                                        px = st; break
                                    if (lx[z] <= e - 2 * R) if s < 0 else (hx[z] >= e + 2 * R):
                                        px = e + s * 2 * R; break
                                px = c[i1] if px is None else px
                                print("TD", json.dumps(dict(f="smt", sym=X, d=str(day[u])[:10], lv=lv, s=s, smt=sm, rb=round(R / e * 1e4, 1),
                                                            g=round(s * (px / e - 1) * 1e4, 2)), separators=(",", ":")))
                                break
        pv = cur
    print("DONE", flush=True)
