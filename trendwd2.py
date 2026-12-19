"""20.12 (2): «Тренд тижня й дня» — інші години входу + WaveTrend по-новому (на старших ТФ). Режим trendwd2:SYM.
Фільтр F (як у trendwd, er > 0.35): тижневий WT у бік угоди > 30, денний Supertrend у бік угоди, денна ефективність > 0.35.
Входи (на відкритті години; одна угода за раз, одна на день):
  hHH        — фільтр F, вхід о HH:00 UTC (HH = 10, 11, 12, 13, 14, 15, 16);
  wd_x0      — тижневий WT у бік угоди > 30 + денний WT перетнув свою сигнальну лінію в наш бік нижче 0 (відкат у тренді
               тижня закінчився); вхід о 13:00 наступного дня після цієї денної свічки;
  wd_x       — те саме, але без умови «нижче 0»;
  h4_x       — фільтр F + на H4 WT перетнув сигнальну лінію в наш бік нижче 0 (відкат на H4) → вхід на наступній годині (07–20);
  h4_os      — фільтр F + на H4 WT вийшов із зони ≤ −53 у наш бік → вхід на наступній годині (07–20).
Виходи: tp3 — стоп 0.5 ADR, тейк 3R, ліміт 5 днів;
        wtx — стоп 0.5 ADR, вихід, коли денний WT дійшов до +60 у наш бік (на відкритті наступної години), ліміт 20 днів;
        wt0 — стоп 0.5 ADR, вихід, коли денний WT перетнув 0 проти угоди, ліміт 20 днів.
Нульова лінія WT (входи): wd_z — денний WT перетнув 0 у бік тижневого тренду (вхід 13:00); h4_z — фільтр F + H4 WT перетнув 0;
  h4_zr / h1_zr — фільтр F + відскок від нуля на H4 / H1 (WT відкотився в −20…+20, не пробивши, і перетнув сигнальну в наш бік).
"""
import json

import numpy as np
import pandas as pd

import mtfst2 as M
from mtfst6 import er


def ind(b, idx_close, minutes):
    h, l, c = (b[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    ap = (h + l + c) / 3
    esa = M.ema(ap, 14)
    d = M.ema(np.abs(ap - esa), 14)
    ci = np.nan_to_num((ap - esa) / np.where(d > 0, 0.015 * d, np.nan))
    wt = M.ema(ci, 28)
    wt2 = pd.Series(wt).rolling(4, min_periods=1).mean().to_numpy()
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    st = M.supertrend(h, l, c, M.rma(tr, 10), 3.0)
    end_t = (b.index + pd.Timedelta(minutes=minutes)).asi8
    ptr = np.searchsorted(end_t, idx_close.asi8, side="right") - 1
    return dict(c=c, wt=wt, wt2=wt2, st=st, ptr=ptr)


def run(arg):
    sym = arg.split(":")[0]
    from wtx import load_any
    import mtfx
    mtfx.POINT.setdefault("DEUIDXEUR", 1e-3)
    m1, _ = load_any(sym)
    m1 = m1.astype(np.float64)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    H = m1.resample("1h").agg(agg).dropna()
    print("DATA", sym, len(H), H.index[0], H.index[-1], flush=True)
    o, h, l, c = (H[k].to_numpy() for k in ("open", "high", "low", "close"))
    idx = H.index
    n = len(c)
    dd = m1.resample("1D").agg(agg).dropna()
    ww = m1.resample("W-SUN", label="left", closed="left").agg(agg).dropna()
    h4 = m1.resample("4h").agg(agg).dropna()
    D, W, Q = ind(dd, idx, 1440), ind(ww, idx, 10080), ind(h4, idx, 240)   # закриті на момент відкриття години
    adr = pd.Series((dd.high - dd.low).to_numpy()).rolling(14).mean().shift(1).to_numpy()
    adr_h = pd.Series(adr, index=dd.index).reindex(idx.floor("1D")).to_numpy()
    hr = idx.hour.to_numpy()
    day = idx.floor("1D").asi8
    cost = M.COST[sym]
    split_t = idx[int(n * 0.7)]
    pdp, pwp, pq = D["ptr"], W["ptr"], Q["ptr"]
    ok = (pdp >= 30) & (pwp >= 30) & (pq >= 30) & np.isfinite(adr_h)
    pdc, pwc, pqc = np.clip(pdp, 1, None), np.clip(pwp, 1, None), np.clip(pq, 1, None)
    wtw = W["wt"][pwc]
    wdir = np.where(wtw > 30, 1, np.where(wtw < -30, -1, 0))
    erd = np.array([er(D["c"], p, 20) if p >= 25 else 0.0 for p in pdc])
    F = np.where((wdir == 1) & (D["st"][pdc] == 1) & (erd > 0.35), 1,
                 np.where((wdir == -1) & (D["st"][pdc] == -1) & (erd > 0.35), -1, 0))
    F[~ok] = 0
    # денний перетин WT1/WT2 на останній закритій денній свічці
    dwt, dwt2 = D["wt"], D["wt2"]
    dx_up = (dwt[pdc] > dwt2[pdc]) & (dwt[pdc - 1] <= dwt2[pdc - 1])
    dx_dn = (dwt[pdc] < dwt2[pdc]) & (dwt[pdc - 1] >= dwt2[pdc - 1])
    qwt, qwt2 = Q["wt"], Q["wt2"]
    qnew = np.r_[False, pq[1:] != pq[:-1]]   # перша година після закриття H4
    qx_up = qnew & (qwt[pqc] > qwt2[pqc]) & (qwt[pqc - 1] <= qwt2[pqc - 1])
    qx_dn = qnew & (qwt[pqc] < qwt2[pqc]) & (qwt[pqc - 1] >= qwt2[pqc - 1])
    qos_up = qnew & (qwt[pqc] > -53) & (qwt[pqc - 1] <= -53)
    qos_dn = qnew & (qwt[pqc] < 53) & (qwt[pqc - 1] >= 53)
    E = {}
    for HH in (10, 11, 12, 13, 14, 15, 16):
        E[f"h{HH}"] = np.where(hr == HH, F, 0)
    base_w = np.where(ok, wdir, 0)
    E["wd_x0"] = np.where((hr == 13) & (base_w == 1) & dx_up & (dwt[pdc] < 0), 1,
                          np.where((hr == 13) & (base_w == -1) & dx_dn & (dwt[pdc] > 0), -1, 0))
    E["wd_x"] = np.where((hr == 13) & (base_w == 1) & dx_up, 1, np.where((hr == 13) & (base_w == -1) & dx_dn, -1, 0))
    sess = (hr >= 7) & (hr < 20)
    E["h4_x"] = np.where(sess & (F == 1) & qx_up & (qwt[pqc] < 0), 1, np.where(sess & (F == -1) & qx_dn & (qwt[pqc] > 0), -1, 0))
    E["h4_os"] = np.where(sess & (F == 1) & qos_up, 1, np.where(sess & (F == -1) & qos_dn, -1, 0))
    # ---- нульова лінія WT
    E["wd_z"] = np.where((hr == 13) & (base_w == 1) & (dwt[pdc] > 0) & (dwt[pdc - 1] <= 0), 1,
                         np.where((hr == 13) & (base_w == -1) & (dwt[pdc] < 0) & (dwt[pdc - 1] >= 0), -1, 0))
    E["h4_z"] = np.where(sess & (F == 1) & qnew & (qwt[pqc] > 0) & (qwt[pqc - 1] <= 0), 1,
                         np.where(sess & (F == -1) & qnew & (qwt[pqc] < 0) & (qwt[pqc - 1] >= 0), -1, 0))
    # відскок від нуля: WT відкотився до зони −20…+20, не пробивши −20, і WT1 перетнув WT2 у наш бік
    mn6 = pd.Series(qwt).rolling(6, min_periods=1).min().to_numpy()
    mx6 = pd.Series(qwt).rolling(6, min_periods=1).max().to_numpy()
    zr_u = qx_up & (np.abs(qwt[pqc]) < 20) & (mn6[pqc] > -20)
    zr_d = qx_dn & (np.abs(qwt[pqc]) < 20) & (mx6[pqc] < 20)
    E["h4_zr"] = np.where(sess & (F == 1) & zr_u, 1, np.where(sess & (F == -1) & zr_d, -1, 0))
    hb = ind(H, idx + pd.Timedelta(minutes=59), 60)   # годинний WT на закритті поточної години → вхід на наступній
    hwt, hwt2 = hb["wt"], hb["wt2"]
    hx_up = np.r_[False, (hwt[1:] > hwt2[1:]) & (hwt[:-1] <= hwt2[:-1])]
    hx_dn = np.r_[False, (hwt[1:] < hwt2[1:]) & (hwt[:-1] >= hwt2[:-1])]
    hmn = pd.Series(hwt).rolling(8, min_periods=1).min().to_numpy(); hmx = pd.Series(hwt).rolling(8, min_periods=1).max().to_numpy()
    h1u = np.r_[False, (hx_up & (np.abs(hwt) < 20) & (hmn > -20))[:-1]]
    h1d = np.r_[False, (hx_dn & (np.abs(hwt) < 20) & (hmx < 20))[:-1]]
    E["h1_zr"] = np.where(sess & (F == 1) & h1u, 1, np.where(sess & (F == -1) & h1d, -1, 0))
    dnew = np.r_[False, pdp[1:] != pdp[:-1]]

    def walk(a, e, stop, side, mode):
        R = abs(e - stop)
        end = min(n - 1, a + (120 if mode == "tp3" else 480))
        for k in range(a, end + 1):
            if mode == "wtx" and k > a and dnew[k] and dwt[pdc[k]] * side >= 60 and dwt[pdc[k] - 1] * side < 60:
                return (o[k] - e) * side / R, k
            if mode == "wt0" and k > a and dnew[k] and dwt[pdc[k]] * side < 0 and dwt[pdc[k] - 1] * side >= 0:
                return (o[k] - e) * side / R, k
            lo, hi = (l[k], h[k]) if side == 1 else (-h[k], -l[k])
            if lo <= stop * side:
                return -1.0, k
            if mode == "tp3" and hi >= (e + side * 3 * R) * side:
                return 3.0, k
        return (c[end] - e) * side / R, end

    for name, S in E.items():
        for mode in ("tp3", "wtx", "wt0"):
            busy, last_day = -1, None
            for i in np.flatnonzero(S != 0):
                if i <= busy or day[i] == last_day or i >= n - 2:
                    continue
                side = int(S[i])
                e = o[i]
                R = 0.5 * adr_h[i]
                if not np.isfinite(R) or R <= 0:
                    continue
                r, k = walk(i, e, e - side * R, side, mode)
                r -= cost / R
                print("TD", json.dumps({"sym": sym, "ent": name, "ex": mode, "t": str(idx[i])[:13], "tx": str(idx[k])[:13],
                                        "s": side, "te": int(idx[i] >= split_t), "R": round(float(r), 3)}, separators=(",", ":")))
                busy, last_day = k, day[i]
