"""Нові логіки WaveTrend + VWAP усередині дня (запит 17.12). Режим wtv:SYM.
Сесія: індекси США 09:30–15:55 NY; золото/валюти 03:00–11:55 NY (Лондон + ранок NY). VWAP рахується від початку сесії (тиковий об'єм).
WT 14/28 на M5 (і на H1 для mtf). «Сигнал BK» = WT1 перетнув WT2 знизу вгору, будучи нижче −53 (лонг), або зверху вниз вище +53 (шорт).
mom    — навпаки до bkv against: розворотний сигнал WT під VWAP (над VWAP) → угода в бік руху, стоп за екстремумом 30 хв.\nСімейства (до 3 сигналів на день, мінімум 30 хв між ними):
  div    — дивергенція: новий BK-сигнал, ціна нижче (вище) лоу (хая) попереднього BK-сигналу за останні 4 год, а WT — вище (нижче).
  bkv    — BK-сигнал + положення відносно VWAP: «with» (лонг над VWAP — купити відкат у сильний день), «against» (лонг під VWAP — повернення до VWAP).
  mtf    — BK-сигнал на M5 лише коли WT на H1 іде в той самий бік (WT1 > WT2 для лонга).
  vrec   — повернення над VWAP: після ≥30 хв під VWAP перша M5 закрилась над ним і WT M5 > 0 → лонг (дзеркально шорт).
  bandwt — ціна за смугою VWAP ± 2σ і BK-сигнал проти руху → до VWAP.
  drive  — «сильний старт»: через 30 хв після початку сесії ціна вище відкриття і вище VWAP, WT M5 > 0 → лонг до кінця сесії (дзеркально шорт).
Стоп — екстремум останніх 30 хв (для drive — екстремум сесії). Виходи: 2R, 3R, VWAP (де логічно), кінець сесії.
"""
import numpy as np
import pandas as pd

import deep as _deep
from deep import ACOST
from ideas import emit
from intra import sim
from wtx import load_any

ACOST.update({"USA30IDXUSD": 3.0, "DEUIDXEUR": 1.5})
SESS = {"USA500IDXUSD": (570, 955), "USATECHIDXUSD": (570, 955), "USA30IDXUSD": (570, 955),
        "XAUUSD": (180, 715), "EURUSD": (180, 715), "GBPUSD": (180, 715)}


def run(arg):
    sym = arg.split(":")[0]
    if sym in ("USA30IDXUSD", "DEUIDXEUR"):
        import mtfx
        mtfx.POINT[sym] = 1e-3
    m1, _ = load_any(sym)
    cost = ACOST[sym]
    h, l, c = (m1[k].to_numpy().astype(np.float64) for k in ("high", "low", "close"))
    v = m1["volume"].to_numpy().astype(np.float64) if "volume" in m1 else np.ones(len(c))
    v = np.where(v > 0, v, 1.0)
    n = len(c)
    split_i = int(n * 0.7)
    s0, s1 = SESS[sym]
    # WT на M5 і H1 (блоки по індексу, як в orb2)
    W = {}
    for k in (5, 60):
        nb = n // k
        W[k] = _deep.wt_nb(h[:nb * k].reshape(nb, k).max(1), l[:nb * k].reshape(nb, k).min(1), c[:nb * k].reshape(nb, k)[:, -1], 14, 28)

    def wtv(k, i):  # (wt1, wt2) останнього закритого бару ТФ k на хвилинці i
        kb = (i + 1) // k - 1
        if kb < 1 or kb >= len(W[k][0]):
            return np.nan, np.nan, np.nan, np.nan
        return W[k][0][kb], W[k][1][kb], W[k][0][kb - 1], W[k][1][kb - 1]

    ny = m1.index.tz_convert("America/New_York")
    mm = (ny.hour * 60 + ny.minute).to_numpy()
    dd = ny.normalize().tz_localize(None).to_numpy()
    brk = np.flatnonzero(dd[1:] != dd[:-1]) + 1
    st, en = np.r_[0, brk], np.r_[brk, n]
    print("DATA", sym, n, m1.index[0], m1.index[-1], flush=True)
    z = np.zeros(1, dtype=np.int64)

    def trade(f, vv, d, side, ent, sp, tg, ie, p, extra=np.nan):
        e = c[ent]
        R = side * (e - sp)
        if R <= cost:
            return
        px = sim(h, l, c, np.array([ent]), np.array([side]), np.array([sp]), np.array([tg]), np.array([ie]), np.zeros(1), z)[0]
        emit(f, vv, d, side, (px - cost) / R, extra, p)

    def exits(f, tag, d, side, ent, sp, ie, p, vw=None):
        e = c[ent]
        R = side * (e - sp)
        for ev, tg in (("2R", e + side * 2 * R), ("3R", e + side * 3 * R), ("eod", 0.0)):
            trade(f, f"{tag}|{ev}", d, side, ent, sp, tg, ie, p)
        if vw is not None and side * (vw - e) > 0:
            trade(f, f"{tag}|vwap", d, side, ent, sp, vw, ie, p)

    for a, b in zip(st, en):
        x = mm[a:b]
        i0 = a + np.searchsorted(x, s0)
        i1 = a + np.searchsorted(x, s1) - 1
        if i1 - i0 < 200 or mm[i0] != s0:
            continue
        p = int(i0 >= split_i)
        d = pd.Timestamp(dd[a])
        tp = (h[i0:i1 + 1] + l[i0:i1 + 1] + c[i0:i1 + 1]) / 3
        vv_ = v[i0:i1 + 1]
        cv = np.cumsum(tp * vv_)
        cvol = np.cumsum(vv_)
        vwap = cv / cvol
        var = np.maximum(np.cumsum(tp * tp * vv_) / cvol - vwap ** 2, 0)
        sd = np.sqrt(var)
        last = {}  # останній BK-сигнал кожного напряму: (індекс, ціна-екстремум, wt)
        cnt = {}

        def ok(fam, j):
            k_ = cnt.get(fam, (0, -10 ** 9))
            return k_[0] < 3 and j - k_[1] >= 30

        def mark(fam, j):
            k_ = cnt.get(fam, (0, -10 ** 9))
            cnt[fam] = (k_[0] + 1, j)

        below_since = None
        above_since = None
        drive_done = False
        for j in range(i0 + 30, i1 - 15):
            if (j - i0) % 5 != 4:  # лише на закритті M5 (від початку сесії)
                continue
            q = j - i0
            vw = vwap[q]
            w1, w2, w1p, w2p = wtv(5, j)
            if not np.isfinite(w1):
                continue
            ext_lo, ext_hi = l[j - 29:j + 1].min(), h[j - 29:j + 1].max()
            # --- drive
            if not drive_done and q >= 29:
                drive_done = True
                side = 1 if (c[j] > c[i0] and c[j] > vw and w1 > 0) else (-1 if (c[j] < c[i0] and c[j] < vw and w1 < 0) else 0)
                if side:
                    sp = l[i0:j + 1].min() if side == 1 else h[i0:j + 1].max()
                    exits("drive", "base", d, side, j, sp, i1, p)
            # --- vrec
            if c[j] < vw:
                below_since = j if below_since is None else below_since
                if above_since is not None and j - above_since >= 30 and w1 < 0 and ok("vrec", j):
                    mark("vrec", j)
                    exits("vrec", "base", d, -1, j, ext_hi, i1, p)
                above_since = None
            else:
                above_since = j if above_since is None else above_since
                if below_since is not None and j - below_since >= 30 and w1 > 0 and ok("vrec", j):
                    mark("vrec", j)
                    exits("vrec", "base", d, 1, j, ext_lo, i1, p)
                below_since = None
            # --- BK-сигнал
            bk = 1 if (w1p <= w2p and w1 > w2 and w1 < -53) else (-1 if (w1p >= w2p and w1 < w2 and w1 > 53) else 0)
            if not bk:
                continue
            ext = ext_lo if bk == 1 else ext_hi
            prev = last.get(bk)
            last[bk] = (j, ext, w1)
            # div
            if prev is not None and j - prev[0] <= 240 and ok("div", j):
                if (bk == 1 and ext < prev[1] and w1 > prev[2]) or (bk == -1 and ext > prev[1] and w1 < prev[2]):
                    mark("div", j)
                    exits("div", "base", d, bk, j, ext, i1, p, vw)
            # mom: навпаки — сигнал WT на розворот проти VWAP вважаємо пасткою і йдемо в бік руху
            if bk * (c[j] - vw) < 0 and ok("mom", j):
                mark("mom", j)
                band = abs(c[j] - vw) > 2 * sd[q]
                exits("mom", "band" if band else "in", d, -bk, j, ext_hi if bk == 1 else ext_lo, i1, p)
            # bkv
            if ok("bkv", j):
                mark("bkv", j)
                tag = "with" if bk * (c[j] - vw) > 0 else "against"
                exits("bkv", tag, d, bk, j, ext, i1, p, vw if tag == "against" else None)
            # mtf
            h1, h2, _, _ = wtv(60, j)
            if np.isfinite(h1) and bk * (h1 - h2) > 0 and ok("mtf", j):
                mark("mtf", j)
                exits("mtf", "base", d, bk, j, ext, i1, p, vw)
            # bandwt
            if ((bk == 1 and c[j] < vw - 2 * sd[q]) or (bk == -1 and c[j] > vw + 2 * sd[q])) and ok("bandwt", j):
                mark("bandwt", j)
                exits("bandwt", "base", d, bk, j, ext, i1, p, vw)
