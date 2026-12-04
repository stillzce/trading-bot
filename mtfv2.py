"""Дослідницький рушій MTF v2 (правила з документа «MTF v2 — правила стратегії», 30.11). Бота НЕ змінює.
Режим mtfv2:SYM:YEAR — хвилинки Binance за рік (+місяць розігріву), денні свічки з 2019 для FVG дня/тижня.

Вхід (лонг; шорт дзеркально):
 1) тригер — WT будь-якого ТФ (M1…H12) входить у зону ≤ −60 на закритій свічці → сетап, екстремум = мінімум від старту;
 2) зона закріпу — ведмежі FVG (над ціною) ТФ ≥ найменшого ТФ у зоні; суміжні FVG одного ТФ = одна зона;
 3) закріп — свічка ТФ зони закрилась вище верху зони (власний край FVG, без гнотів);
    якщо над ціною в межах 1.5 ATR M15 (або ціна всередині) є ведмежий FVG СТАРШОГО ТФ — чекаємо закріп за ним;
 4) стоп — за екстремумом; 5) перешкода — найближчий ведмежий FVG над входом на ТФ, старших за ТФ закріпу,
    до тижня; до нього < 1R → не входимо (сетап живе далі).
Вихід: стоп; або після входу на будь-якому ТФ WT ≥ 60 (протилежна вершина) → найближчий бичачий FVG цього ТФ
під ціною; закриття свічки цього ТФ під ним → вихід усієї позиції; або 10 днів.
Позицій може бути кілька. Сетап = останнє дно: повторний вхід WT у зону на найстаршому ТФ сетапу = нове дно → новий сетап;
перший вхід іншого ТФ у зону = підтвердження того ж дна. Сетап живе ≤ 20 свічок найстаршого ТФ (≤ 48 год). Контекст — два прогони: з денним контекстом і без."""
import json
import time
import numpy as np
import pandas as pd
import mtf
from mtf import TFS
from bt4 import resample
from bt7 import session_table_crypto, FEE
from mtffeat import load
from turtlebig import URL
from turtleflow import get_rows, fl
from concurrent.futures import ThreadPoolExecutor

NEAR = 1.5
OBST_R = 1.0
TFX = TFS + ["1D", "1W"]


def daily(sym, now):
    last_full = now.to_period("M").to_timestamp().tz_localize("UTC")
    m, urls = pd.Timestamp("2019-09-01", tz="UTC"), []
    while m < last_full:
        urls.append(f"{URL}/monthly/klines/{sym}/1d/{sym}-1d-{m:%Y-%m}.zip")
        m += pd.DateOffset(months=1)
    d = last_full
    while d < now.floor("D"):
        urls.append(f"{URL}/daily/klines/{sym}/1d/{sym}-1d-{d:%Y-%m-%d}.zip")
        d += pd.Timedelta(days=1)
    with ThreadPoolExecutor(16) as ex:
        parts = list(ex.map(get_rows, urls))
        miss = []
        for u, p in zip(urls, parts):
            if not p and "/monthly/" in u:
                mm0 = pd.Timestamp(u[-11:-4], tz="UTC")
                miss += [f"{URL}/daily/klines/{sym}/1d/{sym}-1d-{x:%Y-%m-%d}.zip"
                         for x in pd.date_range(mm0, mm0 + pd.DateOffset(months=1) - pd.Timedelta(days=1), freq="D")]
        parts += list(ex.map(get_rows, miss))
    rows = [r for p in parts if p for r in p]
    df = pd.DataFrame([(int(fl(r[0])), fl(r[1]), fl(r[2]), fl(r[3]), fl(r[4])) for r in rows],
                      columns=["t", "open", "high", "low", "close"])
    df["t"] = pd.to_datetime(np.where(df["t"] > 1e14, df["t"] // 1000, df["t"]), unit="ms", utc=True)
    df = df.set_index("t").sort_index()
    return df[~df.index.duplicated()]


class Book:
    """FVG одного ТФ. bull — під ціною (підтримка), bear — над ціною (опір). [lo, hi, j]."""

    def __init__(self):
        self.bull, self.bear = [], []
        self.prev_bull, self.prev_bear = [], []

    def close(self, j, h, l, c):
        if j >= 2:
            # 4-й елемент — «зону вже тестували»: після утворення ціна (тінню) заходила в неї
            for z in self.bull:
                if l[j] <= z[1]:
                    z[3] = 1
            for z in self.bear:
                if h[j] >= z[0]:
                    z[3] = 1
            if l[j] > h[j - 2]:
                self.bull.append([h[j - 2], l[j], j, 0])
            if h[j] < l[j - 2]:
                self.bear.append([h[j], l[j - 2], j, 0])
        cj = c[j]
        self.prev_bull, self.prev_bear = list(self.bull), list(self.bear)
        self.bull = [z for z in self.bull if cj >= z[0]]
        self.bear = [z for z in self.bear if cj <= z[1]]

    @staticmethod
    def merged(zs):
        if not zs:
            return []
        zs = sorted(zs, key=lambda z: z[0])
        out = [list(zs[0])]
        for z in zs[1:]:
            cur = out[-1]
            if z[0] <= cur[1] or abs(z[2] - cur[2]) <= 2:
                cur[0], cur[1], cur[2] = min(cur[0], z[0]), max(cur[1], z[1]), max(cur[2], z[2])
            else:
                out.append(list(z))
        return out


RUN_TST = (0,)  # які варіанти TESTED ганяти в бектесті
TESTED = 0  # 1 — FVG старшого ТФ, яку вже тестували, не блокує вхід; 2 — і не рахується перешкодою
OPPCANCEL = 1  # нове дно скасовує шортовий сетап, нова вершина — лонговий (увімкнено 03.12, ок Богдана)
EARLY = 0  # ранній вхід на зламі: 0 — ні, 1 — стоп під лоєм відкату, 2 — стоп під екстремумом дна
NEAR_MODE = "all"  # які старші ТФ блокують: all | x4 (≥4× ТФ закріпу) | h1 (від 1H)
LIFE = 480  # час життя сетапу, хв (8 год, погоджено 02.12); None — 20 свічок найстаршого ТФ
DBG = None  # список для діагностики (режим v2why); None — вимкнено

GATE_TFS = ["4H", "6H", "8H", "12H", "1D", "1W"]


def run_engine(D, DD, atr_at, bias_at, use_ctx, t_from, gate=0, opp=0):
    """D — ТФ M1…H12 (mtf.prep), DD — {'1D':…, '1W':…} масиви t,h,l,c. Повертає входи з результатами."""
    st = next(engine_gen(D, DD, atr_at, bias_at, use_ctx, t_from, gate, opp))
    a1 = D["1m"]
    trades = st["trades"]
    for p in st["pos"]:
        p.update(exit=a1["c"][-1], how="відкрита", t1=int(a1["t"][-1]))
        trades.append(p)
    return trades


def engine_gen(D, DD, atr_at, bias_at, use_ctx, t_from, gate=0, opp=0):
    """Той самий рушій, але покроковий (для живої торгівлі): обробляє всі наявні хвилинки і віддає стан
    {'pos','trades'}; коли викликаючий оновив D/DD (D.update(...)) — next() продовжує з наступної хвилинки."""
    books = {tf: Book() for tf in TFX}
    ti = {tf: 0 for tf in TFX}
    src = {**{tf: D[tf] for tf in TFS}, **DD}
    a1 = D["1m"]
    zone = {sg: {tf: False for tf in TFS} for sg in (1, -1)}
    setup = {1: None, -1: None}
    pos = []
    trades = []
    dday, dh, dl = None, None, None
    k = -1
    while True:
        k += 1
        if k >= len(a1["t"]):
            yield {"pos": pos, "trades": trades, "k": k}
            src = {**{tf: D[tf] for tf in TFS}, **DD}
            a1 = D["1m"]
            k -= 1
            continue
        t = int(a1["t"][k])
        hi1, lo1 = a1["h"][k], a1["l"][k]
        dk = (t - 1) // 1440  # поточна (незакрита) денна свічка, UTC
        if dk != dday:
            dday, dh, dl = dk, hi1, lo1
        else:
            dh, dl = max(dh, hi1), min(dl, lo1)
        closed = []
        for tf in TFX:
            arr = src[tf]
            j = ti[tf]
            if j < len(arr["t"]) and arr["t"][j] <= t:
                ti[tf] = j + 1
                books[tf].close(j, arr["h"], arr["l"], arr["c"])
                closed.append((tf, j))
        # 1) позиції: стоп і швидкий вихід
        still = []
        for p in pos:
            sg = p["sg"]
            if (sg == 1 and lo1 <= p["stop"]) or (sg == -1 and hi1 >= p["stop"]):
                p.update(exit=p["stop"], how="стоп", t1=t)
                trades.append(p)
                continue
            done = False
            for tf, j in closed:
                if tf not in TFS:
                    continue
                arr = D[tf]
                w, c = arr["w"][j], arr["c"][j]
                if w == w and w * sg >= 60 and tf not in p["arm"]:
                    zs = Book.merged(books[tf].bull if sg == 1 else [[-z[1], -z[0], z[2]] for z in books[tf].bear])
                    cc = c * sg
                    below = [z for z in zs if z[1] <= cc]
                    if below:
                        zb = max(below, key=lambda z: z[1])
                        p["arm"][tf] = zb[0]
                        p["armt"][tf] = (t, [zb[0] * sg, zb[1] * sg])
                if tf in p["arm"] and c * sg < p["arm"][tf]:
                    p.update(exit=c, how=f"вихід {tf}", t1=t, xz=p["armt"].get(tf))
                    trades.append(p)
                    done = True
                    break
            if done:
                continue
            if t - p["t0"] > 10 * 1440:
                p.update(exit=a1["c"][k], how="час", t1=t)
                trades.append(p)
                continue
            still.append(p)
        pos = still
        # 2) тригери і сетапи
        for tf, j in closed:
            if tf not in TFS:
                continue
            w = D[tf]["w"][j]
            if w != w:
                continue
            for sg in (1, -1):
                inz = w * sg <= -60
                if inz and not zone[sg][tf]:
                    s = setup[sg]
                    xi = TFS.index(tf)
                    if s is None or (tf in s["tfs"] and xi >= s["top"]):
                        # перше дно, або НОВЕ дно (WT вийшов із зони і зайшов знову) на найстаршому ТФ сетапу
                        # → новий сетап, старий інвалідовано
                        if DBG is not None:
                            DBG.append((t, sg, "новий сетап", f"WT {tf} у зоні ({w:.0f})" + (" — старий скинуто" if s else "")))
                        setup[sg] = {"start": t, "ext": D[tf]["l"][j] if sg == 1 else D[tf]["h"][j],
                                     "tmin": xi, "top": xi, "tfs": {tf}}
                        if OPPCANCEL and setup[-sg] is not None:
                            # нове дно скасовує шортовий сетап (і навпаки)
                            if DBG is not None:
                                DBG.append((t, -sg, "сетап скасовано", f"протилежне {'дно' if sg == 1 else 'вершина'} WT {tf}"))
                            setup[-sg] = None
                    elif tf not in s["tfs"]:
                        # те саме дно підтвердилось на іншому ТФ
                        s["tmin"] = min(s["tmin"], xi)
                        s["top"] = max(s["top"], xi)
                        s["tfs"].add(tf)
                        if DBG is not None:
                            DBG.append((t, sg, "підтвердження", f"WT {tf} у зоні ({w:.0f})"))
                zone[sg][tf] = inz
        for sg in (1, -1):
            s = setup[sg]
            if s is None:
                continue
            s["ext"] = min(s["ext"], lo1) if sg == 1 else max(s["ext"], hi1)
            if t - s["start"] > (LIFE if LIFE else min(48 * 60, 20 * mtf.MIN[TFS[s["top"]]])):
                if DBG is not None:
                    DBG.append((t, sg, "сетап прострочено", f"старт {s['start']}, найстарший ТФ {TFS[s['top']]}"))
                setup[sg] = None
                continue
            at = atr_at(t)
            if not at:
                continue
            # опір / підтримка у «лонгових» координатах (для шорта дзеркалимо)
            def res(tfx, sg=sg, untested=False):
                b = books[tfx]
                zs = b.bear if sg == 1 else [[-z[1], -z[0], z[2], z[3]] for z in b.bull]
                if untested:
                    zs = [z for z in zs if not z[3]]
                return Book.merged(zs)

            def sup(tfx, sg=sg):
                b = books[tfx]
                return b.bull if sg == 1 else [[-z[1], -z[0], z[2], z[3]] for z in b.bear]

            def try_enter(tf, c, zsel, stop, kind, s=s, sg=sg, at=at):
                """Спільні фільтри для будь-якого входу. True — увійшли."""
                cc = c * sg
                ti_ = TFS.index(tf)
                blocked = False
                for tfh in TFX[ti_ + 1:]:
                    mh = mtf.MIN.get(tfh, 1440 if tfh == "1D" else 10080)
                    if NEAR_MODE == "x4" and mh < 4 * mtf.MIN[tf]:
                        continue
                    if NEAR_MODE == "h1" and mh < 60:
                        continue
                    for z in res(tfh, untested=TESTED >= 1):
                        if z[1] > cc and z[0] <= cc + NEAR * at:
                            blocked = f"FVG {tfh} {z[0]*sg:.6g}–{z[1]*sg:.6g} прямо проти нас (<{NEAR} ATR)"
                            break
                    if blocked:
                        break
                if opp:
                    for tfo in (TFS if opp == 2 else TFS[ti_:]):
                        if zone[-sg][tfo]:
                            blocked = "проти нас дно/вершина"
                            break
                if not blocked and gate:
                    for tfh in GATE_TFS:
                        b = books[tfh]
                        alive = [(z[2], 1, z) for z in b.bull] + [(z[2], -1, z) for z in b.bear]
                        if not alive:
                            continue
                        _, dirn, z = max(alive, key=lambda x: x[0])
                        if dirn == -sg and ((sg == 1 and c < z[1]) or (sg == -1 and c > z[0])):
                            blocked = f"фільтр старших ТФ: останній FVG {tfh} {z[0]:.6g}–{z[1]:.6g} проти нас"
                            break
                    if not blocked:
                        dd = DD["1D"]; jd = ti["1D"]
                        if jd >= 2:
                            if sg == 1 and dh < dd["l"][jd - 2] and c < dd["l"][jd - 2]:
                                blocked = "денний FVG, що формується, проти нас"
                            if sg == -1 and dl > dd["h"][jd - 2] and c > dd["h"][jd - 2]:
                                blocked = "денний FVG, що формується, проти нас"
                if blocked:
                    if DBG is not None:
                        DBG.append((t, sg, "заблоковано", f"{kind} {tf} (зона {zsel[0]*sg:.6g}–{zsel[1]*sg:.6g}): {blocked}"))
                    return False
                if use_ctx and bias_at(t) != ("BULL" if sg == 1 else "BEAR"):
                    return False
                e = c
                R = sg * (e - stop)
                if R <= e * 0.0003:
                    return False
                obst = obst_tf = obst_z = None
                for tfh in TFX[ti_ + 1:]:
                    mh = mtf.MIN.get(tfh, 1440 if tfh == "1D" else 10080)
                    if NEAR_MODE == "x4" and mh < 4 * mtf.MIN[tf]:
                        continue
                    if NEAR_MODE == "h1" and mh < 60:
                        continue
                    for z in res(tfh, untested=TESTED >= 2):
                        if z[1] > cc:
                            d = max(0.0, z[0] - cc)
                            if obst is None or d < obst:
                                obst, obst_tf = d, tfh
                                obst_z = [z[0] * sg, z[1] * sg]
                obst_R = (obst / R) if obst is not None else 99.0
                if obst_R < OBST_R:
                    if DBG is not None:
                        DBG.append((t, sg, "заблоковано", f"{kind} {tf}: перешкода FVG {obst_tf} {obst_z} лише {obst_R:.2f}R "
                                    f"(вхід {e:.6g}, стоп {stop:.6g})"))
                    return False
                if DBG is not None:
                    DBG.append((t, sg, "ВХІД", f"{kind} {tf}, зона {zsel[0]*sg:.6g}–{zsel[1]*sg:.6g}, вхід {e:.6g}, стоп {stop:.6g}, перешкода {obst_R:.2f}R"))
                if t >= t_from:
                    pos.append({"sg": sg, "entry": e, "stop": stop, "R": R, "t0": t, "ftf": tf, "tmin": TFS[s["tmin"]],
                                "tfs": sorted(s["tfs"], key=TFS.index), "zone": [zsel[0] * sg, zsel[1] * sg],
                                "obst_R": round(obst_R, 2), "obst_tf": obst_tf, "obst_z": obst_z, "arm": {}, "armt": {}, "k0": k,
                                "start": s["start"], "ext": s["ext"], "kind": kind})
                return True

            entered = False
            # 2а) РАННІЙ ВХІД (гіпотеза 03.12): структура на ТФ дна — вищий лой (по закриттях) всередині свіжого
            #     FVG старшого ТФ, потім закриття вище останнього фрактального хаю → вхід без очікування закріпу
            if EARLY:
                ys = TFS[s["top"]]
                for tf, j in closed:
                    if tf != ys or j < 2:
                        continue
                    A = D[tf]
                    if A["t"][j - 1] - mtf.MIN[tf] < s["start"]:
                        continue
                    c2, c1, c0 = A["c"][j - 2] * sg, A["c"][j - 1] * sg, A["c"][j] * sg
                    stt = s.setdefault("st", {"H": None, "L": None, "Lw": None, "zone": None})
                    if c1 > c2 and c1 >= c0:
                        stt.update(H=c1, L=None, Lw=None, zone=None)
                    elif c1 < c2 and c1 <= c0 and stt["H"] is not None and c1 > s["ext"] * sg:
                        lw = min((A["l"][x] if sg == 1 else -A["h"][x]) for x in (j - 2, j - 1, j))
                        zin = None
                        for tfh in TFS[TFS.index(tf) + 1:]:
                            for z in sup(tfh):
                                if z[0] <= c1 <= z[1] and D[tfh]["t"][z[2]] >= s["start"]:
                                    zin = (tfh, z)
                                    break
                            if zin:
                                break
                        stt.update(L=c1, Lw=lw, zone=zin)
                    if stt["zone"] and stt["H"] is not None and c0 > stt["H"] >= c1:
                        stop = (stt["Lw"] if EARLY == 1 else s["ext"] * sg) * sg - sg * A["c"][j] * 0.0001
                        z = stt["zone"][1]
                        if try_enter(tf, A["c"][j], z, stop, f"ранній вхід (злам {tf}, FVG {stt['zone'][0]})"):
                            entered = True
                        stt.update(zone=None)
            if entered:
                setup[sg] = None
                continue
            for tf, j in closed:
                if tf not in TFS or TFS.index(tf) < s["tmin"]:
                    continue
                c = D[tf]["c"][j]
                cprev = D[tf]["c"][j - 1] if j >= 1 else c
                cc, pc, ext = c * sg, cprev * sg, s["ext"] * sg
                bk = books[tf]
                before = Book.merged(bk.prev_bear if sg == 1 else [[-z[1], -z[0], z[2]] for z in bk.prev_bull])
                hit = [z for z in before if z[0] > ext and pc <= z[1] < cc]
                if not hit:
                    if DBG is not None:
                        thru = [z for z in before if pc <= z[1] < cc]
                        if thru:
                            DBG.append((t, sg, "закріп без входу", f"{tf}: FVG {thru[0][0]*sg:.6g}–{thru[0][1]*sg:.6g} "
                                        f"за екстремумом сетапу {s['ext']:.6g}"))
                    continue
                zsel = max(hit, key=lambda z: z[1])
                if try_enter(tf, c, zsel, s["ext"] - sg * c * 0.0001, "закріп"):
                    setup[sg] = None
                    break

def manage_variants(sg, e, R, hh, ll, cc, n_orig, r_orig):
    """Альтернативний супровід тієї ж угоди по хвилинках (у R). Повертає словник варіантів.
    be1     — як зараз, але після +1R стоп у беззбиток
    hold_be — без швидкого виходу: стоп, після +1R беззбиток, максимум 10 днів
    trail2/trail3 — без швидкого виходу: після +1R стоп тягнеться на 2R / 3R нижче максимуму
    half2   — половина на +2R, решта як hold_be"""
    if len(hh) == 0:
        return {"r_be1": round(r_orig, 4), "r_hold_be": round(r_orig, 4), "r_trail2": round(r_orig, 4),
                "r_trail3": round(r_orig, 4), "r_half2": round(r_orig, 4)}
    hi = ((hh - e) if sg == 1 else (e - ll)) / R
    lo = ((ll - e) if sg == 1 else (e - hh)) / R
    last = sg * (cc[-1] - e) / R
    M = np.maximum.accumulate(hi)
    Mp = np.r_[-1e9, M[:-1]]  # максимум до поточної хвилини

    def run_stop(level, end, fallback):
        hit = np.flatnonzero(lo[:end] <= level[:end])
        return float(level[hit[0]]) if len(hit) else fallback

    be_lvl = np.where(Mp >= 1, 0.0, -1.0)
    out = {}
    n1 = max(1, min(n_orig, len(lo)))
    out["r_be1"] = run_stop(be_lvl, n1, r_orig)
    hold = run_stop(be_lvl, len(lo), last)
    out["r_hold_be"] = hold
    for d in (2, 3):
        lvl = np.where(Mp >= 1, np.maximum(0.0, Mp - d), -1.0)
        out[f"r_trail{d}"] = run_stop(lvl, len(lo), last)
    k2 = np.flatnonzero(hi >= 2)
    stop_hit = np.flatnonzero(lo <= be_lvl)
    if len(k2) and (not len(stop_hit) or k2[0] < stop_hit[0] or (k2[0] == stop_hit[0] and False)):
        out["r_half2"] = 0.5 * 2 + 0.5 * hold
    else:
        out["r_half2"] = hold
    return {k: round(float(v), 4) for k, v in out.items()}


def feat_ctx(m1, d1, fund, met, D, atr_at):
    """Готує масиви для ознак угоди (дослідження «що спільного в найкращих угодах»)."""
    c = m1["close"].to_numpy()
    T = D["1m"]["t"]
    qv = (m1["volume"] * m1["close"]).to_numpy() if "tbq" not in m1 else m1["volume"].to_numpy()
    tbq = m1["tbq"].to_numpy() if "tbq" in m1 else None
    cv = np.r_[0, np.cumsum(np.nan_to_num(qv))]
    ct = np.r_[0, np.cumsum(np.nan_to_num(tbq))] if tbq is not None else None
    hi = m1["high"].rolling(1440, min_periods=60).max().to_numpy()
    lo = m1["low"].rolling(1440, min_periods=60).min().to_numpy()
    dc = d1["close"]
    dt = (d1.index + pd.Timedelta(days=1)).values.astype("datetime64[m]").astype(np.int64)
    e20, e50, e200 = (dc.ewm(span=n, adjust=False).mean().to_numpy() for n in (20, 50, 200))
    w = dc.resample("W-MON", label="left", closed="left").last().dropna()
    wt_ = (w.index + pd.Timedelta(days=7)).values.astype("datetime64[m]").astype(np.int64)
    we10 = w.ewm(span=10, adjust=False).mean().to_numpy()
    fu_t = fund.index.values.astype("datetime64[m]").astype(np.int64) if fund is not None and len(fund) else None
    me = None
    if met is not None and len(met):
        me = (met.index.values.astype("datetime64[m]").astype(np.int64), met["oi"].to_numpy(), met["ls"].to_numpy(), met["top_ls"].to_numpy())
    return dict(c=c, T=T, cv=cv, ct=ct, hi=hi, lo=lo, dt=dt, dcl=dc.to_numpy(), e20=e20, e50=e50, e200=e200, wt=wt_, wc=w.to_numpy(),
                we10=we10, fu_t=fu_t, fu=(fund.to_numpy() if fu_t is not None else None), me=me, D=D, atr_at=atr_at)


def feat_at(F, x):
    try:
        sg, e, t0 = x["sg"], x["entry"], int(x["t0"])
        T, c = F["T"], F["c"]
        k = int(np.searchsorted(T, t0, side="right")) - 1
        f = {}
        ret = lambda m: sg * (c[k] / c[max(0, k - m)] - 1) * 100
        f["f_ret1h"], f["f_ret4h"], f["f_ret24h"], f["f_ret7d"] = (round(ret(m), 3) for m in (60, 240, 1440, 10080))
        a15 = F["atr_at"](t0) or np.nan
        f["f_atr_pct"] = round(a15 / e * 100, 4)
        f["f_stop_atr"] = round(x["R"] / a15, 3) if a15 == a15 else None
        rng = F["hi"][k] - F["lo"][k]
        pos = (c[k] - F["lo"][k]) / rng if rng > 0 else 0.5
        f["f_pos24"] = round(pos if sg == 1 else 1 - pos, 3)
        v1 = F["cv"][k + 1] - F["cv"][max(0, k - 59)]
        v7 = (F["cv"][k + 1] - F["cv"][max(0, k - 10079)]) / 168
        f["f_vol_ratio"] = round(v1 / v7, 3) if v7 > 0 else None
        if F["ct"] is not None:
            for nm, m in (("1h", 60), ("24h", 1440)):
                vv = F["cv"][k + 1] - F["cv"][max(0, k - m + 1)]
                tb = F["ct"][k + 1] - F["ct"][max(0, k - m + 1)]
                f["f_taker_" + nm] = round(sg * (tb / vv - 0.5), 4) if vv > 0 else None
        j = int(np.searchsorted(F["dt"], t0, side="right")) - 1
        if j >= 0:
            for nm in ("e20", "e50", "e200"):
                f["f_d_" + nm] = round(sg * (e / F[nm][j] - 1) * 100, 3)
            f["f_d_slope20"] = round(sg * (F["e20"][j] / F["e20"][max(0, j - 5)] - 1) * 100, 3)
        jw = int(np.searchsorted(F["wt"], t0, side="right")) - 1
        if jw >= 0:
            f["f_w_e10"] = round(sg * (e / F["we10"][jw] - 1) * 100, 3)
        if F["fu_t"] is not None:
            q = int(np.searchsorted(F["fu_t"], t0, side="right")) - 1
            if q >= 0:
                f["f_funding"] = round(sg * F["fu"][q] * 1e4, 3)
        if F["me"] is not None:
            mt, oi, ls, tls = F["me"]
            q = int(np.searchsorted(mt, t0, side="right")) - 1
            q0 = int(np.searchsorted(mt, t0 - 1440, side="right")) - 1
            if q >= 0 and q0 >= 0 and oi[q0] > 0:
                f["f_oi24"] = round((oi[q] / oi[q0] - 1) * 100, 3)
                f["f_ls"] = round(float(ls[q]), 3)
                f["f_ls_sg"] = round(sg * (np.log(ls[q]) if ls[q] > 0 else 0), 3)
        for tf in ("15m", "1H", "4H", "12H"):
            A = F["D"][tf]
            q = int(np.searchsorted(A["t"], t0, side="right")) - 1
            if q >= 0:
                f["f_wt_" + tf] = round(sg * float(A["w"][q]), 1)
        f["f_age"] = int(t0 - x["start"])
        f["f_hour"] = int(pd.Timestamp(t0 * 60_000_000_000, tz="UTC").hour)
        f["f_wday"] = int(pd.Timestamp(t0 * 60_000_000_000, tz="UTC").weekday())
        f["f_ntf"] = len(x["tfs"])
        return f
    except Exception as ex_:
        return {"f_err": str(ex_)[:80]}


def run(arg):
    sym, year = arg.split(":")
    year = int(year)
    now = pd.Timestamp.now(tz="UTC")
    y0 = pd.Timestamp(f"{year}-01-01", tz="UTC")
    y1 = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    t_start = time.time()
    m1, fund, met = load(sym, y0 - pd.DateOffset(months=1), y1 + pd.DateOffset(months=1), now)
    m1 = m1[m1.index + pd.Timedelta(minutes=1) <= now.floor("min")]
    d1 = daily(sym, now)
    d1 = d1[d1.index + pd.Timedelta(days=1) <= now.floor("min")]
    if len(m1) < 50000:
        print("SKIP", sym, year, flush=True)
        return
    D = mtf.prep(m1[["open", "high", "low", "close", "volume"]])
    w1 = d1.resample("W-MON", label="left", closed="left").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    DD = {}
    for nm, df, mins in (("1D", d1, 1440), ("1W", w1, 10080)):
        df = df[df.index < m1.index[-1]]
        DD[nm] = {"t": (df.index + pd.Timedelta(minutes=mins)).values.astype("datetime64[m]").astype(np.int64),
                  "h": df["high"].to_numpy(), "l": df["low"].to_numpy(), "c": df["close"].to_numpy()}
    h1 = resample(m1[["open", "high", "low", "close", "volume"]], 60)
    sess = session_table_crypto(h1)
    s_start = sess["start"].values.astype("datetime64[m]").astype(np.int64)
    bias = sess["bias"].to_numpy()
    d15 = resample(m1[["open", "high", "low", "close", "volume"]], 15)
    atr15 = (d15["high"] - d15["low"]).rolling(14).mean().to_numpy()
    t15 = D["15m"]["t"]

    def atr_at(t):
        k = int(np.searchsorted(t15, t, side="right")) - 1
        return atr15[k] if k >= 14 else None

    def bias_at(t):
        k = int(np.searchsorted(s_start, t, side="right")) - 1
        return bias[k] if 0 <= k < len(bias) else None

    a = int(y0.value // 60_000_000_000); b = int(y1.value // 60_000_000_000)
    H, L = D["1m"]["h"], D["1m"]["l"]
    T1 = D["1m"]["t"]
    print("DATA", sym, year, len(m1), "days", len(d1), flush=True)
    global TESTED
    early, oc = EARLY, OPPCANCEL
    for tst in RUN_TST:
        TESTED = tst
        nm, near, life = NEAR_MODE, NEAR, LIFE
        use_ctx, gate, opp = 0, 1, 0
        tr = run_engine(D, DD, atr_at, bias_at, use_ctx, a, gate, opp)
        FX = feat_ctx(m1, d1, fund, met, D, atr_at)
        n = 0
        for x in tr:
            if not (a <= x["t0"] < b):
                continue
            n += 1
            sg, e, R = x["sg"], x["entry"], x["R"]
            r = sg * (x["exit"] - e) / R
            i0 = x["k0"] + 1
            i1 = int(np.searchsorted(T1, x["t1"], side="right"))
            fav = ((H[i0:i1] - e) if sg == 1 else (e - L[i0:i1])) / R
            # варіант «лише стоп або 10 днів» (без швидкого виходу) — для порівняння
            j_end = int(np.searchsorted(T1, x["t0"] + 10 * 1440, side="right"))
            hh, ll = H[i0:j_end], L[i0:j_end]
            hit = np.flatnonzero((ll <= x["stop"]) if sg == 1 else (hh >= x["stop"]))
            r_stoponly = -1.0 if len(hit) else sg * (D["1m"]["c"][min(j_end, len(T1)) - 1] - e) / R
            mg = manage_variants(sg, e, R, H[i0:j_end], L[i0:j_end], D["1m"]["c"][i0:j_end], i1 - i0, r)
            print("V2", json.dumps({"sym": sym, "ctx": use_ctx, "gate": gate, "opp": opp, "life": life or 0, "near": near, "nm": nm, "early": early, "oc": oc, "tst": tst, "kind": x.get("kind", "закріп")[:6], "t0": x["t0"], "t1": x["t1"], "sg": sg, "ftf": x["ftf"],
                                    "tmin": x["tmin"], "tfs": x["tfs"], "how": x["how"], "r": round(r, 4),
                                    "fee": round(FEE * e / R, 4), "risk%": round(R / e * 100, 4),
                                    "obst_R": x["obst_R"], "obst_tf": x["obst_tf"],
                                    "mfe": round(float(fav.max()), 3) if len(fav) else 0.0,
                                    "r_stoponly": round(r_stoponly, 4), **mg, **feat_at(FX, x)}, ensure_ascii=False), flush=True)
        print("DONE", sym, year, "ctx", use_ctx, n, f"{time.time() - t_start:.0f}c", flush=True)
