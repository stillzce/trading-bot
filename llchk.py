"""21.12: чи справжній лід-лаг S&P → NASDAQ на M1. Режим minell_chk. Друк TD: рух S&P, рух NASDAQ, хід NASDAQ від закриття / +1 хв / +2 хв до +15 і +30 хв."""
import json
import numpy as np, pandas as pd
from wtx import load_any


def run(arg):
    a, b = load_any("USA500IDXUSD")[0], load_any("USATECHIDXUSD")[0]
    j = a[["close"]].join(b[["open", "close", "volume"]], how="inner", lsuffix="a", rsuffix="b").astype(float)
    ix = j.index; ca = np.log(j.closea.to_numpy()); cb = np.log(j.closeb.to_numpy()); vb = j.volume.to_numpy()
    ny = ix.tz_convert("America/New_York")
    ra, rb = np.r_[np.nan, np.diff(ca)] * 1e4, np.r_[np.nan, np.diff(cb)] * 1e4
    sa = pd.Series(ra).rolling(7200, min_periods=2000).std().shift(1).to_numpy()
    be = (pd.Series(ra * rb).rolling(7200, min_periods=2000).mean() / pd.Series(ra ** 2).rolling(7200, min_periods=2000).mean()).shift(1).to_numpy()
    ex = be * ra
    last = -1
    for i in np.flatnonzero((np.abs(ra) > 3 * sa) & (rb * np.sign(ex) < np.abs(ex) / 3)):
        if i <= last or i + 31 >= len(ix) or (ix[i + 30] - ix[i]).seconds > 2100:
            continue
        last = i + 30
        s = np.sign(ex[i])
        g = lambda u, v: round(float(s * (cb[v] - cb[u]) * 1e4), 1)
        print("TD", json.dumps(dict(t=str(ny[i])[:16], a=round(float(ra[i]), 1), b=round(float(rb[i]), 1), be=round(float(be[i]), 2), v=round(float(vb[i]), 4),
                                    c1=g(i, i + 1), c15=g(i, i + 15), c30=g(i, i + 30), n15=g(i + 1, i + 15), n30=g(i + 1, i + 30), aa=round(float(s * np.sign(be[i]) * (ca[i + 15] - ca[i]) * 1e4), 1))))
    print("DONE")
