"""20.12 (2): не-крипта для портфеля OKX — годинні дані Dukascopy (помісячні файли), спліти акцій виправлено,
витрати як на OKX: 0,12% ціни на коло (комісія тейкера 0,05% × 2 + спред). Режим okxpf2:SYM. Стратегії ті самі, що в okxpf."""
import numpy as np

from dukah import load_h1
from okxpf import strategies

PT = 1e-3


def unsplit(df):
    o, c = df.open.to_numpy(), df.close.to_numpy()
    adj = np.ones(len(df))
    for i in range(1, len(df)):
        r = o[i] / c[i - 1]
        if r < 0.62 or r > 1.6:
            k = 1 / r if r < 1 else r
            for s in (2, 3, 4, 5, 8, 10, 15, 20):
                if abs(k / s - 1) < 0.08:
                    adj[:i] *= (1 / s if r < 1 else s)
                    print("SPLIT", df.index[i], round(r, 4), s, flush=True)
                    break
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = out[col] * adj
    return out


def run(arg):
    sym = arg.split(":")[0]
    df = load_h1(sym, PT)
    if df is None:
        print("NODATA", sym); return
    if sym.endswith("USUSD"):
        df = unsplit(df)
    print("DATA", sym, len(df), df.index[0], df.index[-1], float(df.close.iloc[-1]), flush=True)
    strategies(df, sym, 0.0012)
