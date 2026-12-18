import sys, time, pickle
import numpy as np, pandas as pd
from lab import D
import fam
syms = sys.argv[1].split(",")
yf = None
try:
    yf = pd.read_csv("data/daily_yf.csv", index_col=0, parse_dates=True).ffill()
except Exception as e:
    print("no yf", e)
rows = []
for s in syms:
    t0 = time.time(); d = D(s); days = fam.day_slices(d)
    for name, fn in (("windows", lambda: fam.windows(d, days)), ("mend", lambda: fam.month_end(d, days, yf)), ("dmr", lambda: fam.daily_mr(d)),
                     ("tsm", lambda: fam.tsmom(d)), ("lrev", lambda: fam.london_rev(d, days)), ("nfp", lambda: fam.nfp(d, days)), ("wsw", lambda: fam.week_sweep(d)), ("nrb", lambda: fam.nr_break(d)), ("tasia", lambda: fam.trend_asia(d, days))):
        x = fn(); rows += [(s,) + r for r in x]; print(s, name, len(x), round(time.time() - t0), flush=True)
T = pd.DataFrame(rows, columns=["sym", "fam", "var", "t", "side", "r", "dow"])
T.to_pickle("trades_lab.pkl")
