import sys, numpy as np, pandas as pd
from lab import SPLIT1, SPLIT2
T = pd.read_pickle("trades_lab.pkl").dropna(subset=["r"])
T["per"] = np.where(T.t < SPLIT1, "A", np.where(T.t < SPLIT2, "B", "C"))
g = T.groupby(["fam", "var", "sym", "per"]).r.agg(["count", "mean"]).unstack(["sym", "per"])
m = g["mean"]; n = g["count"]
cells = [(s, p) for s in ("EURUSD", "GBPUSD") for p in "ABC"]
m = m.reindex(columns=pd.MultiIndex.from_tuples(cells)); n = n.reindex(columns=pd.MultiIndex.from_tuples(cells))
pos = (m > 0).sum(axis=1)
allr = T.groupby(["fam", "var"]).r.agg(["count", "mean"])
def pf(x):
    gl = -x[x < 0].sum(); return x[x > 0].sum() / gl if gl else np.inf
allr["pf"] = T.groupby(["fam", "var"]).r.apply(pf)
allr["pos_cells"] = pos
allr["minN"] = n.min(axis=1)
allr["worst"] = m.min(axis=1)
mm = m.round(3); mm.columns = [f"{s[:1]}{p}" for s, p in mm.columns]; res = allr.join(mm)
pd.set_option("display.width", 260, "display.max_rows", 300)
print("варіантів:", len(res), " з 6/6 плюсових клітинок:", (res.pos_cells == 6).sum())
print(res[(res.pos_cells >= 5) & (res.minN >= 30)].sort_values("worst", ascending=False).head(40).to_string())
