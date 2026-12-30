import numpy as np,pandas as pd,itertools,warnings;warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score as AU
D=pd.read_pickle('bk_d.pkl');n=pd.read_pickle('bk_n.pkl');F=[c for c in D.columns[list(D.columns).index('own5'):] if c!='c'];y=(D.pk>=1).values;yn=(n.pk>=1).values;y3=(D.pk>=3).values;y3n=(n.pk>=3).values
def au(x,y): m=np.isfinite(x);return AU(y[m],x[m])
rng=np.random.default_rng(0);mx=[max(abs(au(D[f].values,p)-.5) for f in F) for p in(rng.permutation(y) for _ in range(200))];print('ознак',len(F),'випадковий максимум 50%/95%',np.quantile(mx,[.5,.95]).round(3))
R=sorted(((abs(au(D[f].values,y)-.5),f) for f in F),reverse=True)
for _,f in R[:14]:
    a=D[f];lo,hi=a.quantile(1/3),a.quantile(2/3);g=lambda Q,Y,m:f"{Y[m.values].mean():.0%}({m.sum()})";print(f"{f:8s} груд AUC {au(a.values,y):.3f} вер–лис {au(n[f].values,yn):.3f} | ≥3R {au(a.values,y3):.3f}/{au(n[f].values,y3n):.3f} | груд низ {g(D,y,a<=lo)} верх {g(D,y,a>hi)} | вер–лис низ {g(n,yn,n[f]<=lo)} верх {g(n,yn,n[f]>hi)}")
