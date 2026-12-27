import numpy as np,pandas as pd
A=pd.read_pickle('adapt.pkl');A=A[(A.now>='2026-09-15')&A.pk.notna()].copy();A['c']=np.where(A.pk>=1,.95*A.pk,-1.)-A.cs;A['r1']=A.t1-A.cs;A['r3']=A.t3-A.cs;A['day']=A.now.dt.normalize();PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9)
def pos(z):
    k=[]
    for _,g in z.groupby(['s','sd']):
        free=pd.Timestamp('2025-01-01')
        for x in g.itertuples():
            if x.now<free: continue
            free=min(pd.Timestamp(x.out),x.now+pd.Timedelta('48h'));k.append(x.Index)
    return z.loc[k].sort_values('now')
def pick(c,share):   # поріг: частка від оцінок попередніх 10 торгових днів
    k=pd.Series(False,A.index);ds=np.sort(A.day.unique())
    for j,d in enumerate(ds):
        pr=A[c][A.day.isin(ds[max(j-10,0):j])].dropna()
        if len(pr)<100: continue
        k|=(A.day==d)&(A[c]>=pr.quantile(1-share))
    return k
T=A.now>='2026-10-01'
def rep(n,k):
    z=pos(A[k&T]);m=z.groupby(z.now.dt.month).pk.agg(['size',lambda v:round((v>=1).mean()*100)]).values.tolist();print(f'{n:24s} угод {len(z):4d} вр {(z.pk>=1).mean():.1%} міс {m} сер.стеля {z.c.mean():.2f} PFст {PF(z.c):.1f} | 1R PF {PF(z.r1):.2f} 3R PF {PF(z.r3):.2f} | $стеля {1000*np.prod(1+.01*z.c):,.0f} $1R {1000*np.prod(1+.01*z.r1):,.0f} $3R {1000*np.prod(1+.01*z.r3):,.0f}')
rep('усі',pd.Series(True,A.index))
for c in[c for c in A if c.startswith('p_')]:
    for s in(.5,.25,.1): rep(c[2:]+f' {s:.0%}',pick(c,s))
from sklearn.metrics import roc_auc_score as auc
print({c[2:]:round(auc((A.pk>=1)[T],A[c][T].fillna(.5)),3) for c in A if c.startswith('p_')})
