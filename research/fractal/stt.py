import pandas as pd,numpy as np
q=pd.read_pickle('d720.pkl');n=pd.read_pickle('nine.pkl');n=n[n.now<'2026-12-01'];f=pd.read_pickle('sd2.pkl');f=f[(f.now<'2026-12-01')&~f.s.isin(['EURUSD','GBPUSD','XAUUSD'])];o=pd.read_pickle('t5_old.pkl')
def S(x): b=(x.mv1440<-.2)&(x.wt60<-15)&(x.wt30<10);return b
for t,x in(('грудень',q),('9 ринків вер–лис',n),('інші 19 ринків 2025–лис26',f),('2008–2026 (M5 як M1)',o)):
    b=S(x);y=x.pk>=1;print(t,f"проти доби і H1: {y[b].mean():.1%} (n{b.sum()}) решта {y[~b].mean():.1%} | ≥3R {(x.pk[b]>=3).mean():.1%}/{(x.pk[~b]>=3).mean():.1%}")
    if t[0]=='9' or t[0]=='г': print('   місяці/ринки',{k:f"{(g.pk[S(g)]>=1).mean():.0%}/{(g.pk[~S(g)]>=1).mean():.0%} n{S(g).sum()}" for k,g in x.groupby(x.now.dt.month if t[0]=='9' else 's')})
d=q[~S(q)];r=d.n1R;print('грудень без цього стану',len(d),(d.peak>=1).mean(),r.mean(),r[r>0].sum()/-r[r<0].sum(),'спред≤.2',d.n1R[d.spr<=.2].mean(),d.n3R[d.spr<=.2].mean(),len(d[d.spr<=.2]));d=q[S(q)];print('сам стан',(d.peak>=1).mean(),d.n1R.mean(),d.groupby('day').size().to_dict())
