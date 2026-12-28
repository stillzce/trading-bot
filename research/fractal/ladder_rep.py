import numpy as np,pandas as pd
q=pd.read_pickle('ladder.pkl');C=['S30','S45','M1','M3','M5','L_S30','L_M1','L_M3','L_ent','L_base','T1','T3','T5','T10']
PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9);cash=lambda r:1000*np.prod(1+.01*np.asarray(r))
def rep(n,x):
    x=x.sort_values('rt');print(f'\n{n}: {len(x)} ≥1R {(x.pk>=1).mean():.0%} ≥10R {(x.pk>=10).sum()} макс {x.pk.max():.0f} спред {x.cs.median():.2f}')
    for c in C: r=x[c];top=np.sort(r)[-3:].sum();print(f"  {c:7s} сер {r.mean():+.3f}±{r.std()/len(r)**.5:.3f} сума {r.sum():+.0f} (без топ3 {r.sum()-top:+.0f}) PF {PF(r):.2f} плюс {(r>0).mean():.0%} стоп {(r<=-.95).mean():.0%} макс {r.max():.0f} год {x['h_'+c].median() if 'h_'+c in x else np.nan:.1f} ${cash(r):,.0f}")
rep('усі',q);rep('спред<=0.1R',q[q.cs<=.1]);print(q.groupby('s')[['L_S30','L_M1','T3']].agg(['size','sum']).round(0).to_string());print(q.sort_values('pk').tail(12)[['s','f','rt','sd','e','sl','cs','pk','S30','L_S30','L_M1','L_M3','L_base']].round(4).to_string())
