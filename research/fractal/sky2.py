import numpy as np,pandas as pd
q=pd.read_pickle('sky.pkl');q=q[q.P.notna()].copy();q['yr']=q.now.dt.year;q['w']=q.now.dt.strftime('%G%V')
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
q['R']=q.P.groupby(q.yr).rank(pct=True);q['h5']=np.where(q.pk>=5,5.,-1.);q['h3']=np.where(q.pk>=3,3.,-1.)
z=q[(q.cl1<2.9)].copy();
for n,x in(('усі',z),('свічка закрилась на 0.7-1.3R',z[z.cl1.between(.7,1.3)])):
    x=x.copy();x['R']=x.P.groupby(x.yr).rank(pct=True)
    for a,b in((0,.5),(.5,.9),(.9,.95),(.95,1)):
        m=x[(x.R>a)&(x.R<=b)];l=m[m.yr>=2023];d5=m.h5-m.cl1;d3=m.h3-m.cl1;print(f'{n} {a}-{b}: n={len(m)} ціна на закритті {m.cl1.mean():.2f}R ≥5R {(m.pk>=5).mean():.1%} ≥10R {(m.pk>=10).mean():.1%} | тримати до 5R замість вийти зараз {d5.mean():+.3f}R t{tt(d5,m.w):+.1f} (з 23: {(l.h5-l.cl1).mean():+.3f}) до 3R {d3.mean():+.3f} t{tt(d3,m.w):+.1f} (з 23 {(l.h3-l.cl1).mean():+.3f})')
m=q[q.R>.95];r=q[q.R<=.95]
for c in('cl1','lb','path','dip','cs','stop_atr','leg_day','vol4h','sweep_day','hour'): print(c,round(m[c].astype(float).mean(),2),'проти',round(r[c].astype(float).mean(),2))
e=pd.read_pickle('exit98.pkl')
