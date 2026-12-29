import sys;sys.path[:0]=['/home/claude/w']
import numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from exl import get
q=pd.read_pickle('why.pkl');I=['NAS','SPX','DAX','JP225','USA30IDXUSD','USSC2000IDXUSD','GBRIDXGBP','FRAIDXEUR','EUSIDXEUR','AUSIDXAUD','HKGIDXHKD'];q=q[q.s.isin(I)&(q.sd>0)].copy();q['p']=pd.cut(q.now.dt.year,[2000,2015,2019,2022,2030],labels=['08–15','16–19','20–22','23–26'])
rng=np.random.default_rng(3);C=[]
for s,x in q.groupby('s'):
    d,_=get(s);d=d[~d.index.duplicated()].sort_index();h,l,c=(d[k].values for k in'hlc');te=(d.index+pd.Timedelta(minutes=5)).values;D=d.resample('1D').c.last().dropna();y=D.groupby([D.index.year,D.index.month]).cumcount().values;z=D.groupby([D.index.year,D.index.month]).cumcount(ascending=False).values;tm=pd.Series((y<3)|(z<1),D.index);fl=tm.reindex(d.index.normalize()).fillna(False).values;atr=pd.Series(h-l).rolling(1440,min_periods=300).mean().shift(1).values
    j0=np.searchsorted(te,x.now.values,side='right')
    for g in(True,False):
        w=x[x.tom==g].sample(min(1500,(x.tom==g).sum()),random_state=1);jx=np.searchsorted(te,w.now.values,side='right');hr=d.index.hour.values
        pool={k:np.flatnonzero((fl==g)&(hr==k)&(np.arange(len(c))>2000)&(np.arange(len(c))<len(c)-500)) for k in range(24)}
        for e,sl,cs,j in zip(w.e,w.sl,w.cs,jx):
            pp=pool[hr[min(j,len(hr)-1)]]
            if not len(pp) or not atr[j-1]>0: continue
            i=rng.choice(pp);R=(e-sl)/atr[j-1]*atr[i-1]
            if not R>0: continue
            up,dn=(h[i:i+20000]-c[i-1])/R,(l[i:i+20000]-c[i-1])/R;k=np.flatnonzero(dn<=-1);k=k[0] if len(k) else len(up);pk=max(up[:k].max(),0) if k else 0;C.append((s,d.index[i],g,pk,cs))
C=pd.DataFrame(C,columns=['s','now','tom','peak','cs']);C['p']=pd.cut(C.now.dt.year,[2000,2015,2019,2022,2030],labels=['08–15','16–19','20–22','23–26'])
f=lambda x,G:np.where(x.peak>=G,G,-1.)
for n,z in(('сетап',q),('випадковий лонг у ті самі години',C)):
    for g in(True,False):
        x=z[z.tom==g];v=x[x.cs<=.1];print(f"{n:34s}{'стик місяця' if g else 'інші дні':12s} n{len(x):6d} ≥1R {(x.peak>=1).mean():.1%} 5R без спр {f(x,5).mean():+.3f} по періодах",*(f'{f(y,5).mean():+.2f}' for _,y in x.groupby('p',observed=True)),f"| спред≤0.1 n{len(v)} чисто 5R {(f(v,5)-v.cs).mean():+.3f}",*(f'{(f(y,5)-y.cs).mean():+.2f}' for _,y in v.groupby('p',observed=True)),f'3R {(f(v,3)-v.cs).mean():+.3f}')
v=q[q.tom&(q.cs<=.1)].sort_values('now');r=(np.where(v.peak>=5,5,-1)-v.cs).astype(float);m=pd.Series(r.values if hasattr(r,'values') else r).groupby(v.now.dt.to_period('M').values).sum();a=len(r);print('t за місяцями',round(np.mean(r)/(np.sqrt(((m-np.mean(r)*pd.Series(r).groupby(v.now.dt.to_period("M").values).size())**2).sum())/a),2))
for rk in(.0025,.005): e=np.r_[1,np.cumprod(1+rk*np.asarray(r))];print(f'ризик {rk:.2%}: $1000→{1000*e[-1]:,.0f} за {v.now.dt.year.min()}–{v.now.dt.year.max()}, просадка {(1-e/np.maximum.accumulate(e)).max():.0%}, угод на рік {a/((v.now.max()-v.now.min()).days/365):.0f}')
