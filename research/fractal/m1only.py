import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X
from month import lm
from multiprocessing import Pool
CO=dict(EURUSD=.8e-4,GBPUSD=1e-4,XAUUSD=2.5e-4);MS=[1,2,3,5,10,15,30,60,120,240];EN=[1,2,3,5,10,15,30,60];I=10**9
PF=lambda r:r[r>0].sum()/max(-r[r<0].sum(),1e-9)
def one(s):
    d=lm(s)[['o','h','l','c']];B={m:(d if m==1 else X.res(d,m)) for m in MS};r=X.signals(B,EN);r=r[(r.blk==0)&~r.sweep.astype(bool)].sort_values(['now','f']);T=d.index.values.astype('datetime64[ns]')+np.timedelta64(1,'m');H,L,C,O=(d[k].values for k in'hlco');D=d.resample('1D').agg({'h':'max','l':'min'}).dropna();at=(D.h-D.l).rolling(14,min_periods=5).mean().shift(1).reindex(d.index.normalize()).ffill().values;co=CO.get(s,1e-4);R=[];last={};nid=0
    rv={sd:r[r.sd==-sd][['now','base']].values for sd in(1,-1)}
    for x in r.itertuples():
        t=np.datetime64(x.now);j=int(np.searchsorted(T,t,side='right'));q=abs(x.e-x.sl)
        if j>len(C)-60 or q<=0 or not at[j-1]>0: continue
        m=None
        for z in reversed(last.get(x.sd,[])):
            if t-z[2]>np.timedelta64(48,'h'): break
            if abs(x.sl-z[1])<=.03*at[j-1]: m=z[0];break
        if m is None: nid+=1;m=nid
        last.setdefault(x.sd,[]).append((m,x.sl,t))
        e=min(j+1440*15,len(C));sd=x.sd;u=((H[j:e]-x.e) if sd>0 else(x.e-L[j:e]))/q;v=((L[j:e]-x.e) if sd>0 else(x.e-H[j:e]))/q;st=np.flatnonzero(v<=-1);st=st[0] if len(st) else I;n=min(st,len(u));ls=min(-1,sd*(O[j+st]-x.e)/q) if st<I else sd*(C[e-1]-x.e)/q;o=[]
        for g in(1,3,10): w=np.flatnonzero(u>=g);o.append(g if len(w) and w[0]<st else ls)
        R.append((s,x.f,x.now,sd,int(x.base),f'{s}{sd}{m}',q/at[j-1],co*x.e/q,u[:n].max() if n else 0,*o))
    return pd.DataFrame(R,columns='s f now sd base dno stop cs pk r1 r3 r10'.split())
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,['EURUSD','GBPUSD','XAUUSD']),ignore_index=True)
    q['mx']=q.groupby('dno').base.transform('max');q['mf']=q.groupby('dno').f.transform('max');u=q.sort_values(['now','f']).drop_duplicates('dno');print('сигналів',len(q),'днищ',len(u))
    q.to_pickle('m1only.pkl')
    def rep(n,x):
        c=np.where(x.pk>=1,.95*x.pk,-1)-x.cs;print(f'{n:34s} угод {len(x):5d} 1R+ {(x.pk>=1).mean():.1%} 3R+ {(x.pk>=3).mean():.0%} 10R+ {(x.pk>=10).mean():.1%} макс {x.pk.max():.0f} спред {x.cs.median():.2f}R | до спреду сер 1R {x.r1.mean():+.3f} 3R {x.r3.mean():+.3f} 10R {x.r10.mean():+.3f} | після {(x.r1-x.cs).mean():+.2f} {(x.r3-x.cs).mean():+.2f} {(x.r10-x.cs).mean():+.2f} | пік PF {PF(pd.Series(c)):.1f}')
    rep('усі днища',u);rep('дно ЛИШЕ на M1 (ніхто старший)',u[u.mx<=1]);rep('  те саме, спред<=0.2R',u[(u.mx<=1)&(u.cs<=.2)])
    for a,b in((2,3),(5,5),(10,15),(30,60),(120,240)): rep(f'найстарше дно M{a}-{b}',u[u.mx.between(a,b)])
    print('у момент входу (не знаючи майбутнього):');rep('база M1',u[u.base<=1]);rep('база M2-M5',u[u.base.between(2,5)]);rep('база M10+',u[u.base>=10]);rep('спред<=0.1R',u[u.cs<=.1])
    d=u[u.now>='2026-12-01'];rep('грудень усі',d);rep('грудень лише M1',d[d.mx<=1])
