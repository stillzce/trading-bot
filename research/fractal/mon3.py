import sys;sys.path.insert(0,'/home/claude/wtf')
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from exl import get
from multiprocessing import Pool
SS=list(pd.read_pickle('htf.pkl').s.unique())
def one(s):
    d,co=get(s);D=d.resample('1D').agg(X.AG).dropna();D=D[D.h>D.l];atr=(D.h-D.l).rolling(14).mean().shift(1);b5=X.res(d,15);T=(b5.index+pd.Timedelta('15min')).values.astype('datetime64[ns]');O,H,L,C=(b5[k].values for k in'ohlc');R=[]
    for m in(15,30,60,120,240):
        b=X.res(d,m);ix=b.index;E=ix+pd.Timedelta(minutes=m);A=atr.reindex(ix.normalize()).values;n=len(b);bw=max(480*60//(60*m//15*4)*4,5) ;bw=5*1440//m   # 5 торгових днів
        if s not in('BTCUSD','ETHUSD'): bw=int(bw*b.c.resample('1D').count().replace(0,np.nan).median()/(1440/m))
        N=max(480//m,3)
        for sd in(1,-1):
            Lo,Hi=(b.l.values,b.h.values) if sd>0 else(-b.h.values,-b.l.values);c=sd*b.c.values;mn=pd.Series(Lo).rolling(N).min().values;r4=pd.Series(Lo).rolling(4).min().values
            up=np.zeros(n,bool);up[1:]=c[1:]>Hi[:-1];ev=np.flatnonzero(up&(r4<=mn)&np.isfinite(A));ev=ev[ev>bw+5];seen=set()
            for i in ev:
                a=A[i];mv=(c[i]-c[i-bw])/a
                if mv>-1: continue
                dd=ix[i].normalize()
                if dd in seen: continue
                S=Lo[i-3:i+1].min();e=c[i];r=e-S
                if r<.02*a: continue
                seen.add(dd);j=np.searchsorted(T,np.datetime64(E[i]),side='right');j1=min(j+480,len(C))
                if j1-j<20: continue
                p=sd*e;u=((H[j:j1]-p) if sd>0 else(p-L[j:j1]))/r;v=((L[j:j1]-p) if sd>0 else(p-H[j:j1]))/r;I=10**9;z=np.flatnonzero(v<=-1);st=z[0] if len(z) else I;op=sd*(O[j:j1]-p)/r;cl=sd*(C[j:j1]-p)/r
                hr=E[i].hour;cs=co*p/r*(2 if hr<9 else 1);sw=1.4e-4*1.4*p/r/96;o=[]
                for t in(1,2,3,5):
                    q=np.flatnonzero(u>=t);q=q[0] if len(q) else I;o.append((t if q<st else min(-1,op[st]) if st<I else cl[-1])-sw*min(q,st,len(cl)))
                R.append((s,m,E[i],ix[i].dayofweek,sd,mv,r/a,cs,*o))
    return pd.DataFrame(R,columns='s m now dow sd mv ra cs g1 g2 g3 g5'.split())
def tt(v,w): c=v.groupby(w).sum();return c.sum()/np.sqrt((c**2).sum())
if __name__=='__main__':
    with Pool(2) as p: q=pd.concat(p.map(one,SS,chunksize=1),ignore_index=True)
    q.to_pickle('mon3.pkl');q['d']=q.now.dt.strftime('%G%V');
    for c in('g1','g2','g3','g5'): q['n'+c[1]]=q[c]-q.cs
    for m in(15,30,60,120,240):
        for w in range(5):
            y=q[(q.m==m)&(q.dow==w)];pr=[y[y.now<'2019'],y[(y.now>='2019')&(y.now<'2023')],y[y.now>='2023']]
            print(f'M{m} {"пн вт ср чт пт".split()[w]} n={len(y):5d} 1R {(y.g1>.9).mean():.1%} брутто3R {y.g3.mean():+.3f} нетто 1R {y.n1.mean():+.3f} 2R {y.n2.mean():+.3f} 3R {y.n3.mean():+.3f} (t {tt(y.n3,y.d):+.1f}) 5R {y.n5.mean():+.3f} | 3R по періодах',[round(v.n3.mean(),3) for v in pr],f'спред {y.cs.median():.2f}R PF {y.n3[y.n3>0].sum()/-y.n3[y.n3<0].sum():.2f}')
    for m in(60,120,240):
        y=q[(q.m==m)&(q.dow==0)];print('\nПН M',m,'по роках',y.groupby(y.now.dt.year).n3.agg(['size','mean']).round(2).T.to_string());g=y.groupby('s').agg(n=('n3','size'),br=('g3','mean'),net=('n3','mean'),h=('g1',lambda x:(x>.9).mean())).round(2);print(g.T.to_string());print('нетто плюс',(g.net>0).sum(),'з',len(g));print('лонг/шорт',y.groupby('sd').n3.agg(['size','mean']).round(3).T.to_dict());print('година',y.groupby(pd.cut(y.now.dt.hour,[-1,3,8,14,24])).n3.agg(['size','mean']).round(3).to_dict())
        w=y.sort_values('now').groupby('d').n3.mean();e=(w).cumsum();print('по тижнях: тижнів',len(w),'плюсових',f'{(w>0).mean():.0%}','сума',round(e.iloc[-1],1),'просадка',round((e.cummax()-e).max(),1))
