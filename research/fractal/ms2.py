import sys,os;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,ctypes as C,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
import ms
H=pd.read_pickle('his.pkl')
def load(k,s):
    if k=='flow': z=np.load(f'flow/{s}.npz');d=pd.DataFrame({c:z[c].astype(float) for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)))
    else:
        from month import lm
        d=lm(s)
    d=d[~d.index.duplicated()].sort_index();return d[(d.index.dayofweek<5)&(d.o>0)][list('ohlc')]
def one(a):
    k,s=a;d=load(k,s);q=H[(H.k==k)&(H.s==s)].reset_index(drop=True);R=(q.e-q.sl).abs().values;up=q.sd.values>0;sd=q.sd.values;h1,l1,c1=(d[x].values for x in'hlc');te=(d.index+pd.Timedelta(minutes=1)).values
    rng=np.random.default_rng(5);SW=None
    for m in(15,60,240,1440):
        b=X.res(d,m);h,l,c=(np.ascontiguousarray(b[x].values,float) for x in'hlc');N=len(b);o=[np.zeros(N) for _ in range(9)];ms.L.st(C.c_long(N),C.c_int(3 if m<1440 else 2),*(v.ctypes.data_as(C.c_void_p) for v in(h,l,c,*o)));en=(b.index+pd.Timedelta(minutes=m)).values
        def at(t): i=np.maximum(np.searchsorted(en,t,side='right')-1,0);return [v[i] for v in o]
        D,K,S,SH,SL,PH,PL,A,O=at(q.now.values);q[f'dir{m}']=D*sd;r1,r2=np.where(up,SL,SH),np.where(up,PL,PH);q[f'sw{m}']=((sd*(q.sl-r1)<0)&(sd*(q.e-r1)>0))|((sd*(q.sl-r2)<0)&(sd*(q.e-r2)>0)&(r2>0))
    return q
def rep(n,x,b=None):
    v=x[x.cost<=.1];print(f"{n:44s} n{len(x):6d} ≥1R {(x.pk>=1).mean():.1%} 5R без спр {(np.where(x.pk>=5,5,np.where(x.open,0,-1))).mean():+.3f} | спред≤0.1 n{len(v)} чисто 1R {(np.where(v.pk>=1,1,-1)-v.cost).mean():+.3f} 3R {(np.where(v.pk>=3,3,np.where(v.open,0,-1))-v.cost).mean():+.3f} 5R {(np.where(v.pk>=5,5,np.where(v.open,0,-1))-v.cost).mean():+.3f}")
if __name__=='__main__':
    q=pd.read_pickle('ms.pkl');q['al']=sum((q[f'dir{m}']>0).astype(int) for m in(15,60,240,1440));Y=q.now.dt.year;q['cost']=q.cs;q['pk']=q.peak;q['open']=False
    print('ДОВГА ІСТОРІЯ (тут знайдено)')
    A={'усі':q.al>=0,'зняття H4':q.sw240,'зняття H4, структура проти (0–1 з 4)':q.sw240&(q.al<=1),'зняття H4, 0–2 з 4':q.sw240&(q.al<=2),'зняття H4, 3–4 з 4':q.sw240&(q.al>=3),'без зняття H4':~q.sw240,'без зняття, 3–4 з 4 (за структурою)':~q.sw240&(q.al>=3)}
    for n,m in A.items(): rep(n,q[m])
    m=A['зняття H4, 0–2 з 4'];v=q[m&(q.cs<=.1)];print('по роках, спред≤0.1, 5R чисто:',' '.join(f'{y}:{(z.r5-z.cs).mean():+.2f}({len(z)})' for y,z in v.groupby(v.now.dt.year)))
    print('по ринках у плюсі:',sum((z.r5-z.cs).mean()>0 for _,z in v.groupby('s')),'із',v.s.nunique())
    K=[tuple(x) for x in H[H.k!='sec'][['k','s']].drop_duplicates().values]
    with Pool(2) as p: h=pd.concat(p.map(one,K,chunksize=1),ignore_index=True)
    h['al']=sum((h[f'dir{m}']>0).astype(int) for m in(15,60,240,1440));cr=h.s.isin(['BTC','ETH','SOL']);h['cost']=np.where(cr,6e-4,1e-4)*h.e/h.R;h.to_pickle('ms2.pkl')
    for t,z in(('НОВІ ДАНІ: M1+, 2026, усі 22 ринки',h),('  лише акції та фонди (раніше не бачені тут)',h[h.s.isin('AAPL AMZN GOOGL META MSTR NVDA TSLA EWJ IWM'.split())]),('  крипта',h[cr]),('  вхід M1–M3',h[h.f<=3]),('  вхід M5+',h[h.f>=5])):
        print('\n'+t)
        for n,m in(('усі',z.al>=0),('зняття H4',z.sw240),('зняття H4, 0–2 з 4',z.sw240&(z.al<=2)),('зняття H4, 3–4 з 4',z.sw240&(z.al>=3)),('без зняття H4',~z.sw240),('без зняття, 3–4 з 4',~z.sw240&(z.al>=3))): rep(n,z[m])
