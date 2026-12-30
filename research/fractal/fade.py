import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from bask import sec,m1,fl
from month import lm
from exl import get,COST,N
import rulesval as RV
def one(a):
    p,s=a;st=1
    if p=='груд': d=sec(s);w=('2026-12-02','2027')
    elif p=='2026': z=np.load(f'flow/{s}.npz');d=pd.DataFrame({c:z[c].astype(float) for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();w=('2025','2026-12-01')
    elif p=='m1': d=lm(s);w=('2026-01-01','2026-12-01')
    elif p=='нові': d=m1(s);w=('2026-07-01','2026-12-01')
    else: d,co=get(s);d=d[~d.index.duplicated()].sort_index();w=('2000','2027');st=5
    d=d[(d.index.dayofweek<5)&(d.o>0)];ch=[m for m in X.CHECK if m>=st and m%st==0];B={m:X.res(d,m) if m>st else d for m in ch};B={m:b for m,b in B.items() if len(b)>=70}
    r=X.signals(B,[m for m in X.ENTRY if m in B]);r=r[(r.now>=w[0])&(r.now<w[1])&~r.sweep.astype(bool)];r=r[(r.blk==0)|(r.blk/r.f>=3)]
    te=(d.index+pd.Timedelta(minutes=st)).values;o,h,l,c=(d[x].values for x in'ohlc');n=len(d);out=[];La={}
    for x in r.sort_values(['now','f']).itertuples():
        R0=abs(x.e-x.sl);q=x.blk/x.f;L=La.setdefault((q>=15,q>=60,q==0,x.sd),[])
        if any(x.now-t<pd.Timedelta(hours=48) and abs(y-x.sl)<.25*max(R0,R) for y,R,t in L[-40:]): continue
        L.append((x.sl,R0,x.now));j=np.searchsorted(te,np.datetime64(x.now),side='right');g=x.sd
        if j<3000 or j>n-60: continue
        R=g*(o[j]-x.sl)
        if R<=0 or R/o[j]<1.5e-4: continue
        m2=min(j+14400//st,n);res=[]
        for sg in(1,-1):
            k=g*sg;u=(k*((h if k>0 else l)[j:m2]-o[j]))/R;v=(k*((l if k>0 else h)[j:m2]-o[j]))/R;z=np.flatnonzero(v<=-1);z=z[0] if len(z) else 10**9
            for T in(1,2,3,5): y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;res.append(T if y<z else(min(-1,k*(o[j+z]-o[j])/R) if z<10**9 else k*(c[m2-1]-o[j])/R))
        cs=(RV.SP[s]+(0 if s in('NAS100','US500','GER40') else .06 if s=='XAUUSD' else 5e-5)) if s in RV.SP else (1e-3 if s in('BTC','ETH','SOL') else co if p=='old' else 1e-4)*o[j]
        out.append((p,s,x.now,g,x.f,x.base,x.blk,q,cs/R,*res))
    print(p,s,len(out),flush=True);z=pd.DataFrame(out,columns='p s now sd f base blk q c g1 g2 g3 g5 r1 r2 r3 r5'.split());z.to_pickle(f'fd_{p}_{s}.pkl');return z
if __name__=='__main__':
    import os
    K=[('груд',s) for s in RV.SP]+[('m1',s) for s in('EURUSD','GBPUSD','XAUUSD')]+[('нові',s) for s in('AUDUSD','NZDUSD','USDCAD','GER40')]+[('2026',f[:-4]) for f in sorted(os.listdir('flow')) if f!='XAU.npz']+[('old',s) for s in list(COST)+list(N)]
    K=[k for k in K if not os.path.exists(f'fd_{k[0]}_{k[1]}.pkl')]
    with Pool(2,maxtasksperchild=1) as p: p.map(one,K,chunksize=1)

