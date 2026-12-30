import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
import his
from exl import get,COST,N as NN_
def mkt(k,s):
    if k=='old':
        d,co=get(s);d=d[~d.index.duplicated()].sort_index();T0=pd.Timestamp('2000-01-01');real=d.index;d=d.copy();d.index=T0+pd.to_timedelta(np.arange(len(d)),unit='min')   # M5 грає роль M1
        return d[list('ohlc')],real,co
    if k=='flow': z=np.load(f'flow/{s}.npz');d=pd.DataFrame({c:z[c].astype(float) for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)))
    elif k=='sec': z=np.load(f'sec/{s}_s15.npz');d=pd.DataFrame({c:z['b'+c].astype(float) for c in'ohlc'},index=X.to_ny(pd.to_datetime(z['t'],unit='s',utc=True)));d=d[~d.index.duplicated()].sort_index();d=X.res(d,1)
    else:
        from month import lm
        d=lm(s)
    d=d[~d.index.duplicated()].sort_index();d=d[(d.index.dayofweek<5)&(d.o>0)][list('ohlc')];return d,d.index,(6e-4 if s in('BTC','ETH','SOL') else 1e-4)
def one(a):
    k,s=a;d,real,co=mkt(k,s);q=his.feats(d,s).reset_index(drop=True);n=len(d);o,h,l,c=(d[x].values for x in'ohlc');day=5 if k=='old' else 1
    if k=='sec': z=np.load(f'sec/{s}_s15.npz');co=np.nanmedian((z['ac']-z['bc'])/z['bc'])
    def sim(jx,g,sl,R):
        E=g*o[jx];m2=min(jx+14400,n);u=(g*(h if g>0 else l)[jx:m2]-E)/R;v=(g*(l if g>0 else h)[jx:m2]-E)/R;z=np.flatnonzero(v<=-1);z=z[0] if len(z) else 10**9;G=[]
        for T in(1,3,5,10):
            y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;x=T if y<z else(min(-1,(g*o[jx+z]-E)/R) if z<10**9 else (g*c[m2-1]-E)/R);G.append(x-min(y,z,m2-jx)*day/1440*.7e-4*o[jx]/R)
        return G
    J=q.j.values.astype(int);ok=J<n-60;q=q[ok].reset_index(drop=True);J=J[ok];g=q.sd.values;R=np.abs(o[J]-q.sl.values);good=(g*(o[J]-q.sl.values)>0)&(R/q.e.values>1e-4)
    G=np.array([sim(J[i],g[i],0,R[i]) if good[i] else [np.nan]*4 for i in range(len(q))]);q[['g1','g3','g5','g10']]=G;q['cs']=co*q.e/R;q['rt']=real[np.minimum(J,n-1)]
    # стан ринку у випадкову хвилину: ті самі wt30, wt60, хід доби, місце в добі
    v=pd.Series(np.abs(np.diff(c,prepend=c[0]))).rolling(1440,min_periods=300).mean().values;mx=pd.Series(h).rolling(1440).max().values;mn=pd.Series(l).rolling(1440).min().values;te=(d.index+pd.Timedelta(minutes=1)).values;W={}
    for m in(30,60): b=X.res(d,m);en=(b.index+pd.Timedelta(minutes=m)).values;W[m]=np.r_[np.nan,np.asarray(X.wt(b))][np.searchsorted(en,te,side='right')]
    rng=np.random.default_rng(1);jj=rng.integers(3000,n-100,60000);out=[]
    mv=np.zeros(n);mv[1440:]=(c[1440:]-c[:-1440])/v[1440:]/1440**.5;ps=(c-mn)/(mx-mn)
    P=q[good][['R','f']].values;rv=(q.R/v[J-1]).values
    for x in jj:
        for sd in(1,-1):
            p=ps[x-1] if sd>0 else 1-ps[x-1]
            if sd*W[30][x-1]>0 and sd*W[60][x-1]>0 and sd*mv[x-1]>.3 and p>.6: r=rv[rng.integers(len(rv))]*v[x-1];out.append((s,k,sd,real[x],co*o[x]/r,*sim(x,sd,0,r)))
        if len(out)>2500: break
    q['k']=k;print(k,s,len(q),len(out),flush=True);return q,pd.DataFrame(out,columns='s k sd rt cs g1 g3 g5 g10'.split())
if __name__=='__main__':
    w=sys.argv[1];H=pd.read_pickle('his.pkl');K=[('old',x) for x in list(COST)+list(NN_)] if w=='old' else [tuple(x) for x in H[['k','s']].drop_duplicates().values]
    with Pool(2,maxtasksperchild=1) as p: r=p.map(one,K,chunksize=1)
    pd.concat([a for a,_ in r],ignore_index=True).to_pickle(f't5_{w}.pkl');pd.concat([b for _,b in r],ignore_index=True).to_pickle(f't5c_{w}.pkl')
