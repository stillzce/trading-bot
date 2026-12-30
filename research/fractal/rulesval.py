import sys;sys.path[:0]=['/home/claude/wtf','/home/claude/w']
import numpy as np,pandas as pd,fractal as X,warnings;warnings.filterwarnings('ignore')
from multiprocessing import Pool
from bask import sec,m1,fl
from month import lm
SP={};PX={}
for s in('EURUSD','GBPUSD','XAUUSD','NAS100','US500','AUDUSD','NZDUSD','USDCAD','GER40'): z=np.load(f'sec/{s}_s15.npz');SP[s]=np.nanmedian(z['ac']-z['bc']);PX[s]=np.nanmedian(z['bc'])
def one(a):
    p,s=a;d=sec(s) if p=='груд' else(fl(s) if s in('QQQ','SPY') else lm(s)[lambda x:x.index>='2026-08-01'] if s in('EURUSD','GBPUSD','XAUUSD') else m1(s)[lambda x:x.index>='2026-08-01']);d=d[(d.index.dayofweek<5)&(d.o>0)]
    B={m:X.res(d,m) if m>1 else d for m in X.CHECK};B={m:b for m,b in B.items() if len(b)>=70};r=X.signals(B,[m for m in X.ENTRY if m in B]);r=r[(r.now>='2026-12-02')] if p=='груд' else r[(r.now>='2026-09-01')&(r.now<'2026-12-01')]
    te=(d.index+pd.Timedelta(minutes=1)).values;o,h,l,c=(d[x].values for x in'ohlc');n=len(d);out=[];La={}
    r=r.sort_values(['now','f']);r['cat']=np.where(r.sweep.astype(bool),'знімали дно вдруге (sweep)',np.where(r.blk==0,'беремо',np.where(r.blk==r.base,'старше дно не закрило свою FVG','старша FVG ще не закрита')))
    for x in r.itertuples():
        R0=abs(x.e-x.sl);L=La.setdefault((x.cat,x.sd),[])
        if any(x.now-t<pd.Timedelta(hours=48) and abs(q-x.sl)<.25*max(R0,R) for q,R,t in L): continue
        L.append((x.sl,R0,x.now));j=np.searchsorted(te,np.datetime64(x.now),side='right');g=x.sd
        if j<3000 or j>n-60: continue
        E=g*o[j];R=E-g*x.sl
        if R<=0 or R/o[j]<1.5e-4: continue
        m2=min(j+14400,n);u=(g*(h if g>0 else l)[j:m2]-E)/R;v=(g*(l if g>0 else h)[j:m2]-E)/R;z=np.flatnonzero(v<=-1);z=z[0] if len(z) else 10**9;G=[]
        for T in(1,3,5): y=np.flatnonzero(u>=T);y=y[0] if len(y) else 10**9;G.append(T if y<z else(min(-1,(g*o[j+z]-E)/R) if z<10**9 else (g*c[m2-1]-E)/R))
        cs=(SP['NAS100']/PX['NAS100']*o[j] if s=='QQQ' else SP['US500']/PX['US500']*o[j] if s=='SPY' else SP[s]);cs+=0 if s in('QQQ','SPY','NAS100','US500','GER40') else .06 if s=='XAUUSD' else 5e-5
        out.append((p,s,x.now,g,x.f,x.base,x.blk,x.near,x.cat,x.depth,cs/R,*G))
    return pd.DataFrame(out,columns='p s now sd f base blk near cat depth c g1 g3 g5'.split())
if __name__=='__main__':
    K=[('груд',s) for s in('EURUSD','GBPUSD','XAUUSD','NAS100','US500','AUDUSD','NZDUSD','USDCAD','GER40')]+[('вер–лис',s) for s in('EURUSD','GBPUSD','XAUUSD','QQQ','SPY','AUDUSD','NZDUSD','USDCAD','GER40')]
    with Pool(2) as p: q=pd.concat(p.map(one,K,chunksize=1),ignore_index=True)
    q.to_pickle('rulesval.pkl');q['d']=q.now.dt.date;st=lambda y,w:f"{y.mean():+.2f}(t{y.sum()/np.sqrt((y.groupby(w).sum()**2).sum()):+.1f})"
    for p in('груд','вер–лис'):
        for cap in(9,.2):
            print('\n##',p,'витрати ≤',cap)
            for c in q.cat.unique():
                a=q[(q.p==p)&(q.cat==c)&(q.c<=cap)];print(f"{c:34s} n{len(a):5d} до1R {(a.g1>0).mean():.1%} до3R {(a.g3>=3).mean():.1%} до5R {(a.g5>=5).mean():.1%} | чисто 1/3/5R",*(st(a[g]-a.c,a.d) for g in('g1','g3','g5')))
            a=q[(q.p==p)&(q.c<=cap)];b=a[a.blk>0]
            for lo,hi in((1,3),(3,15),(15,60),(60,999)): x=b[(b.blk/b.f>=lo)&(b.blk/b.f<hi)];print(f"   блок від ТФ у {lo}–{hi}× старшого",len(x),f"до1R {(x.g1>0).mean():.1%}",*(st(x[g]-x.c,x.d) for g in('g1','g3','g5')))
